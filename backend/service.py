import base64
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.metrics import compute_vertical_cdr
from src.models import (
    DeiTTinyClassifier,
    EfficientNetB0CBAMMultiTask,
    GlaucomaMLP,
    ResNet34CBAMMultiTask,
    StackingEnsemble,
    count_parameters,
)

try:
    from captum.attr import IntegratedGradients
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent.parent
VALID_MODELS = ("ensemble", "student", "teacher", "transformer", "mlp")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class ClassifierWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits, _ = self.model(x)
        return logits


def encode_rgb_b64(img_rgb: np.ndarray) -> str:
    pil_img = Image.fromarray(img_rgb.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def create_seg_overlay(rgb_uint8: np.ndarray, disc_mask: np.ndarray, cup_mask: np.ndarray) -> np.ndarray:
    overlay = rgb_uint8.copy().astype(np.uint8)
    disc_u8 = (disc_mask > 0.5).astype(np.uint8) * 255
    cup_u8 = (cup_mask > 0.5).astype(np.uint8) * 255
    d_cnt, _ = cv2.findContours(disc_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_cnt, _ = cv2.findContours(cup_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, d_cnt, -1, (0, 230, 118), 2)
    cv2.drawContours(overlay, c_cnt, -1, (0, 176, 255), 2)
    return overlay


def cdr_risk_level(cdr: float, disc_detected: bool) -> str:
    if not disc_detected:
        return "Not Detected"
    if cdr >= 0.65:
        return "High Risk"
    if cdr >= 0.50:
        return "Borderline"
    return "Normal"


# Reject high-entropy inputs as likely non-fundus or corrupted uploads.
def entropy_ood_check(glaucoma_prob: float, threshold=0.90):
    p = float(np.clip(glaucoma_prob, 1e-7, 1.0 - 1e-7))
    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    norm_entropy = float(entropy / np.log(2.0))
    return norm_entropy > threshold, round(norm_entropy, 4)


class VisionGuardService:
    def __init__(self):
        with open(BASE_DIR / "configs" / "config.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.image_size = int(self.cfg["image_size"])
        self.model_dir = BASE_DIR / self.cfg["paths"]["model_dir"]
        self.results_dir = BASE_DIR / self.cfg["paths"]["results_dir"]
        self.combined_dir = BASE_DIR / self.cfg["paths"]["combined_dir"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        self.teacher = None
        self.student = None
        self.transformer = None
        self.mlp = None
        self.ensemble = None
        self.loaded_weights = {}
        self.param_counts = {}
        self.samples = {}
        self.init_models()
        self._index_samples()

    def _load_state_if_exists(self, model: nn.Module, path: Path) -> bool:
        if path.is_file():
            state = torch.load(path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            return True
        return False

    def init_models(self):
        self.teacher = ResNet34CBAMMultiTask(pretrained=False, dropout=0.3).to(self.device)
        t_loaded = self._load_state_if_exists(self.teacher, self.model_dir / "teacher_resnet34.pth")
        self.teacher.eval()
        self.loaded_weights["teacher"] = t_loaded
        self.param_counts["teacher"] = int(count_parameters(self.teacher)[0])

        self.student = EfficientNetB0CBAMMultiTask(pretrained=False, dropout=0.3).to(self.device)
        s_loaded = self._load_state_if_exists(self.student, self.model_dir / "student_effnetb0.pth")
        self.student.eval()
        self.loaded_weights["student"] = s_loaded
        self.param_counts["student"] = int(count_parameters(self.student)[0])

        self.transformer = DeiTTinyClassifier(pretrained=False, drop_rate=0.2).to(self.device)
        v_loaded = self._load_state_if_exists(self.transformer, self.model_dir / "deit_tiny.pth")
        self.transformer.eval()
        self.loaded_weights["transformer"] = v_loaded
        self.param_counts["transformer"] = int(count_parameters(self.transformer)[0])

        self.mlp = GlaucomaMLP(in_dim=512, dropout=0.3).to(self.device)
        m_loaded = self._load_state_if_exists(self.mlp, self.model_dir / "mlp_baseline.pth")
        self.mlp.eval()
        self.loaded_weights["mlp"] = m_loaded
        self.param_counts["mlp"] = int(count_parameters(self.mlp)[0])

        ens_path = self.model_dir / "ensemble_meta.json"
        if ens_path.is_file():
            self.ensemble = StackingEnsemble.load(ens_path)
            e_loaded = s_loaded and v_loaded and m_loaded
        else:
            self.ensemble = None
            e_loaded = False
        self.loaded_weights["ensemble"] = e_loaded
        self.param_counts["ensemble"] = (
            self.param_counts["student"]
            + self.param_counts["transformer"]
            + self.param_counts["mlp"]
        )

    def _index_samples(self):
        self.samples = {}
        test_dir = self.combined_dir / "test"
        if not test_dir.is_dir():
            return
        idx = 1
        for label_name in ("normal", "glaucoma"):
            cls_dir = test_dir / label_name
            if not cls_dir.is_dir():
                continue
            files = [p for p in sorted(cls_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            preferred = [p for p in files if p.name.startswith(("REFUGE_", "ORIGA_", "DRISHTI_"))]
            chosen = (preferred if len(preferred) >= 3 else files)[:3]
            for p in chosen:
                sid = f"sample_{idx}"
                dataset_tag = p.name.split("_", 1)[0]
                self.samples[sid] = {
                    "id": sid,
                    "filename": p.name,
                    "label": label_name.capitalize(),
                    "dataset": dataset_tag,
                    "path": p,
                }
                idx += 1

    def list_samples(self):
        return [
            {k: v for k, v in item.items() if k != "path"}
            for item in self.samples.values()
        ]

    def get_sample_path(self, sample_id: str):
        item = self.samples.get(sample_id)
        if item is None:
            return None
        return item["path"]

    def _tta_tensors(self, image: Image.Image):
        imgs = [image, TF.hflip(image), TF.vflip(image)]
        return [self.transform(im).unsqueeze(0).to(self.device) for im in imgs]

    def _predict_multitask(self, model: nn.Module, image: Image.Image, enable_tta: bool):
        tensors = self._tta_tensors(image) if enable_tta else [self.transform(image).unsqueeze(0).to(self.device)]
        logits_sum = None
        seg_orig = None
        with torch.no_grad():
            for idx, t in enumerate(tensors):
                cls_out, seg_out = model(t)
                logits_sum = cls_out if logits_sum is None else logits_sum + cls_out
                if idx == 0:
                    seg_orig = seg_out
        avg_logits = logits_sum / float(len(tensors))
        probs = F.softmax(avg_logits, dim=1)
        return float(probs[0, 1].item()), seg_orig, tensors[0]

    def _predict_transformer(self, image: Image.Image, enable_tta: bool):
        tensors = self._tta_tensors(image) if enable_tta else [self.transform(image).unsqueeze(0).to(self.device)]
        logits_sum = None
        with torch.no_grad():
            for t in tensors:
                cls_out = self.transformer(t)
                logits_sum = cls_out if logits_sum is None else logits_sum + cls_out
        avg_logits = logits_sum / float(len(tensors))
        probs = F.softmax(avg_logits, dim=1)
        return float(probs[0, 1].item())

    def _predict_mlp(self, image: Image.Image, enable_tta: bool):
        tensors = self._tta_tensors(image) if enable_tta else [self.transform(image).unsqueeze(0).to(self.device)]
        logits_sum = None
        with torch.no_grad():
            for t in tensors:
                feats = self.teacher.extract_features(t)
                cls_out = self.mlp(feats)
                logits_sum = cls_out if logits_sum is None else logits_sum + cls_out
        avg_logits = logits_sum / float(len(tensors))
        probs = F.softmax(avg_logits, dim=1)
        return float(probs[0, 1].item())

    def _combine_ensemble(self, s_prob: float, v_prob: float, m_prob: float) -> float:
        if self.ensemble is not None:
            return self.ensemble.predict_single({
                "student": s_prob,
                "transformer": v_prob,
                "mlp": m_prob,
            })
        return float((s_prob + v_prob + m_prob) / 3.0)

    def _build_gradcam(self, mt_model: nn.Module, tensor: torch.Tensor, rgb_norm: np.ndarray):
        wrapped = ClassifierWrapper(mt_model)
        wrapped.eval()
        with torch.enable_grad():
            cam = GradCAM(model=wrapped, target_layers=[mt_model.cbam])
            t_in = tensor.clone().detach().requires_grad_(True)
            heatmap = cam(input_tensor=t_in)[0, :]
        overlay = show_cam_on_image(rgb_norm, heatmap, use_rgb=True)
        # Guard against double-scaling when show_cam_on_image already returns uint8.
        if overlay.dtype != np.uint8:
            overlay = (np.clip(overlay, 0.0, 1.0) * 255.0).astype(np.uint8)
        return encode_rgb_b64(overlay)

    def _build_ig(self, mt_model: nn.Module, tensor: torch.Tensor, rgb_norm: np.ndarray):
        if not CAPTUM_AVAILABLE:
            return None
        try:
            wrapped = ClassifierWrapper(mt_model)
            wrapped.eval()
            ig = IntegratedGradients(wrapped)
            t_in = tensor.clone().detach().requires_grad_(True)
            with torch.no_grad():
                pred_cls = int(wrapped(t_in).argmax(dim=1).item())
            with torch.enable_grad():
                attrs = ig.attribute(t_in, target=pred_cls, n_steps=20)
            attr_map = np.mean(np.abs(attrs.squeeze(0).detach().cpu().numpy()), axis=0)
            denom = float(attr_map.max() - attr_map.min())
            attr_map = (attr_map - attr_map.min()) / (denom + 1e-8)
            heat = cv2.applyColorMap((attr_map * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
            heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
            overlay = (0.5 * rgb_norm * 255.0 + 0.5 * heat).astype(np.uint8)
            return encode_rgb_b64(overlay)
        except Exception:
            return None

    def _segmentation_bundle(self, image: Image.Image, seg_logits: torch.Tensor):
        resized = np.array(image.resize((self.image_size, self.image_size)))
        rgb_norm = resized.astype(np.float32) / 255.0
        sig = torch.sigmoid(seg_logits).squeeze(0).detach().cpu().numpy()
        disc_mask = (sig[0] > 0.5).astype(np.float32)
        cup_mask = (sig[1] > 0.5).astype(np.float32)
        disc_detected = bool(disc_mask.sum() > 0)
        cdr = compute_vertical_cdr(disc_mask, cup_mask) if disc_detected else 0.0
        overlay = create_seg_overlay(resized, disc_mask, cup_mask) if disc_detected else resized
        return {
            "rgb_norm": rgb_norm,
            "disc_detected": disc_detected,
            "cdr": round(float(cdr), 3),
            "cdr_risk_level": cdr_risk_level(float(cdr), disc_detected),
            "seg_b64": encode_rgb_b64(overlay),
        }

    def _recommendation(self, diagnosis: str, cdr: float, disc_detected: bool) -> str:
        if diagnosis == "Glaucoma":
            return "Features consistent with Glaucoma detected. Specialist ophthalmic referral recommended."
        if disc_detected and cdr >= 0.65:
            return "Elevated vertical Cup-to-Disc Ratio (CDR >= 0.65) detected. Follow-up screening recommended."
        if disc_detected and cdr >= 0.50:
            return "Borderline vertical Cup-to-Disc Ratio (0.50-0.64). Periodic monitoring advised."
        return "Normal screening result. Continue routine annual eye checkups."

    def screen(self, image: Image.Image, model_type="ensemble", diag_threshold=0.5, enable_tta=True, enable_xai=True):
        if model_type not in VALID_MODELS:
            raise ValueError(f"Invalid model_type: {model_type}")
        t0 = time.perf_counter()

        if model_type == "teacher":
            g_prob, seg_logits, tensor = self._predict_multitask(self.teacher, image, enable_tta)
            xai_model = self.teacher
        elif model_type == "student":
            g_prob, seg_logits, tensor = self._predict_multitask(self.student, image, enable_tta)
            xai_model = self.student
        elif model_type == "transformer":
            g_prob = self._predict_transformer(image, enable_tta)
            _, seg_logits, tensor = self._predict_multitask(self.student, image, False)
            xai_model = self.student
        elif model_type == "mlp":
            g_prob = self._predict_mlp(image, enable_tta)
            _, seg_logits, tensor = self._predict_multitask(self.student, image, False)
            xai_model = self.student
        else:
            s_prob, seg_logits, tensor = self._predict_multitask(self.student, image, enable_tta)
            v_prob = self._predict_transformer(image, enable_tta)
            m_prob = self._predict_mlp(image, enable_tta)
            g_prob = self._combine_ensemble(s_prob, v_prob, m_prob)
            xai_model = self.student

        is_ood, entropy_score = entropy_ood_check(g_prob)
        weights_loaded = bool(self.loaded_weights[model_type])
        # Apply OOD rejection only when real trained checkpoints are loaded.
        if is_ood and weights_loaded:
            return {
                "status": "rejected",
                "reason": "Out-of-distribution or low-confidence input detected. Upload a clear retinal fundus photograph.",
                "entropy_score": entropy_score,
                "model_type": model_type,
                "weights_loaded": weights_loaded,
            }

        seg = self._segmentation_bundle(image, seg_logits)
        diagnosis = "Glaucoma" if g_prob >= diag_threshold else "Normal"
        confidence = max(g_prob, 1.0 - g_prob)

        gradcam_b64 = None
        ig_b64 = None
        if enable_xai:
            gradcam_b64 = self._build_gradcam(xai_model, tensor, seg["rgb_norm"])
            ig_b64 = self._build_ig(xai_model, tensor, seg["rgb_norm"])

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "success",
            "model_type": model_type,
            "weights_loaded": weights_loaded,
            "params": self.param_counts[model_type],
            "latency_ms": latency_ms,
            "diagnosis": diagnosis,
            "glaucoma_probability": round(g_prob, 4),
            "confidence": round(confidence, 4),
            "diagnostic_threshold_used": diag_threshold,
            "tta_enabled": enable_tta,
            "entropy_score": entropy_score,
            "cup_to_disc_ratio": seg["cdr"],
            "disc_detected": seg["disc_detected"],
            "cdr_risk_level": seg["cdr_risk_level"],
            "recommendation": self._recommendation(diagnosis, seg["cdr"], seg["disc_detected"]),
            "segmentation_overlay": seg["seg_b64"],
            "gradcam_heatmap": gradcam_b64,
            "integrated_gradients_heatmap": ig_b64,
        }

    def compare_all(self, image: Image.Image, diag_threshold=0.5, enable_tta=True):
        rows = []

        t0 = time.perf_counter()
        s_prob, seg_logits, _ = self._predict_multitask(self.student, image, enable_tta)
        s_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        t_prob, _, _ = self._predict_multitask(self.teacher, image, enable_tta)
        t_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        v_prob = self._predict_transformer(image, enable_tta)
        v_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        m_prob = self._predict_mlp(image, enable_tta)
        m_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        e_prob = self._combine_ensemble(s_prob, v_prob, m_prob)
        e_ms = round(s_ms + v_ms + m_ms + (time.perf_counter() - t0) * 1000.0, 2)

        specs = [
            ("mlp", "4-Layer MLP (ANN)", m_prob, m_ms),
            ("teacher", "ResNet-34 + CBAM (Teacher)", t_prob, t_ms),
            ("student", "EfficientNet-B0 + CBAM (Student)", s_prob, s_ms),
            ("transformer", "DeiT-Tiny (Transformer)", v_prob, v_ms),
            ("ensemble", "Stacking Ensemble", e_prob, e_ms),
        ]
        glaucoma_votes = 0
        for key, label, prob, ms in specs:
            diag = "Glaucoma" if prob >= diag_threshold else "Normal"
            if diag == "Glaucoma":
                glaucoma_votes += 1
            rows.append({
                "model_type": key,
                "label": label,
                "glaucoma_probability": round(prob, 4),
                "confidence": round(max(prob, 1.0 - prob), 4),
                "diagnosis": diag,
                "params": self.param_counts[key],
                "latency_ms": ms,
                "weights_loaded": bool(self.loaded_weights[key]),
            })

        normal_votes = len(rows) - glaucoma_votes
        consensus = "Glaucoma" if glaucoma_votes >= normal_votes else "Normal"
        agreement = max(glaucoma_votes, normal_votes)
        seg = self._segmentation_bundle(image, seg_logits)

        return {
            "status": "success",
            "diagnostic_threshold_used": diag_threshold,
            "tta_enabled": enable_tta,
            "models": rows,
            "consensus_diagnosis": consensus,
            "agreement_count": agreement,
            "total_models": len(rows),
            "cup_to_disc_ratio": seg["cdr"],
            "disc_detected": seg["disc_detected"],
            "cdr_risk_level": seg["cdr_risk_level"],
            "segmentation_overlay": seg["seg_b64"],
        }

    def get_metrics(self):
        summary_path = self.results_dir / "benchmark_summary.json"
        audit_path = self.results_dir / "dataset_audit.json"
        plots_dir = self.results_dir / "plots"

        summary = None
        if summary_path.is_file():
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)

        audit = None
        if audit_path.is_file():
            with open(audit_path, "r", encoding="utf-8") as f:
                audit = json.load(f)

        plots = []
        if plots_dir.is_dir():
            plots = sorted(p.name for p in plots_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")

        return {
            "benchmark_ready": summary is not None,
            "benchmark": summary,
            "dataset_audit": audit,
            "plots": plots,
            "loaded_weights": self.loaded_weights,
            "param_counts": self.param_counts,
        }

    def get_health(self):
        return {
            "status": "online",
            "device": str(self.device),
            "captum_available": CAPTUM_AVAILABLE,
            "loaded_weights": self.loaded_weights,
            "param_counts": self.param_counts,
            "benchmark_ready": (self.results_dir / "benchmark_summary.json").is_file(),
            "features": [
                "Multi-Task Classification & Disc/Cup Segmentation",
                "Knowledge Distillation (ResNet-34 -> EfficientNet-B0)",
                "Data-Efficient Vision Transformer (DeiT-Tiny)",
                "4-Layer ANN MLP Baseline",
                "Calibrated Stacking Ensemble",
                "Grad-CAM & Integrated Gradients XAI",
                "Test-Time Augmentation (TTA)",
                "Shannon Entropy OOD Rejection",
            ],
        }
