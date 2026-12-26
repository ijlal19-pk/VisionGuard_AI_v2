import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, Subset

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, GlaucomaMultiDataset
from src.metrics import (
    compute_classification_metrics,
    compute_segmentation_metrics,
    save_confusion_matrix,
    save_roc_curve,
    save_segmentation_grid,
)
from src.models import count_parameters

BASE_DIR = Path(__file__).resolve().parent.parent


def load_config():
    with open(BASE_DIR / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Select balanced normal/glaucoma and masked/unmasked samples for fast CPU smoke testing.
def select_smoke_indices(dataset, max_per_class_masked=4, max_per_class_unmasked=4):
    buckets = {(0, True): 0, (1, True): 0, (0, False): 0, (1, False): 0}
    limits = {
        (0, True): max_per_class_masked,
        (1, True): max_per_class_masked,
        (0, False): max_per_class_unmasked,
        (1, False): max_per_class_unmasked,
    }
    selected = []
    for idx, (_, label, mask_path) in enumerate(dataset.samples):
        key = (int(label), mask_path is not None)
        if buckets[key] < limits[key]:
            selected.append(idx)
            buckets[key] += 1
    return selected


def build_dataloaders(cfg, batch_size, device, smoke_test=False):
    combined_dir = BASE_DIR / cfg["paths"]["combined_dir"]
    image_size = int(cfg["image_size"])
    num_workers = 0 if (smoke_test or device.type != "cuda") else int(cfg["hardware"]["num_workers"])
    pin_memory = device.type == "cuda" and bool(cfg["hardware"]["pin_memory"])

    train_ds = GlaucomaMultiDataset(combined_dir / "train", combined_dir / "masks" / "train", image_size=image_size, train=True)
    val_ds = GlaucomaMultiDataset(combined_dir / "val", combined_dir / "masks" / "val", image_size=image_size, train=False)
    test_ds = GlaucomaMultiDataset(combined_dir / "test", combined_dir / "masks" / "test", image_size=image_size, train=False)

    if smoke_test:
        train_ds = Subset(train_ds, select_smoke_indices(train_ds, 2, 2))
        val_ds = Subset(val_ds, select_smoke_indices(val_ds, 2, 2))
        test_ds = Subset(test_ds, select_smoke_indices(test_ds, 2, 2))
        batch_size = min(batch_size, 4)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader


def build_train_eval_loader(cfg, batch_size, device, smoke_test=False):
    combined_dir = BASE_DIR / cfg["paths"]["combined_dir"]
    image_size = int(cfg["image_size"])
    num_workers = 0 if (smoke_test or device.type != "cuda") else int(cfg["hardware"]["num_workers"])
    pin_memory = device.type == "cuda" and bool(cfg["hardware"]["pin_memory"])

    train_eval_ds = GlaucomaMultiDataset(
        combined_dir / "train", combined_dir / "masks" / "train", image_size=image_size, train=False
    )
    if smoke_test:
        train_eval_ds = Subset(train_eval_ds, select_smoke_indices(train_eval_ds, 2, 2))
        batch_size = min(batch_size, 4)

    return DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)


# Use separate learning rates so pretrained backbone weights adapt gently while heads converge quickly.
def make_differential_optimizer(backbone_params, head_params, lr_backbone, lr_head, weight_decay):
    groups = []
    b_list = [p for p in backbone_params if p.requires_grad]
    h_list = [p for p in head_params if p.requires_grad]
    if b_list:
        groups.append({"params": b_list, "lr": lr_backbone})
    if h_list:
        groups.append({"params": h_list, "lr": lr_head})
    return optim.AdamW(groups, weight_decay=weight_decay)


def make_amp_objects(device, cfg):
    use_amp = device.type == "cuda" and bool(cfg["hardware"]["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    return use_amp, scaler


def denormalize_rgb(tensor: torch.Tensor) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    arr = tensor.detach().cpu().numpy()
    arr = np.clip(arr * std + mean, 0.0, 1.0)
    return (np.transpose(arr, (1, 2, 0)) * 255.0).astype(np.uint8)


def measure_latency_ms(model, sample_input, device, runs=8):
    model.eval()
    x = sample_input.to(device)
    with torch.no_grad():
        for _ in range(2):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / runs, 2)


def save_probs_npz(path, probs, labels, filenames):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        p,
        probs=np.asarray(probs, dtype=np.float64),
        labels=np.asarray(labels, dtype=np.int64),
        filenames=np.asarray(filenames, dtype=str),
    )


def load_probs_npz(path):
    data = np.load(path, allow_pickle=False)
    return data["probs"], data["labels"], data["filenames"].tolist()


def save_json(path, payload):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def format_confusion_matrix_block(title: str, cm) -> str:
    arr = np.asarray(cm, dtype=np.int64)
    tn, fp, fn, tp = int(arr[0, 0]), int(arr[0, 1]), int(arr[1, 0]), int(arr[1, 1])
    lines = [
        f"  {title}:",
        f"                      Pred Normal   Pred Glaucoma",
        f"    True Normal     | {tn:>11d} | {fp:>13d}",
        f"    True Glaucoma   | {fn:>11d} | {tp:>13d}",
        f"    (TN={tn}, FP={fp}, FN={fn}, TP={tp})",
    ]
    return "\n".join(lines)


def _fmt_metric(val, pct=False):
    if val is None:
        return "N/A"
    if pct:
        return f"{val:.4f} ({val * 100:.2f}%)"
    return f"{val:.4f}"


def print_model_final_report(model_label: str, train_metrics: dict, test_metrics: dict):
    print("\n" + "=" * 78, flush=True)
    print(f"FINAL TRAINING & TESTING REPORT - {model_label.upper()}", flush=True)
    print("-" * 78, flush=True)
    print(f"{'Metric':<18} {'Training':>26} {'Testing':>26}", flush=True)
    print("-" * 78, flush=True)
    rows = [
        ("Loss", "loss", False),
        ("Accuracy", "accuracy", True),
        ("Precision", "precision", True),
        ("Recall", "recall", True),
        ("F1-Score", "f1", True),
        ("Specificity", "specificity", True),
        ("AUC-ROC", "auc_roc", False),
    ]
    for label, key, is_pct in rows:
        tr_val = _fmt_metric(train_metrics.get(key) if train_metrics else None, pct=is_pct)
        te_val = _fmt_metric(test_metrics.get(key) if test_metrics else None, pct=is_pct)
        print(f"{label:<18} {tr_val:>26} {te_val:>26}", flush=True)
    print("-" * 78, flush=True)
    if train_metrics and train_metrics.get("confusion_matrix") is not None:
        print(format_confusion_matrix_block(f"{model_label} - Training Confusion Matrix", train_metrics["confusion_matrix"]), flush=True)
    if test_metrics and test_metrics.get("confusion_matrix") is not None:
        print(format_confusion_matrix_block(f"{model_label} - Testing Confusion Matrix", test_metrics["confusion_matrix"]), flush=True)
    print("=" * 78 + "\n", flush=True)


def evaluate_multitask(
    model,
    loader,
    device,
    model_name,
    weight_path,
    results_dir,
    save_plots=True,
    loss_fn=None,
    measure_latency=True,
):
    model = model.to(device)
    model.eval()
    labels_all, probs_all, fnames_all = [], [], []
    seg_preds, seg_targets, vis_rgbs = [], [], []
    running_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, labels, masks, has_mask, fnames in loader:
            images = images.to(device)
            cls_out, seg_out = model(images)
            if loss_fn is not None:
                batch_loss = loss_fn(
                    images,
                    cls_out,
                    seg_out,
                    labels.to(device),
                    masks.to(device),
                    has_mask.to(device),
                )
                running_loss += float(batch_loss.item()) * images.size(0)
                total_samples += images.size(0)
            p = F.softmax(cls_out, dim=1)[:, 1].detach().cpu().numpy()
            sp = torch.sigmoid(seg_out).detach().cpu().numpy()
            m_np = masks.numpy()
            hm_np = has_mask.numpy()

            labels_all.extend(labels.numpy().tolist())
            probs_all.extend(p.tolist())
            fnames_all.extend(list(fnames))

            for i in range(len(fnames)):
                if hm_np[i]:
                    seg_preds.append(sp[i])
                    seg_targets.append(m_np[i])
                    if save_plots and len(vis_rgbs) < 4:
                        vis_rgbs.append(denormalize_rgb(images[i]))

    cls_metrics, fpr, tpr, cm = compute_classification_metrics(labels_all, probs_all, fnames_all)
    seg_metrics = compute_segmentation_metrics(seg_preds, seg_targets)
    total_params, _ = count_parameters(model)
    wp = Path(weight_path)
    size_mb = round(wp.stat().st_size / (1024 * 1024), 2) if wp.is_file() else 0.0
    sample_x = torch.randn(1, 3, 224, 224)
    latency_ms = measure_latency_ms(model, sample_x, device) if measure_latency else 0.0

    if save_plots:
        plots_dir = Path(results_dir) / "plots"
        save_confusion_matrix(cm, f"Confusion Matrix - {model_name}", plots_dir / f"{model_name}_cm.png")
        save_roc_curve(fpr, tpr, cls_metrics["auc_roc"], f"ROC Curve - {model_name}", plots_dir / f"{model_name}_roc.png")
        save_segmentation_grid(vis_rgbs, seg_targets[: len(vis_rgbs)], seg_preds[: len(vis_rgbs)], plots_dir / f"{model_name}_seg.png")

    metrics = {
        "model": model_name,
        "params": int(total_params),
        "size_mb": size_mb,
        "latency_ms": latency_ms,
        "loss": round(running_loss / max(total_samples, 1), 4) if loss_fn is not None else None,
        **cls_metrics,
        "segmentation": seg_metrics,
    }
    return metrics, np.asarray(probs_all), np.asarray(labels_all), fnames_all


def evaluate_classifier(
    model,
    loader,
    device,
    model_name,
    weight_path,
    results_dir,
    save_plots=True,
    sample_input_shape=(1, 3, 224, 224),
    loss_fn=None,
    measure_latency=True,
):
    model = model.to(device)
    model.eval()
    labels_all, probs_all, fnames_all = [], [], []
    running_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 5:
                x, labels, _, _, fnames = batch
            else:
                x, labels, fnames = batch
            x = x.to(device)
            cls_out = model(x)
            if loss_fn is not None:
                batch_loss = loss_fn(cls_out, labels.to(device))
                running_loss += float(batch_loss.item()) * x.size(0)
                total_samples += x.size(0)
            p = F.softmax(cls_out, dim=1)[:, 1].detach().cpu().numpy()
            labels_all.extend(labels.numpy().tolist())
            probs_all.extend(p.tolist())
            fnames_all.extend(list(fnames))

    cls_metrics, fpr, tpr, cm = compute_classification_metrics(labels_all, probs_all, fnames_all)
    total_params, _ = count_parameters(model)
    wp = Path(weight_path)
    size_mb = round(wp.stat().st_size / (1024 * 1024), 2) if wp.is_file() else 0.0
    sample_x = torch.randn(*sample_input_shape)
    latency_ms = measure_latency_ms(model, sample_x, device) if measure_latency else 0.0

    if save_plots:
        plots_dir = Path(results_dir) / "plots"
        save_confusion_matrix(cm, f"Confusion Matrix - {model_name}", plots_dir / f"{model_name}_cm.png")
        save_roc_curve(fpr, tpr, cls_metrics["auc_roc"], f"ROC Curve - {model_name}", plots_dir / f"{model_name}_roc.png")

    metrics = {
        "model": model_name,
        "params": int(total_params),
        "size_mb": size_mb,
        "latency_ms": latency_ms,
        "loss": round(running_loss / max(total_samples, 1), 4) if loss_fn is not None else None,
        **cls_metrics,
        "segmentation": None,
    }
    return metrics, np.asarray(probs_all), np.asarray(labels_all), fnames_all
