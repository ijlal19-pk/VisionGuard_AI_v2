import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
from sklearn.metrics import log_loss

from src.metrics import compute_classification_metrics, save_confusion_matrix, save_roc_curve
from src.models import StackingEnsemble
from training.common import load_config, load_probs_npz, print_model_final_report, save_json


def _load_aligned(probs_dir: Path, split: str, keys):
    ref_labels = None
    ref_fnames = None
    cols = []
    for k in keys:
        probs, labels, fnames = load_probs_npz(probs_dir / f"{k}_{split}.npz")
        if ref_labels is None:
            ref_labels = labels
            ref_fnames = fnames
        else:
            if ref_fnames != fnames or not np.array_equal(ref_labels, labels):
                raise ValueError(f"Alignment mismatch for {k}_{split}")
        cols.append(probs)
    return np.column_stack(cols), ref_labels, ref_fnames


def _read_json(path: Path):
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run(cfg, model_dir, results_dir):
    model_dir = Path(model_dir)
    results_dir = Path(results_dir)
    probs_dir = results_dir / "probs"
    plots_dir = results_dir / "plots"
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    keys = ["student", "deit", "mlp"]
    feature_names = ["student", "transformer", "mlp"]

    x_val, y_val, _ = _load_aligned(probs_dir, "val", keys)
    x_test, y_test, fn_test = _load_aligned(probs_dir, "test", keys)

    # Fit logistic meta-learner strictly on validation probabilities to avoid test leakage.
    ensemble = StackingEnsemble(feature_names=feature_names, c=1.0).fit(x_val, y_val)
    ens_path = model_dir / "ensemble_meta.json"
    ensemble.save(ens_path)

    test_probs = ensemble.predict_proba(x_test)
    test_loss = round(float(log_loss(y_test, np.clip(test_probs, 1e-7, 1.0 - 1e-7), labels=[0, 1])), 4)
    cls_metrics, fpr, tpr, cm = compute_classification_metrics(y_test, test_probs, fn_test)

    save_confusion_matrix(cm, "Confusion Matrix - ensemble", plots_dir / "ensemble_cm.png")
    save_roc_curve(fpr, tpr, cls_metrics["auc_roc"], "ROC Curve - ensemble", plots_dir / "ensemble_roc.png")

    models_data = {}
    for key in ("mlp", "teacher", "student", "deit"):
        m = _read_json(results_dir / f"{key}_metrics.json")
        if m is not None:
            models_data[key] = m

    deployed_params = 0
    deployed_size = 0.0
    deployed_latency = 0.0
    for key in ("student", "deit", "mlp"):
        if key in models_data:
            deployed_params += int(models_data[key]["params"])
            deployed_size += float(models_data[key]["size_mb"])
            deployed_latency += float(models_data[key]["latency_ms"])

    train_block = None
    if all((probs_dir / f"{k}_train.npz").is_file() for k in keys):
        x_train, y_train, fn_train = _load_aligned(probs_dir, "train", keys)
        train_probs = ensemble.predict_proba(x_train)
        train_loss = round(float(log_loss(y_train, np.clip(train_probs, 1e-7, 1.0 - 1e-7), labels=[0, 1])), 4)
        train_cls_metrics, _, _, train_cm = compute_classification_metrics(y_train, train_probs, fn_train)
        save_confusion_matrix(train_cm, "Train Confusion Matrix - ensemble", plots_dir / "ensemble_train_cm.png")
        train_block = {
            "loss": train_loss,
            **train_cls_metrics,
            "segmentation": models_data.get("student", {}).get("train", {}).get("segmentation"),
        }

    ens_metrics = {
        "model": "ensemble",
        "params": deployed_params,
        "meta_weights": len(ensemble.coef) + 1,
        "coef": ensemble.coef,
        "intercept": ensemble.intercept,
        "size_mb": round(deployed_size, 2),
        "latency_ms": round(deployed_latency, 2),
        "loss": test_loss,
        **cls_metrics,
        "segmentation": models_data.get("student", {}).get("segmentation"),
        "train": train_block,
    }
    models_data["ensemble"] = ens_metrics
    save_json(results_dir / "ensemble_metrics.json", ens_metrics)
    print_model_final_report("ensemble", train_block, ens_metrics)

    audit_path = BASE_DIR / cfg["paths"]["results_dir"] / "dataset_audit.json"
    audit_data = _read_json(audit_path)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": models_data,
        "dataset_audit": {
            "total_images": audit_data["total_images"],
            "total_masks": audit_data["total_masks"],
            "passed": audit_data["passed"],
        } if audit_data else None,
    }
    save_json(results_dir / "benchmark_summary.json", summary)
    print(f"[ensemble] test_acc={ens_metrics['accuracy']:.4f} test_auc={ens_metrics['auc_roc']:.4f}", flush=True)
    return summary


def main():
    cfg = load_config()
    run(cfg, BASE_DIR / cfg["paths"]["model_dir"], BASE_DIR / cfg["paths"]["results_dir"])


if __name__ == "__main__":
    main()
