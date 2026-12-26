from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, auc, confusion_matrix, f1_score, precision_score, recall_score, roc_curve


# Vertical Cup-to-Disc Ratio is the ratio of cup height to disc height in pixels.
def compute_vertical_cdr(disc_mask: np.ndarray, cup_mask: np.ndarray) -> float:
    disc_y = np.where(disc_mask > 0.5)[0]
    cup_y = np.where(cup_mask > 0.5)[0]
    if disc_y.size == 0 or cup_y.size == 0:
        return 0.0
    disc_h = float(disc_y.max() - disc_y.min() + 1)
    cup_h = float(cup_y.max() - cup_y.min() + 1)
    return float(np.clip(cup_h / disc_h, 0.0, 1.0))


def _binary_dice_iou(pred: np.ndarray, target: np.ndarray, smooth=1e-6):
    p = (pred > 0.5).astype(np.float32)
    t = (target > 0.5).astype(np.float32)
    inter = float((p * t).sum())
    denom_dice = float(p.sum() + t.sum())
    denom_iou = float(((p + t) > 0).sum())
    dice = (2.0 * inter + smooth) / (denom_dice + smooth)
    iou = (inter + smooth) / (denom_iou + smooth)
    return dice, iou


def detect_dataset_prefix(fname: str) -> str:
    prefix = fname.split("_", 1)[0].upper()
    mapping = {
        "ACRIMA": "ACRIMA",
        "RIMONE": "RIM-ONE_DL",
        "REFUGE": "REFUGE2",
        "DRISHTI": "DRISHTI-GS",
        "ORIGA": "ORIGA-650",
        "G1020": "G1020",
    }
    return mapping.get(prefix, "UNKNOWN")


def compute_classification_metrics(labels, probs, filenames=None, threshold=0.5):
    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probs, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=1)
        roc_auc = float(auc(fpr, tpr))
    else:
        fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])
        roc_auc = 0.0

# Aggregate per-cohort accuracy and AUC using filename source prefixes.
    per_dataset = {}
    if filenames is not None:
        ds_indices = {}
        for i, fn in enumerate(filenames):
            ds = detect_dataset_prefix(fn)
            ds_indices.setdefault(ds, []).append(i)
        for ds in sorted(ds_indices.keys()):
            idx = ds_indices[ds]
            ds_acc = float(accuracy_score(y_true[idx], y_pred[idx]))
            ds_y = y_true[idx]
            ds_p = y_prob[idx]
            if len(np.unique(ds_y)) == 2:
                dfpr, dtpr, _ = roc_curve(ds_y, ds_p, pos_label=1)
                ds_auc = float(auc(dfpr, dtpr))
            else:
                ds_auc = None
            per_dataset[ds] = {"count": len(idx), "accuracy": round(ds_acc, 4), "auc_roc": round(ds_auc, 4) if ds_auc is not None else None}

    metrics = {
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "auc_roc": round(roc_auc, 4),
        "confusion_matrix": cm.tolist(),
        "per_dataset": per_dataset,
    }
    return metrics, fpr, tpr, cm


# Score optic disc/cup Dice, IoU, and vertical CDR MAE across masked evaluation samples.
def compute_segmentation_metrics(pred_probs_list, target_masks_list):
    if not pred_probs_list:
        return {
            "count": 0,
            "disc_dice": None,
            "cup_dice": None,
            "mean_dice": None,
            "disc_iou": None,
            "cup_iou": None,
            "mean_iou": None,
            "cdr_mae": None,
        }
    disc_dices, cup_dices = [], []
    disc_ious, cup_ious = [], []
    cdr_errors = []
    for pred, target in zip(pred_probs_list, target_masks_list):
        dd, di = _binary_dice_iou(pred[0], target[0])
        cd, ci = _binary_dice_iou(pred[1], target[1])
        disc_dices.append(dd)
        cup_dices.append(cd)
        disc_ious.append(di)
        cup_ious.append(ci)
        pred_cdr = compute_vertical_cdr(pred[0], pred[1])
        true_cdr = compute_vertical_cdr(target[0], target[1])
        cdr_errors.append(abs(pred_cdr - true_cdr))

    md = (float(np.mean(disc_dices)) + float(np.mean(cup_dices))) / 2.0
    mi = (float(np.mean(disc_ious)) + float(np.mean(cup_ious))) / 2.0
    return {
        "count": len(pred_probs_list),
        "disc_dice": round(float(np.mean(disc_dices)), 4),
        "cup_dice": round(float(np.mean(cup_dices)), 4),
        "mean_dice": round(md, 4),
        "disc_iou": round(float(np.mean(disc_ious)), 4),
        "cup_iou": round(float(np.mean(cup_ious)), 4),
        "mean_iou": round(mi, 4),
        "cdr_mae": round(float(np.mean(cdr_errors)), 4),
    }


def save_confusion_matrix(cm, title, out_path):
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    labels = ["Normal", "Glaucoma"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="True",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=13,
            )
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)


def save_roc_curve(fpr, tpr, roc_auc, title, out_path):
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#0d9488", lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", lw=1)
    ax.set(
        xlim=[0.0, 1.0],
        ylim=[0.0, 1.02],
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=title,
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)


def _overlay_contours(rgb_uint8: np.ndarray, disc_bin: np.ndarray, cup_bin: np.ndarray) -> np.ndarray:
    canvas = rgb_uint8.copy()
    d_cnt, _ = cv2.findContours((disc_bin * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_cnt, _ = cv2.findContours((cup_bin * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, d_cnt, -1, (0, 230, 118), 2)
    cv2.drawContours(canvas, c_cnt, -1, (0, 176, 255), 2)
    return canvas


def save_segmentation_grid(images_rgb, gt_masks, pred_probs, out_path, max_samples=4):
    n = min(len(images_rgb), max_samples)
    if n == 0:
        return
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.array([axes])
    for i in range(n):
        rgb = images_rgb[i]
        gt = gt_masks[i]
        pr = (pred_probs[i] > 0.5).astype(np.uint8)
        gt_img = _overlay_contours(rgb, (gt[0] > 0.5).astype(np.uint8), (gt[1] > 0.5).astype(np.uint8))
        pr_img = _overlay_contours(rgb, pr[0], pr[1])
        gt_cdr = compute_vertical_cdr(gt[0], gt[1])
        pr_cdr = compute_vertical_cdr(pr[0], pr[1])
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title("Input Fundus")
        axes[i, 1].imshow(gt_img)
        axes[i, 1].set_title(f"GT Mask (CDR {gt_cdr:.2f})")
        axes[i, 2].imshow(pr_img)
        axes[i, 2].set_title(f"Pred Mask (CDR {pr_cdr:.2f})")
        for j in range(3):
            axes[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
