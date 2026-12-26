import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
LABELS = ("normal", "glaucoma")
VALID_MASK_VALUES = {0, 128, 255}

BASE_DIR = Path(__file__).resolve().parent.parent


def load_config():
    with open(BASE_DIR / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Compute vertical Cup-to-Disc Ratio from pixel row extents of disc (<255) and cup (0).
def compute_cdr(mask_arr: np.ndarray):
    disc_y = np.where(mask_arr < 255)[0]
    cup_y = np.where(mask_arr == 0)[0]
    if disc_y.size == 0 or cup_y.size == 0:
        return None
    disc_h = float(disc_y.max() - disc_y.min() + 1)
    cup_h = float(cup_y.max() - cup_y.min() + 1)
    return float(np.clip(cup_h / disc_h, 0.0, 1.0))


def detect_dataset_name(fname: str):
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


# Validate image headers, mask value encodings, and non-empty disc/cup regions per file.
def _inspect_sample(args):
    p_str, label_name, split, mask_p_str = args
    p = Path(p_str)
    mask_p = Path(mask_p_str)
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            w, h = im.size
            if w == 0 or h == 0:
                raise ValueError("zero dimension")
    except Exception:
        return ("corrupt_image", str(p.relative_to(BASE_DIR)), split, label_name, None, None)

    ds = detect_dataset_name(p.name)
    if mask_p.is_file():
        try:
            arr = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
            if arr is None:
                raise ValueError("unreadable mask")
            uniq = set(np.unique(arr).tolist())
            if not uniq.issubset(VALID_MASK_VALUES):
                return ("invalid_mask", str(mask_p.relative_to(BASE_DIR)), split, label_name, ds, None)
            cdr = compute_cdr(arr)
            if cdr is None:
                return ("empty_mask", str(mask_p.relative_to(BASE_DIR)), split, label_name, ds, None)
            return ("ok_mask", None, split, label_name, ds, cdr)
        except Exception:
            return ("invalid_mask", str(mask_p.relative_to(BASE_DIR)), split, label_name, ds, None)
    return ("ok", None, split, label_name, ds, None)


def run_audit():
    cfg = load_config()
    combined_dir = BASE_DIR / cfg["paths"]["combined_dir"]
    results_dir = BASE_DIR / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    corrupt_images = []
    invalid_masks = []
    empty_region_masks = []
    cdr_by_label = {"normal": [], "glaucoma": []}
    split_stats = {s: {"normal": 0, "glaucoma": 0, "total": 0, "masks": 0} for s in SPLITS}
    dataset_stats = defaultdict(lambda: {"train": 0, "val": 0, "test": 0, "normal": 0, "glaucoma": 0, "masks": 0})
    total_images = 0
    total_masks = 0

    tasks = []
    for split in SPLITS:
        mask_dir = combined_dir / "masks" / split
        for label_name in LABELS:
            cls_dir = combined_dir / split / label_name
            if not cls_dir.is_dir():
                continue
            for p in sorted(cls_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    tasks.append((str(p), label_name, split, str(mask_dir / f"{p.stem}.png")))

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_inspect_sample, tasks))

    for status, rel_path, split, label_name, ds, cdr in results:
        if status == "corrupt_image":
            corrupt_images.append(rel_path)
            continue
        st = split_stats[split]
        st[label_name] += 1
        st["total"] += 1
        total_images += 1
        dataset_stats[ds][split] += 1
        dataset_stats[ds][label_name] += 1
        if status == "invalid_mask":
            invalid_masks.append(rel_path)
        elif status == "empty_mask":
            empty_region_masks.append(rel_path)
        elif status == "ok_mask":
            st["masks"] += 1
            total_masks += 1
            dataset_stats[ds]["masks"] += 1
            cdr_by_label[label_name].append(cdr)

    for split in SPLITS:
        st = split_stats[split]
        if st["total"] > 0:
            st["glaucoma_ratio"] = round(st["glaucoma"] / st["total"], 4)
            st["mask_coverage"] = round(st["masks"] / st["total"], 4)
        else:
            st["glaucoma_ratio"] = 0.0
            st["mask_coverage"] = 0.0

    cdr_summary = {}
    for lbl in LABELS:
        vals = cdr_by_label[lbl]
        if vals:
            cdr_summary[lbl] = {
                "count": len(vals),
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }
        else:
            cdr_summary[lbl] = {"count": 0, "mean": None, "std": None, "min": None, "max": None}

# Gate pipeline readiness on integrity checks and presence of validation/test masks.
    checks = {
        "no_corrupt_images": len(corrupt_images) == 0,
        "no_invalid_masks": len(invalid_masks) == 0,
        "no_empty_region_masks": len(empty_region_masks) == 0,
        "all_splits_non_empty": all(split_stats[s]["total"] > 0 for s in SPLITS),
        "val_test_have_masks": split_stats["val"]["masks"] > 0 and split_stats["test"]["masks"] > 0,
    }
    passed = all(checks.values())

    report = {
        "passed": passed,
        "total_images": total_images,
        "total_masks": total_masks,
        "overall_mask_coverage": round(total_masks / total_images, 4) if total_images else 0.0,
        "splits": split_stats,
        "datasets": dict(sorted(dataset_stats.items())),
        "cdr_by_label": cdr_summary,
        "checks": checks,
        "corrupt_images": corrupt_images,
        "invalid_masks": invalid_masks,
        "empty_region_masks": empty_region_masks,
    }

    out_path = results_dir / "dataset_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"AUDIT STATUS: {'PASS' if passed else 'FAIL'}")
    print(f"Total Images: {total_images} | Total Valid Masks: {total_masks}")
    print(f"{'Split':<8} {'Normal':>8} {'Glaucoma':>10} {'Total':>8} {'Masks':>8} {'Coverage':>10}")
    print("-" * 58)
    for s in SPLITS:
        st = split_stats[s]
        print(f"{s:<8} {st['normal']:>8} {st['glaucoma']:>10} {st['total']:>8} {st['masks']:>8} {st['mask_coverage']*100:>9.1f}%")
    print("-" * 58)
    for lbl in LABELS:
        cs = cdr_summary[lbl]
        if cs["count"] > 0:
            print(f"CDR ({lbl:<8}): n={cs['count']} mean={cs['mean']:.4f} std={cs['std']:.4f}")
    for k, v in checks.items():
        if not v:
            print(f"CHECK FAILED: {k}")
    print(f"Report saved: {out_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(run_audit())
