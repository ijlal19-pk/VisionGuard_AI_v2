import csv
import json
import os
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
LABELS = ("normal", "glaucoma")

BASE_DIR = Path(__file__).resolve().parent.parent


def load_config():
    cfg_path = BASE_DIR / "configs" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def reset_output_dirs(out_dir: Path):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in SPLITS:
        for label in LABELS:
            (out_dir / split / label).mkdir(parents=True, exist_ok=True)
        (out_dir / "masks" / split).mkdir(parents=True, exist_ok=True)


# Standardize masks to 8-bit grayscale: 0 = cup, 128 = disc ring, 255 = background.
def normalize_mask_array(arr: np.ndarray) -> np.ndarray:
    max_val = int(arr.max())
    out = np.full(arr.shape[:2], 255, dtype=np.uint8)
    if max_val <= 2:
        out[arr == 1] = 128
        out[arr == 2] = 0
        return out
    out[arr < 255] = 128
    out[arr < 128] = 0
    return out


def save_normalized_mask(src_path: Path, dst_path: Path):
    arr = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        arr = np.array(Image.open(src_path).convert("L"), dtype=np.uint8)
    out = normalize_mask_array(arr)
    cv2.imwrite(str(dst_path), out, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def save_binary_disc_cup_mask(disc_bin: np.ndarray, cup_bin: np.ndarray, dst_path: Path):
    out = np.full(disc_bin.shape[:2], 255, dtype=np.uint8)
    out[disc_bin > 0] = 128
    out[cup_bin > 0] = 0
    cv2.imwrite(str(dst_path), out, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def copy_image(src_path: Path, dst_path: Path):
    shutil.copy2(src_path, dst_path)


def stratified_split(items, labels, val_ratio, test_ratio, seed):
    if len(items) < 6 or len(set(labels)) < 2:
        return items, [], []
    holdout = val_ratio + test_ratio
    tr_items, tmp_items, tr_labels, tmp_labels = train_test_split(
        items, labels, test_size=holdout, stratify=labels, random_state=seed
    )
    rel_test = test_ratio / holdout
    if len(tmp_items) < 2 or len(set(tmp_labels)) < 2:
        return tr_items, tmp_items, []
    val_items, te_items, _, _ = train_test_split(
        tmp_items, tmp_labels, test_size=rel_test, stratify=tmp_labels, random_state=seed
    )
    return tr_items, val_items, te_items


def parse_label_value(val):
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in {"1", "1.0", "glaucoma", "glaucomatous", "g", "positive", "pos", "yes", "true"}:
        return 1
    if s in {"0", "0.0", "normal", "healthy", "n", "negative", "neg", "no", "false"}:
        return 0
    return None


def read_table_rows(path: Path):
    ext = path.suffix.lower()
    if ext == ".csv":
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return list(reader)
    if ext in {".xlsx", ".xlsm"}:
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        if not rows:
            return []
        headers = [str(h).strip() if h is not None else "" for h in rows[0]]
        result = []
        for r in rows[1:]:
            if not any(v is not None for v in r):
                continue
            result.append({headers[i]: r[i] for i in range(min(len(headers), len(r)))})
        return result
    return []


def find_col(row, candidates):
    lower_map = {k.strip().lower(): k for k in row.keys() if k}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for lk, orig in lower_map.items():
        for cand in candidates:
            if cand in lk:
                return orig
    return None


def record_item(counts, dataset_name, split, label_name, has_mask):
    counts[dataset_name][f"{split}/{label_name}"] += 1
    if has_mask:
        counts[dataset_name][f"{split}/masks"] += 1


def process_acrima(raw_dir: Path, out_dir: Path, splits, seed, counts):
    ds_dir = raw_dir / "ACRIMA"
    if not ds_dir.is_dir():
        return
    files = sorted(p for p in ds_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        return
    records = []
    for p in files:
        lbl = 1 if "_g_" in p.name.lower() else 0
        records.append((p, lbl))
    labels = [r[1] for r in records]
    tr, va, te = stratified_split(records, labels, splits["val"], splits["test"], seed)
    for split, group in zip(SPLITS, (tr, va, te)):
        for p, lbl in group:
            label_name = LABELS[lbl]
            dst = out_dir / split / label_name / f"ACRIMA_{p.name}"
            copy_image(p, dst)
            record_item(counts, "ACRIMA", split, label_name, False)


def process_rimone(raw_dir: Path, out_dir: Path, splits, seed, counts):
    root = raw_dir / "RIM-ONE_DL_images" / "partitioned_randomly"
    if not root.is_dir():
        return
    tr_records = []
    for lbl, name in enumerate(LABELS):
        cls_dir = root / "training_set" / name
        if cls_dir.is_dir():
            for p in sorted(cls_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    tr_records.append((p, lbl))
    if tr_records:
        tr_labels = [r[1] for r in tr_records]
        tr_set, val_set = train_test_split(
            tr_records, test_size=0.15, stratify=tr_labels, random_state=seed
        )
        for split, group in (("train", tr_set), ("val", val_set)):
            for p, lbl in group:
                label_name = LABELS[lbl]
                copy_image(p, out_dir / split / label_name / f"RIMONE_{p.name}")
                record_item(counts, "RIM-ONE_DL", split, label_name, False)
    for lbl, name in enumerate(LABELS):
        cls_dir = root / "test_set" / name
        if cls_dir.is_dir():
            for p in sorted(cls_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    copy_image(p, out_dir / "test" / name / f"RIMONE_{p.name}")
                    record_item(counts, "RIM-ONE_DL", "test", name, False)


def load_refuge_gt_map(split_dir: Path):
    gt_map = {}
    for p in split_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xlsm"}:
            rows = read_table_rows(p)
            if not rows:
                continue
            fname_col = find_col(rows[0], ["imgname", "image", "filename", "file", "name"])
            lbl_col = find_col(rows[0], ["glaucoma", "label", "diagnosis", "class", "gt"])
            if not fname_col or not lbl_col:
                continue
            for row in rows:
                fn = row.get(fname_col)
                lbl = parse_label_value(row.get(lbl_col))
                if fn is not None and lbl is not None:
                    gt_map[Path(str(fn).strip()).stem.lower()] = lbl
    return gt_map


def find_mask_file(mask_dir: Path, stem: str):
    if not mask_dir.is_dir():
        return None
    for ext in (".bmp", ".png", ".jpg", ".jpeg", ".tif"):
        cand = mask_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def process_refuge2(raw_dir: Path, out_dir: Path, splits, seed, counts):
    ds_dir = raw_dir / "REFUGE2"
    if not ds_dir.is_dir():
        return
    train_img_dir = ds_dir / "train" / "images"
    train_mask_dir = ds_dir / "train" / "mask"
    labeled_train = []
    if train_img_dir.is_dir():
        for p in sorted(train_img_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            first = p.name[0].lower()
            if first == "g":
                lbl = 1
            elif first == "n":
                lbl = 0
            else:
                continue
            m = find_mask_file(train_mask_dir, p.stem)
            labeled_train.append((p, lbl, m))

    external_splits = {}
    for split in ("val", "test"):
        sp_dir = ds_dir / split
        img_dir = sp_dir / "images"
        mask_dir = sp_dir / "mask"
        if not img_dir.is_dir():
            continue
        gt_map = load_refuge_gt_map(sp_dir)
        matched = []
        for p in sorted(img_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl = gt_map.get(p.stem.lower())
            if lbl is None:
                continue
            m = find_mask_file(mask_dir, p.stem)
            matched.append((p, lbl, m))
        if matched:
            external_splits[split] = matched

# Split labeled REFUGE2 train pairs 70/15/15 when val/test ground-truth CSVs are absent so all splits have masks.
    if "val" in external_splits and "test" in external_splits:
        split_groups = {
            "train": labeled_train,
            "val": external_splits["val"],
            "test": external_splits["test"],
        }
    else:
        labels = [r[1] for r in labeled_train]
        tr, va, te = stratified_split(labeled_train, labels, splits["val"], splits["test"], seed)
        split_groups = {"train": tr, "val": va, "test": te}

    for split, group in split_groups.items():
        for p, lbl, m in group:
            label_name = LABELS[lbl]
            stem = f"REFUGE_{p.stem}"
            copy_image(p, out_dir / split / label_name / f"{stem}{p.suffix.lower()}")
            has_mask = False
            if m is not None:
                save_normalized_mask(m, out_dir / "masks" / split / f"{stem}.png")
                has_mask = True
            record_item(counts, "REFUGE2", split, label_name, has_mask)


def build_stem_index(root: Path, exts):
    idx = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            idx.setdefault(p.stem.lower(), []).append(p)
    return idx


def process_drishti(raw_dir: Path, out_dir: Path, splits, seed, counts):
    ds_dir = raw_dir / "DRISHTI-GS"
    if not ds_dir.is_dir():
        return
    all_images = sorted(
        p for p in ds_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        and "gt" not in [part.lower() for part in p.parts]
        and "softmap" not in p.name.lower()
        and "mask" not in p.name.lower()
    )
    if not all_images:
        return

    gt_map = {}
    for p in ds_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xlsm"}:
            rows = read_table_rows(p)
            if not rows:
                continue
            fname_col = find_col(rows[0], ["drishti", "image", "filename", "file", "name", "id"])
            lbl_col = find_col(rows[0], ["total", "glaucoma", "diagnosis", "label", "class", "cdr"])
            if not fname_col or not lbl_col:
                continue
            for row in rows:
                fn = row.get(fname_col)
                lbl = parse_label_value(row.get(lbl_col))
                if fn is not None and lbl is not None:
                    stem = Path(str(fn).strip()).stem.lower()
                    gt_map[stem] = lbl
                    gt_map[stem.replace("_", "")] = lbl

    mask_files = [
        p for p in ds_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in MASK_EXTS
        and ("softmap" in p.name.lower() or "gt" in [part.lower() for part in p.parts] or "mask" in p.name.lower())
    ]
    od_map = {}
    oc_map = {}
    comb_map = {}
    for mp in mask_files:
        ml = mp.name.lower()
        base = ml.replace("_odsegsoftmap", "").replace("_cupsegsoftmap", "")
        stem = Path(base).stem
        if "odseg" in ml or "disc" in ml:
            od_map[stem] = mp
        elif "cupseg" in ml or "cup" in ml:
            oc_map[stem] = mp
        elif stem not in comb_map:
            comb_map[stem] = mp

    records = []
    for img_p in all_images:
        key = img_p.stem.lower()
# Prefer directory labels (glaucoma/normal) and threshold soft probability maps at 128.
        parent_name = img_p.parent.name.lower()
        if parent_name == "glaucoma":
            lbl = 1
        elif parent_name == "normal":
            lbl = 0
        else:
            lbl = gt_map.get(key, gt_map.get(key.replace("_", "")))
        if lbl is None:
            continue
        od_file = od_map.get(key)
        oc_file = oc_map.get(key)
        comb_file = comb_map.get(key)
        if comb_file == img_p:
            comb_file = None
        records.append((img_p, lbl, od_file, oc_file, comb_file))

    if not records:
        print("DRISHTI-GS skipped: no labeled image matches found")
        return

    labels = [r[1] for r in records]
    tr, va, te = stratified_split(records, labels, splits["val"], splits["test"], seed)
    for split, group in zip(SPLITS, (tr, va, te)):
        for img_p, lbl, od_file, oc_file, comb_file in group:
            label_name = LABELS[lbl]
            stem = f"DRISHTI_{img_p.stem}"
            copy_image(img_p, out_dir / split / label_name / f"{stem}{img_p.suffix.lower()}")
            has_mask = False
            dst_mask = out_dir / "masks" / split / f"{stem}.png"
            if od_file is not None and oc_file is not None:
                od_arr = (np.array(Image.open(od_file).convert("L")) >= 128).astype(np.uint8)
                oc_arr = (np.array(Image.open(oc_file).convert("L")) >= 128).astype(np.uint8)
                save_binary_disc_cup_mask(od_arr, oc_arr, dst_mask)
                has_mask = True
            elif comb_file is not None:
                save_normalized_mask(comb_file, dst_mask)
                has_mask = True
            record_item(counts, "DRISHTI-GS", split, label_name, has_mask)


def load_mat_mask(mat_path: Path):
    data = loadmat(str(mat_path))
    for key in ("maskFull", "mask", "seg", "label", "Mask"):
        if key in data and isinstance(data[key], np.ndarray) and data[key].ndim == 2:
            raw = data[key]
            out = np.full(raw.shape, 255, dtype=np.uint8)
            out[raw == 1] = 128
            out[raw == 2] = 0
            return out
    for key, val in data.items():
        if key.startswith("__"):
            continue
        if isinstance(val, np.ndarray) and val.ndim == 2 and val.size > 1000:
            uniq = set(np.unique(val).tolist())
            if uniq.issubset({0, 1, 2}):
                out = np.full(val.shape, 255, dtype=np.uint8)
                out[val == 1] = 128
                out[val == 2] = 0
                return out
    return None


def process_origa(raw_dir: Path, out_dir: Path, splits, seed, counts):
    ds_dir = raw_dir / "ORIGA-650"
    if not ds_dir.is_dir():
        return
# Scope inside the nested ORIGA folder to avoid scanning sibling bundle datasets.
    if (ds_dir / "ORIGA").is_dir():
        ds_dir = ds_dir / "ORIGA"
    csv_candidates = sorted(
        (p for p in ds_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xlsm"}),
        key=lambda p: (0 if "origalist" in p.name.lower() else 1, p.name.lower()),
    )
    if not csv_candidates:
        return

    gt_map = {}
    for cp in csv_candidates:
        rows = read_table_rows(cp)
        if not rows:
            continue
        fname_col = find_col(rows[0], ["filename", "image", "file", "name"])
        lbl_col = find_col(rows[0], ["glaucoma", "label", "diagnosis", "class"])
        if not fname_col or not lbl_col:
            continue
        for row in rows:
            fn = row.get(fname_col)
            lbl = parse_label_value(row.get(lbl_col))
            if fn is not None and lbl is not None:
                gt_map[Path(str(fn).strip()).stem.lower()] = lbl
        if gt_map:
            break

    if not gt_map:
        print("ORIGA-650 skipped: label CSV with Filename/Glaucoma columns not found")
        return

    direct_img_dir = ds_dir / "Images"
    direct_mask_dir = ds_dir / "Masks"
    img_index = {}
    mask_index = {}
    mat_index = {}

    if direct_img_dir.is_dir():
        for p in sorted(direct_img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                img_index[p.stem.lower()] = p
    if direct_mask_dir.is_dir():
        for p in sorted(direct_mask_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in MASK_EXTS:
                mask_index[p.stem.lower()] = p
    if not img_index or not mask_index:
        for p in ds_dir.rglob("*"):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            parts_lower = [part.lower() for part in p.parts]
            is_mask_dir = any("mask" in part or "seg" in part or "manual" in part for part in parts_lower)
            stem = p.stem.lower()
            if ext == ".mat":
                mat_index[stem] = p
            elif ext in MASK_EXTS and is_mask_dir and stem not in mask_index:
                mask_index[stem] = p
            elif ext in IMAGE_EXTS and not is_mask_dir and stem not in img_index:
                img_index[stem] = p
    else:
        for p in ds_dir.rglob("*.mat"):
            mat_index[p.stem.lower()] = p

    records = []
    for stem, lbl in sorted(gt_map.items()):
        img_p = img_index.get(stem)
        if img_p is None:
            continue
        mask_p = mask_index.get(stem)
        mat_p = mat_index.get(stem)
        records.append((img_p, lbl, mask_p, mat_p))

    if not records:
        print("ORIGA-650 skipped: no labeled image matches found")
        return

    labels = [r[1] for r in records]
    tr, va, te = stratified_split(records, labels, splits["val"], splits["test"], seed)
    tasks = []
    for split, group in zip(SPLITS, (tr, va, te)):
        for img_p, lbl, mask_p, mat_p in group:
            label_name = LABELS[lbl]
            stem = f"ORIGA_{img_p.stem}"
            dst_img = out_dir / split / label_name / f"{stem}{img_p.suffix.lower()}"
            dst_mask = out_dir / "masks" / split / f"{stem}.png"
            tasks.append((img_p, dst_img, mask_p, mat_p, dst_mask))
            record_item(counts, "ORIGA-650", split, label_name, mask_p is not None or mat_p is not None)

    def _write_origa(item):
        img_p, dst_img, mask_p, mat_p, dst_mask = item
        copy_image(img_p, dst_img)
        if mask_p is not None:
            save_normalized_mask(mask_p, dst_mask)
        elif mat_p is not None:
            arr = load_mat_mask(mat_p)
            if arr is not None:
                cv2.imwrite(str(dst_mask), arr, [cv2.IMWRITE_PNG_COMPRESSION, 1])

# Write images and normalized PNG masks concurrently to speed up large ORIGA files.
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_write_origa, tasks))


def render_labelme_mask(json_path: Path, shape_hw):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    h, w = shape_hw
    disc = np.zeros((h, w), dtype=np.uint8)
    cup = np.zeros((h, w), dtype=np.uint8)
    found = False
    for sh in data.get("shapes", []):
        name = str(sh.get("label", "")).lower()
        pts = np.array(sh.get("points", []), dtype=np.int32)
        if len(pts) < 3:
            continue
        if "cup" in name:
            cv2.fillPoly(cup, [pts], 1)
            found = True
        elif "disc" in name or "disk" in name:
            cv2.fillPoly(disc, [pts], 1)
            found = True
    if not found:
        return None
    out = np.full((h, w), 255, dtype=np.uint8)
    out[disc > 0] = 128
    out[cup > 0] = 0
    return out


def process_g1020(raw_dir: Path, out_dir: Path, splits, seed, counts):
    ds_dir = raw_dir / "G1020"
    if not ds_dir.is_dir():
        return
    csv_candidates = sorted(ds_dir.rglob("*.csv"))
    if not csv_candidates:
        return
    gt_map = {}
    for cp in csv_candidates:
        rows = read_table_rows(cp)
        if not rows:
            continue
        fname_col = find_col(rows[0], ["imageid", "filename", "image", "file"])
        lbl_col = find_col(rows[0], ["binarylabels", "glaucoma", "label"])
        if not fname_col or not lbl_col:
            continue
        for row in rows:
            fn = row.get(fname_col)
            lbl = parse_label_value(row.get(lbl_col))
            if fn is not None and lbl is not None:
                gt_map[Path(str(fn).strip()).stem.lower()] = lbl
        if gt_map:
            break
    if not gt_map:
        return

    img_index = {
        p.stem.lower(): p for p in ds_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        and "mask" not in [part.lower() for part in p.parts]
    }
    json_index = {p.stem.lower(): p for p in ds_dir.rglob("*.json")}
    records = []
    for stem, lbl in sorted(gt_map.items()):
        img_p = img_index.get(stem)
        if img_p is not None:
            records.append((img_p, lbl, json_index.get(stem)))
    if not records:
        return
    labels = [r[1] for r in records]
    tr, va, te = stratified_split(records, labels, splits["val"], splits["test"], seed)
    for split, group in zip(SPLITS, (tr, va, te)):
        for img_p, lbl, jp in group:
            label_name = LABELS[lbl]
            stem = f"G1020_{img_p.stem}"
            copy_image(img_p, out_dir / split / label_name / f"{stem}{img_p.suffix.lower()}")
            has_mask = False
            if jp is not None:
                with Image.open(img_p) as im:
                    w, h = im.size
                arr = render_labelme_mask(jp, (h, w))
                if arr is not None:
                    Image.fromarray(arr, mode="L").save(out_dir / "masks" / split / f"{stem}.png")
                    has_mask = True
            record_item(counts, "G1020", split, label_name, has_mask)


def save_manifest_and_print(out_dir: Path, counts):
    manifest = {"datasets": {}, "totals": {}}
    print(f"{'Dataset':<12} {'Train(N/G/M)':<18} {'Val(N/G/M)':<16} {'Test(N/G/M)':<16} {'Total':>6}")
    print("-" * 74)
    grand_total = 0
    grand_masks = 0
    split_totals = {s: {"normal": 0, "glaucoma": 0, "masks": 0} for s in SPLITS}
    for ds_name in sorted(counts.keys()):
        c = counts[ds_name]
        ds_total = 0
        ds_masks = 0
        ds_entry = {}
        cols = []
        for s in SPLITS:
            n = c[f"{s}/normal"]
            g = c[f"{s}/glaucoma"]
            m = c[f"{s}/masks"]
            ds_entry[s] = {"normal": n, "glaucoma": g, "masks": m, "total": n + g}
            split_totals[s]["normal"] += n
            split_totals[s]["glaucoma"] += g
            split_totals[s]["masks"] += m
            ds_total += n + g
            ds_masks += m
            cols.append(f"{n}/{g}/{m}")
        ds_entry["total"] = ds_total
        ds_entry["masks_total"] = ds_masks
        manifest["datasets"][ds_name] = ds_entry
        grand_total += ds_total
        grand_masks += ds_masks
        print(f"{ds_name:<12} {cols[0]:<18} {cols[1]:<16} {cols[2]:<16} {ds_total:>6}")

    manifest["totals"] = {"splits": split_totals, "images": grand_total, "masks": grand_masks}
    print("-" * 74)
    tcols = [f"{split_totals[s]['normal']}/{split_totals[s]['glaucoma']}/{split_totals[s]['masks']}" for s in SPLITS]
    print(f"{'TOTAL':<12} {tcols[0]:<18} {tcols[1]:<16} {tcols[2]:<16} {grand_total:>6}")
    print(f"Total images: {grand_total} | Total masks: {grand_masks}")
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def main():
    cfg = load_config()
    raw_dir = BASE_DIR / cfg["paths"]["raw_dir"]
    out_dir = BASE_DIR / cfg["paths"]["combined_dir"]
    splits = cfg["splits"]
    seed = int(cfg["seed"])

    reset_output_dirs(out_dir)
    counts = defaultdict(lambda: defaultdict(int))

    process_acrima(raw_dir, out_dir, splits, seed, counts)
    print("ACRIMA done", flush=True)
    process_rimone(raw_dir, out_dir, splits, seed, counts)
    print("RIM-ONE_DL done", flush=True)
    process_refuge2(raw_dir, out_dir, splits, seed, counts)
    print("REFUGE2 done", flush=True)
    process_drishti(raw_dir, out_dir, splits, seed, counts)
    print("DRISHTI-GS done", flush=True)
    process_origa(raw_dir, out_dir, splits, seed, counts)
    print("ORIGA-650 done", flush=True)
    process_g1020(raw_dir, out_dir, splits, seed, counts)

    save_manifest_and_print(out_dir, counts)


if __name__ == "__main__":
    main()
