import argparse
import shutil
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from training import train_deit, train_ensemble, train_mlp, train_student_kd, train_teacher
from training.common import clear_cuda, format_confusion_matrix_block, load_config


def _fmt_num(val, pct=False):
    if val is None:
        return "N/A"
    if pct:
        return f"{val * 100:.2f}%"
    return f"{val:.4f}"


def _print_summary(summary: dict):
    model_order = ("mlp", "teacher", "student", "deit", "ensemble")

    print("\n" + "=" * 92)
    print("FINAL TRAINING METRICS SUMMARY (ALL MODELS)")
    print("-" * 92)
    print(f"{'Model':<12} {'Loss':>8} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Spec':>8} {'AUC':>8}")
    print("-" * 92)
    for key in model_order:
        m = summary["models"].get(key)
        if not m:
            continue
        tr = m.get("train") or {}
        print(
            f"{key:<12} {_fmt_num(tr.get('loss')):>8} {_fmt_num(tr.get('accuracy'), True):>8} "
            f"{_fmt_num(tr.get('precision'), True):>8} {_fmt_num(tr.get('recall'), True):>8} "
            f"{_fmt_num(tr.get('f1'), True):>8} {_fmt_num(tr.get('specificity'), True):>8} "
            f"{_fmt_num(tr.get('auc_roc')):>8}"
        )
    print("=" * 92)

    print("\n" + "=" * 126)
    print("FINAL TESTING METRICS SUMMARY (ALL MODELS)")
    print("-" * 126)
    print(
        f"{'Model':<12} {'Loss':>7} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} "
        f"{'Spec':>7} {'AUC':>7} {'OD Dice':>8} {'OC Dice':>8} {'CDR MAE':>8} {'Params':>11} {'MB':>7}"
    )
    print("-" * 126)
    for key in model_order:
        m = summary["models"].get(key)
        if not m:
            continue
        seg = m.get("segmentation") or {}
        od = f"{seg['disc_dice']:.4f}" if seg.get("disc_dice") is not None else "N/A"
        oc = f"{seg['cup_dice']:.4f}" if seg.get("cup_dice") is not None else "N/A"
        mae = f"{seg['cdr_mae']:.4f}" if seg.get("cdr_mae") is not None else "N/A"
        print(
            f"{key:<12} {_fmt_num(m.get('loss')):>7} {_fmt_num(m.get('accuracy'), True):>7} "
            f"{_fmt_num(m.get('precision'), True):>7} {_fmt_num(m.get('recall'), True):>7} "
            f"{_fmt_num(m.get('f1'), True):>7} {_fmt_num(m.get('specificity'), True):>7} "
            f"{_fmt_num(m.get('auc_roc')):>7} {od:>8} {oc:>8} {mae:>8} "
            f"{m['params']:>11,} {m['size_mb']:>7.2f}"
        )
    print("=" * 126)

    print("\n" + "=" * 78)
    print("ALL CONFUSION MATRICES (TRAINING & TESTING)")
    print("=" * 78)
    for key in model_order:
        m = summary["models"].get(key)
        if not m:
            continue
        tr = m.get("train") or {}
        if tr.get("confusion_matrix") is not None:
            print(format_confusion_matrix_block(f"{key.upper()} - Training Confusion Matrix", tr["confusion_matrix"]))
        if m.get("confusion_matrix") is not None:
            print(format_confusion_matrix_block(f"{key.upper()} - Testing Confusion Matrix", m["confusion_matrix"]))
        print("-" * 78)
    print("=" * 78)


def _stage_done(model_dir: Path, results_dir: Path, weight_name: str, metrics_name: str) -> bool:
    return (model_dir / weight_name).is_file() and (results_dir / metrics_name).is_file()


def _execute_pipeline(cfg, model_dir: Path, results_dir: Path, smoke_test=False, skip_existing=False):
    stages = [
        ("teacher", "teacher_resnet34.pth", "teacher_metrics.json", train_teacher.run),
        ("student", "student_effnetb0.pth", "student_metrics.json", train_student_kd.run),
        ("deit", "deit_tiny.pth", "deit_metrics.json", train_deit.run),
        ("mlp", "mlp_baseline.pth", "mlp_metrics.json", train_mlp.run),
    ]
    for name, w_file, m_file, fn in stages:
        if skip_existing and _stage_done(model_dir, results_dir, w_file, m_file):
            print(f"[{name}] skipped (existing artifacts found)", flush=True)
            continue
        fn(cfg, model_dir, results_dir, smoke_test=smoke_test)
        # Release GPU memory between stages so peak VRAM stays well within 8 GB.
        clear_cuda()

    summary = train_ensemble.run(cfg, model_dir, results_dir)
    _print_summary(summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    if args.smoke_test:
        tmp_dir = Path(tempfile.mkdtemp(prefix="vg_v2_smoke_"))
        try:
            model_dir = tmp_dir / "model"
            results_dir = tmp_dir / "results"
            _execute_pipeline(cfg, model_dir, results_dir, smoke_test=True, skip_existing=False)
            required = [
                model_dir / "teacher_resnet34.pth",
                model_dir / "student_effnetb0.pth",
                model_dir / "deit_tiny.pth",
                model_dir / "mlp_baseline.pth",
                model_dir / "ensemble_meta.json",
                results_dir / "benchmark_summary.json",
            ]
            missing = [str(p.name) for p in required if not p.is_file()]
            if missing:
                raise RuntimeError(f"Missing smoke artifacts: {missing}")
            print("SMOKE_TEST_OK", flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        model_dir = BASE_DIR / cfg["paths"]["model_dir"]
        results_dir = BASE_DIR / cfg["paths"]["results_dir"]
        _execute_pipeline(cfg, model_dir, results_dir, smoke_test=False, skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
