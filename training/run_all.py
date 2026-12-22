import argparse
import shutil
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from training import train_deit, train_ensemble, train_mlp, train_student_kd, train_teacher
from training.common import clear_cuda, load_config


def _print_summary(summary: dict):
    print("\n" + "=" * 96)
    print(f"{'Model':<14} {'Acc':>7} {'Sens':>7} {'Spec':>7} {'AUC':>7} {'OD Dice':>8} {'OC Dice':>8} {'CDR MAE':>8} {'Params':>11} {'MB':>7}")
    print("-" * 96)
    for key in ("mlp", "teacher", "student", "deit", "ensemble"):
        m = summary["models"].get(key)
        if not m:
            continue
        seg = m.get("segmentation") or {}
        od = f"{seg['disc_dice']:.4f}" if seg.get("disc_dice") is not None else "N/A"
        oc = f"{seg['cup_dice']:.4f}" if seg.get("cup_dice") is not None else "N/A"
        mae = f"{seg['cdr_mae']:.4f}" if seg.get("cdr_mae") is not None else "N/A"
        print(
            f"{key:<14} {m['accuracy']*100:>6.2f}% {m['sensitivity']*100:>6.2f}% "
            f"{m['specificity']*100:>6.2f}% {m['auc_roc']:>7.4f} {od:>8} {oc:>8} {mae:>8} "
            f"{m['params']:>11,} {m['size_mb']:>7.2f}"
        )
    print("=" * 96)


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
