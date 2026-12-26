import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import torch
import torch.optim as optim

from src.losses import DistillationLoss
from src.metrics import save_confusion_matrix
from src.models import EfficientNetB0CBAMMultiTask, ResNet34CBAMMultiTask
from training.common import (
    build_dataloaders,
    build_train_eval_loader,
    evaluate_multitask,
    get_device,
    load_config,
    make_amp_objects,
    make_differential_optimizer,
    print_model_final_report,
    save_json,
    save_probs_npz,
    set_seed,
)


def _param_groups(model):
    backbone_ids = {id(p) for p in model.features.parameters()}
    backbone_params = [p for p in model.parameters() if id(p) in backbone_ids]
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    return backbone_params, head_params


def run(cfg, model_dir, results_dir, smoke_test=False):
    set_seed(int(cfg["seed"]))
    device = get_device()
    s_cfg = cfg["training"]["student"]
    model_dir = Path(model_dir)
    results_dir = Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    teacher_path = model_dir / "teacher_resnet34.pth"
    teacher = ResNet34CBAMMultiTask(pretrained=False, dropout=0.3).to(device)
    teacher.load_state_dict(torch.load(teacher_path, map_location=device, weights_only=True))
    teacher.eval()
    # Keep the trained teacher frozen to supply soft logits and mask targets.
    for p in teacher.parameters():
        p.requires_grad = False

    epochs = 1 if smoke_test else int(s_cfg["epochs"])
    freeze_epochs = 0 if smoke_test else int(s_cfg["freeze_epochs"])
    batch_size = int(s_cfg["batch_size"])

    train_loader, val_loader, test_loader = build_dataloaders(cfg, batch_size, device, smoke_test=smoke_test)
    train_eval_loader = build_train_eval_loader(cfg, batch_size, device, smoke_test=smoke_test)
    model = EfficientNetB0CBAMMultiTask(pretrained=not smoke_test, dropout=0.3).to(device)
    criterion = DistillationLoss(
        temp=float(s_cfg["kd_temp"]),
        kd_cls_weight=float(s_cfg["kd_cls_weight"]),
        kd_seg_weight=float(s_cfg["kd_seg_weight"]),
        label_smoothing=float(s_cfg["label_smoothing"]),
    )

    def loss_fn(images, s_cls, s_seg, labels, masks, has_mask):
        t_cls, t_seg = teacher(images)
        return criterion(s_cls, s_seg, t_cls, t_seg, labels, masks, has_mask)[0]

    use_amp, scaler = make_amp_objects(device, cfg)

    if freeze_epochs > 0:
        model.freeze_backbone()
    else:
        model.unfreeze_backbone()

    b_params, h_params = _param_groups(model)
    optimizer = make_differential_optimizer(
        b_params, h_params, float(s_cfg["lr_backbone"]), float(s_cfg["lr_head"]), float(s_cfg["weight_decay"])
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    weight_path = model_dir / "student_effnetb0.pth"
    best_score = -1.0
    history = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_auc": [],
        "val_mean_dice": [],
    }

    for epoch in range(1, epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            model.unfreeze_backbone()
            b_params, h_params = _param_groups(model)
            optimizer = make_differential_optimizer(
                b_params, h_params, float(s_cfg["lr_backbone"]), float(s_cfg["lr_head"]), float(s_cfg["weight_decay"])
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - freeze_epochs, 1))

        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        train_correct = 0
        total = 0

        for images, labels, masks, has_mask, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            has_mask = has_mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                s_cls, s_seg = model(images)
                with torch.no_grad():
                    t_cls, t_seg = teacher(images)
                loss, _, _, _, _ = criterion(s_cls, s_seg, t_cls, t_seg, labels, masks, has_mask)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            train_correct += int((s_cls.argmax(dim=1) == labels).sum().item())
            total += images.size(0)

        scheduler.step()
        val_metrics, _, _, _ = evaluate_multitask(
            model, val_loader, device, "student", weight_path, results_dir, save_plots=False, loss_fn=loss_fn, measure_latency=False
        )
        test_ep_metrics, _, _, _ = evaluate_multitask(
            model, test_loader, device, "student", weight_path, results_dir, save_plots=False, loss_fn=loss_fn, measure_latency=False
        )
        mean_dice = val_metrics["segmentation"]["mean_dice"] or 0.0
        # Balance ground-truth supervision with soft-logit KL and soft-mask Dice distillation.
        score = float(val_metrics["auc_roc"]) + 0.5 * float(mean_dice)
        train_loss = running_loss / max(total, 1)
        train_acc = train_correct / max(total, 1)

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["test_loss"].append(test_ep_metrics["loss"])
        history["test_acc"].append(test_ep_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_auc"].append(val_metrics["auc_roc"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_mean_dice"].append(mean_dice)

        if score >= best_score:
            best_score = score
            torch.save(model.state_dict(), weight_path)

        elapsed = time.perf_counter() - t0
        print(
            f"[student] epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"test_loss={test_ep_metrics['loss']:.4f} test_acc={test_ep_metrics['accuracy']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_auc={val_metrics['auc_roc']:.4f} "
            f"val_dice={mean_dice:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    train_metrics, train_probs, train_labels, train_fnames = evaluate_multitask(
        model, train_eval_loader, device, "student", weight_path, results_dir, save_plots=False, loss_fn=loss_fn, measure_latency=False
    )
    save_confusion_matrix(
        np.asarray(train_metrics["confusion_matrix"]),
        "Train Confusion Matrix - student",
        results_dir / "plots" / "student_train_cm.png",
    )
    _, val_probs, val_labels, val_fnames = evaluate_multitask(
        model, val_loader, device, "student", weight_path, results_dir, save_plots=False, loss_fn=loss_fn, measure_latency=False
    )
    test_metrics, test_probs, test_labels, test_fnames = evaluate_multitask(
        model, test_loader, device, "student", weight_path, results_dir, save_plots=True, loss_fn=loss_fn, measure_latency=True
    )

    test_metrics["train"] = {
        k: train_metrics[k]
        for k in ("loss", "accuracy", "precision", "recall", "f1", "sensitivity", "specificity", "auc_roc", "confusion_matrix", "segmentation")
    }
    print_model_final_report("student", test_metrics["train"], test_metrics)

    save_probs_npz(results_dir / "probs" / "student_train.npz", train_probs, train_labels, train_fnames)
    save_probs_npz(results_dir / "probs" / "student_val.npz", val_probs, val_labels, val_fnames)
    save_probs_npz(results_dir / "probs" / "student_test.npz", test_probs, test_labels, test_fnames)
    save_json(results_dir / "student_history.json", history)
    save_json(results_dir / "student_metrics.json", test_metrics)
    return test_metrics


def main():
    cfg = load_config()
    run(cfg, BASE_DIR / cfg["paths"]["model_dir"], BASE_DIR / cfg["paths"]["results_dir"], smoke_test=False)


if __name__ == "__main__":
    main()
