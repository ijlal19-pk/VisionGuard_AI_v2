import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import torch
import torch.nn as nn
import torch.optim as optim

from src.models import DeiTTinyClassifier
from training.common import (
    build_dataloaders,
    evaluate_classifier,
    get_device,
    load_config,
    make_amp_objects,
    make_differential_optimizer,
    save_json,
    save_probs_npz,
    set_seed,
)


def _param_groups(model):
    backbone_params, head_params = [], []
    for name, p in model.model.named_parameters():
        if name.startswith("head"):
            head_params.append(p)
        else:
            backbone_params.append(p)
    return backbone_params, head_params


def run(cfg, model_dir, results_dir, smoke_test=False):
    set_seed(int(cfg["seed"]))
    device = get_device()
    d_cfg = cfg["training"]["transformer"]
    model_dir = Path(model_dir)
    results_dir = Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    epochs = 1 if smoke_test else int(d_cfg["epochs"])
    freeze_epochs = 0 if smoke_test else int(d_cfg["freeze_epochs"])
    batch_size = int(d_cfg["batch_size"])

    train_loader, val_loader, test_loader = build_dataloaders(cfg, batch_size, device, smoke_test=smoke_test)
    model = DeiTTinyClassifier(pretrained=not smoke_test, drop_rate=0.2).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(d_cfg["label_smoothing"]))
    use_amp, scaler = make_amp_objects(device, cfg)

    if freeze_epochs > 0:
        model.freeze_backbone()
    else:
        model.unfreeze_backbone()

    b_params, h_params = _param_groups(model)
    optimizer = make_differential_optimizer(
        b_params, h_params, float(d_cfg["lr_backbone"]), float(d_cfg["lr_head"]), float(d_cfg["weight_decay"])
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    weight_path = model_dir / "deit_tiny.pth"
    best_score = -1.0
    history = {"train_loss": [], "val_auc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            model.unfreeze_backbone()
            b_params, h_params = _param_groups(model)
            optimizer = make_differential_optimizer(
                b_params, h_params, float(d_cfg["lr_backbone"]), float(d_cfg["lr_head"]), float(d_cfg["weight_decay"])
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - freeze_epochs, 1))

        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        total = 0

        for images, labels, _, _, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            total += images.size(0)

        scheduler.step()
        val_metrics, _, _, _ = evaluate_classifier(
            model, val_loader, device, "deit_tiny", weight_path, results_dir, save_plots=False
        )
        score = float(val_metrics["auc_roc"])
        train_loss = running_loss / max(total, 1)

        history["train_loss"].append(round(train_loss, 4))
        history["val_auc"].append(val_metrics["auc_roc"])
        history["val_acc"].append(val_metrics["accuracy"])

        if score >= best_score:
            best_score = score
            torch.save(model.state_dict(), weight_path)

        elapsed = time.perf_counter() - t0
        print(
            f"[deit_tiny] epoch {epoch}/{epochs} loss={train_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_auc={val_metrics['auc_roc']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    _, val_probs, val_labels, val_fnames = evaluate_classifier(
        model, val_loader, device, "deit_tiny", weight_path, results_dir, save_plots=False
    )
    test_metrics, test_probs, test_labels, test_fnames = evaluate_classifier(
        model, test_loader, device, "deit_tiny", weight_path, results_dir, save_plots=True
    )

    save_probs_npz(results_dir / "probs" / "deit_val.npz", val_probs, val_labels, val_fnames)
    save_probs_npz(results_dir / "probs" / "deit_test.npz", test_probs, test_labels, test_fnames)
    save_json(results_dir / "deit_history.json", history)
    save_json(results_dir / "deit_metrics.json", test_metrics)
    return test_metrics


def main():
    cfg = load_config()
    run(cfg, BASE_DIR / cfg["paths"]["model_dir"], BASE_DIR / cfg["paths"]["results_dir"], smoke_test=False)


if __name__ == "__main__":
    main()
