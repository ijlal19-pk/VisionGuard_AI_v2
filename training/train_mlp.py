import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import save_confusion_matrix
from src.models import GlaucomaMLP, ResNet34CBAMMultiTask
from training.common import (
    build_dataloaders,
    build_train_eval_loader,
    evaluate_classifier,
    get_device,
    load_config,
    print_model_final_report,
    save_json,
    save_probs_npz,
    set_seed,
)


def _extract_embeddings(extractor, loader, device):
    feats_all, labels_all, fnames_all = [], [], []
    extractor.eval()
    with torch.no_grad():
        for images, labels, _, _, fnames in loader:
            images = images.to(device, non_blocking=True)
            feats = extractor.extract_features(images).cpu()
            feats_all.append(feats)
            labels_all.append(labels.clone())
            fnames_all.extend(list(fnames))
    return torch.cat(feats_all, dim=0), torch.cat(labels_all, dim=0), fnames_all


class _NamedTensorDataset(torch.utils.data.Dataset):
    def __init__(self, features, labels, filenames):
        self.features = features
        self.labels = labels
        self.filenames = filenames

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        return self.features[idx], int(self.labels[idx].item()), self.filenames[idx]


def run(cfg, model_dir, results_dir, smoke_test=False):
    set_seed(int(cfg["seed"]))
    device = get_device()
    m_cfg = cfg["training"]["mlp"]
    model_dir = Path(model_dir)
    results_dir = Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    teacher_path = model_dir / "teacher_resnet34.pth"
    extractor = ResNet34CBAMMultiTask(pretrained=False, dropout=0.3).to(device)
    extractor.load_state_dict(torch.load(teacher_path, map_location=device, weights_only=True))
    extractor.eval()

    epochs = 2 if smoke_test else int(m_cfg["epochs"])
    batch_size = min(int(m_cfg["batch_size"]), 4) if smoke_test else int(m_cfg["batch_size"])

    train_loader, val_loader, test_loader = build_dataloaders(cfg, 32, device, smoke_test=smoke_test)
    train_eval_loader = build_train_eval_loader(cfg, 32, device, smoke_test=smoke_test)
    # Extract 512-dim embeddings once so MLP training runs in seconds without re-running CNN passes.
    tr_x, tr_y, _ = _extract_embeddings(extractor, train_loader, device)
    tr_eval_x, tr_eval_y, tr_eval_fn = _extract_embeddings(extractor, train_eval_loader, device)
    va_x, va_y, va_fn = _extract_embeddings(extractor, val_loader, device)
    te_x, te_y, te_fn = _extract_embeddings(extractor, test_loader, device)

    del extractor

    feat_train_loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=batch_size, shuffle=True, drop_last=len(tr_x) % batch_size == 1)
    feat_train_eval_loader = DataLoader(_NamedTensorDataset(tr_eval_x, tr_eval_y, tr_eval_fn), batch_size=batch_size, shuffle=False)
    feat_val_loader = DataLoader(_NamedTensorDataset(va_x, va_y, va_fn), batch_size=batch_size, shuffle=False)
    feat_test_loader = DataLoader(_NamedTensorDataset(te_x, te_y, te_fn), batch_size=batch_size, shuffle=False)

    model = GlaucomaMLP(in_dim=int(tr_x.shape[1]), dropout=float(m_cfg["dropout"])).to(device)
    criterion = nn.CrossEntropyLoss()
    loss_fn = lambda cls_out, labels: criterion(cls_out, labels)
    optimizer = optim.AdamW(model.parameters(), lr=float(m_cfg["lr"]), weight_decay=float(m_cfg["weight_decay"]))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    weight_path = model_dir / "mlp_baseline.pth"
    best_score = -1.0
    history = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_auc": [],
    }

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        train_correct = 0
        total = 0

        for bx, by in feat_train_loader:
            if bx.size(0) < 2:
                continue
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)
            train_correct += int((logits.argmax(dim=1) == by).sum().item())
            total += bx.size(0)

        scheduler.step()
        val_metrics, _, _, _ = evaluate_classifier(
            model,
            feat_val_loader,
            device,
            "mlp_baseline",
            weight_path,
            results_dir,
            save_plots=False,
            sample_input_shape=(1, int(tr_x.shape[1])),
            loss_fn=loss_fn,
            measure_latency=False,
        )
        test_ep_metrics, _, _, _ = evaluate_classifier(
            model,
            feat_test_loader,
            device,
            "mlp_baseline",
            weight_path,
            results_dir,
            save_plots=False,
            sample_input_shape=(1, int(tr_x.shape[1])),
            loss_fn=loss_fn,
            measure_latency=False,
        )
        score = float(val_metrics["auc_roc"])
        train_loss = running_loss / max(total, 1)
        train_acc = train_correct / max(total, 1)

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["test_loss"].append(test_ep_metrics["loss"])
        history["test_acc"].append(test_ep_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_auc"].append(val_metrics["auc_roc"])
        history["val_acc"].append(val_metrics["accuracy"])

        if score >= best_score:
            best_score = score
            torch.save(model.state_dict(), weight_path)

        elapsed = time.perf_counter() - t0
        print(
            f"[mlp] epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"test_loss={test_ep_metrics['loss']:.4f} test_acc={test_ep_metrics['accuracy']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_auc={val_metrics['auc_roc']:.4f} ({elapsed:.2f}s)",
            flush=True,
        )

    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    train_metrics, train_probs, train_labels, train_fnames = evaluate_classifier(
        model,
        feat_train_eval_loader,
        device,
        "mlp_baseline",
        weight_path,
        results_dir,
        save_plots=False,
        sample_input_shape=(1, int(tr_x.shape[1])),
        loss_fn=loss_fn,
        measure_latency=False,
    )
    save_confusion_matrix(
        np.asarray(train_metrics["confusion_matrix"]),
        "Train Confusion Matrix - mlp_baseline",
        results_dir / "plots" / "mlp_baseline_train_cm.png",
    )
    _, val_probs, val_labels, val_fnames = evaluate_classifier(
        model,
        feat_val_loader,
        device,
        "mlp_baseline",
        weight_path,
        results_dir,
        save_plots=False,
        sample_input_shape=(1, int(tr_x.shape[1])),
        loss_fn=loss_fn,
        measure_latency=False,
    )
    test_metrics, test_probs, test_labels, test_fnames = evaluate_classifier(
        model,
        feat_test_loader,
        device,
        "mlp_baseline",
        weight_path,
        results_dir,
        save_plots=True,
        sample_input_shape=(1, int(tr_x.shape[1])),
        loss_fn=loss_fn,
        measure_latency=True,
    )

    test_metrics["train"] = {
        k: train_metrics[k]
        for k in ("loss", "accuracy", "precision", "recall", "f1", "sensitivity", "specificity", "auc_roc", "confusion_matrix")
    }
    print_model_final_report("mlp_baseline", test_metrics["train"], test_metrics)

    save_probs_npz(results_dir / "probs" / "mlp_train.npz", train_probs, train_labels, train_fnames)
    save_probs_npz(results_dir / "probs" / "mlp_val.npz", val_probs, val_labels, val_fnames)
    save_probs_npz(results_dir / "probs" / "mlp_test.npz", test_probs, test_labels, test_fnames)
    save_json(results_dir / "mlp_history.json", history)
    save_json(results_dir / "mlp_metrics.json", test_metrics)
    return test_metrics


def main():
    cfg = load_config()
    run(cfg, BASE_DIR / cfg["paths"]["model_dir"], BASE_DIR / cfg["paths"]["results_dir"], smoke_test=False)


if __name__ == "__main__":
    main()
