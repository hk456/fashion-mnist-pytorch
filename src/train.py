"""Train and evaluate a Fashion-MNIST classifier.

    python -m src.train                      # CNN, 20 epochs
    python -m src.train --model mlp          # fully connected baseline
    python -m src.train --subset 2000 --epochs 2 --num-workers 0   # quick smoke test

Outputs:
    models/<model>.pt            best checkpoint (cnn.pt or mlp.pt), chosen on validation accuracy
    models/<model>_metrics.json  test accuracy, per-class scores, training info
    reports/<model>_*.png        training curves, confusion matrix, worst mistakes
    samples/*.png              one test image per class (used by the demo app)
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import datasets
from tqdm import tqdm

from .data import CLASSES, get_loaders
from .model import build_model, count_parameters


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", choices=["cnn", "mlp"], default="cnn")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--subset", type=int, default=None, help="use only N samples (smoke test)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="models")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--samples-dir", default="samples")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in tqdm(loader, leave=False, desc="train"):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Return loss, accuracy, and all probabilities / labels (in loader order)."""
    model.eval()
    total_loss, n = 0.0, 0
    probs, labels = [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += criterion(logits, y).item() * y.size(0)
        n += y.size(0)
        probs.append(torch.softmax(logits, 1).cpu())
        labels.append(y.cpu())
    probs, labels = torch.cat(probs), torch.cat(labels)
    acc = (probs.argmax(1) == labels).float().mean().item()
    return total_loss / n, acc, probs.numpy(), labels.numpy()


# ----------------------------------------------------------------- reports
def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(epochs, history["train_loss"], label="train")
    ax[0].plot(epochs, history["val_loss"], label="validation")
    ax[0].set(title="Loss", xlabel="epoch"); ax[0].legend()
    ax[1].plot(epochs, history["train_acc"], label="train")
    ax[1].plot(epochs, history["val_acc"], label="validation")
    ax[1].set(title="Accuracy", xlabel="epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_confusion(cm, path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="True", title="Confusion matrix (rows sum to 1)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)


def plot_mistakes(images, probs, labels, path, n=16):
    """The test images the model got wrong with the highest confidence."""
    preds = probs.argmax(1)
    wrong = np.where(preds != labels)[0]
    if len(wrong) == 0:
        return
    wrong = wrong[np.argsort(-probs[wrong, preds[wrong]])][:n]
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8, 2.3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"true: {CLASSES[labels[i]]}\npred: {CLASSES[preds[i]]} "
                     f"({probs[i, preds[i]]:.0%})", fontsize=8)
    fig.suptitle("Most confident mistakes on the test set")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def export_samples(images, labels, out_dir):
    """Save one example per class so the demo app has images to try."""
    from PIL import Image
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in range(10):
        i = int(np.where(labels == c)[0][0])
        name = f"{c}_{CLASSES[c].replace('/', '_').replace(' ', '_')}.png"
        Image.fromarray(images[i]).save(out_dir / name)


# -------------------------------------------------------------------- main
def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir, reports_dir = Path(args.out_dir), Path(args.reports_dir)
    out_dir.mkdir(exist_ok=True); reports_dir.mkdir(exist_ok=True)

    print(f"device: {device} | torch {torch.__version__}")
    train_loader, val_loader, test_loader = get_loaders(
        args.data_dir, args.batch_size, seed=args.seed,
        num_workers=args.num_workers, subset=args.subset)
    print(f"train {len(train_loader.dataset)} | val {len(val_loader.dataset)} | "
          f"test {len(test_loader.dataset)}")

    model = build_model(args.model).to(device)
    print(f"model: {args.model} ({count_parameters(model):,} parameters)")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_val, best_epoch = 0.0, 0
    ckpt_path = out_dir / f"{args.model}.pt"
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                          scaler, device, use_amp)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)
        flag = ""
        if va_acc > best_val:
            best_val, best_epoch, flag = va_acc, epoch, "  <- best"
            torch.save({"arch": args.model, "state_dict": model.state_dict(),
                        "classes": CLASSES}, ckpt_path)
        print(f"epoch {epoch:2d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}{flag}")
    train_time = time.time() - start

    # Final evaluation: the test set is touched exactly once, with the best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    te_loss, te_acc, probs, labels = evaluate(model, test_loader, criterion, device)
    preds = probs.argmax(1)
    cm = confusion_matrix(labels, preds, labels=range(10))
    report = classification_report(labels, preds, target_names=CLASSES, output_dict=True,
                                   zero_division=0)

    raw = datasets.FashionMNIST(args.data_dir, train=False)
    images = raw.data.numpy()[:len(labels)]
    plot_curves(history, reports_dir / f"{args.model}_training_curves.png")
    plot_confusion(cm, reports_dir / f"{args.model}_confusion_matrix.png")
    plot_mistakes(images, probs, labels, reports_dir / f"{args.model}_mistakes.png")
    export_samples(images, labels, Path(args.samples_dir))

    off_diag = cm.copy(); np.fill_diagonal(off_diag, 0)
    top_confusions = [
        {"true": CLASSES[i], "predicted": CLASSES[j], "count": int(off_diag[i, j])}
        for i, j in zip(*np.unravel_index(np.argsort(-off_diag, axis=None)[:5], off_diag.shape))
    ]
    metrics = {
        "model": args.model, "parameters": count_parameters(model),
        "epochs": args.epochs, "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val, 4),
        "test_accuracy": round(te_acc, 4), "test_loss": round(te_loss, 4),
        "per_class_f1": {c: round(report[c]["f1-score"], 4) for c in CLASSES},
        "top_confusions": top_confusions,
        "train_seconds": round(train_time, 1), "device": str(device),
        "seed": args.seed, "subset": args.subset, "torch": torch.__version__,
    }
    (out_dir / f"{args.model}_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nTEST accuracy: {te_acc:.4f} | loss {te_loss:.4f} "
          f"(best val epoch {best_epoch}, {train_time:.0f}s)")
    print("Most confused:", "; ".join(
        f"{t['true']} -> {t['predicted']} ({t['count']})" for t in top_confusions[:3]))
    print("\nFor the README:")
    print(f"| {args.model.upper()} | {count_parameters(model):,} | {te_acc:.2%} |")


if __name__ == "__main__":
    main()