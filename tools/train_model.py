"""Train the baseline 4-layer CNN on synthetic chest X-ray-like images.

Usage (from the project root):
    python tools/train_model.py --epochs 20

Writes:
    artifacts/model.pt                 - trained state dict
    artifacts/train_metrics.json       - loss / accuracy history
    docs/figures/training_curves.png   - training curves
    docs/figures/synthetic_samples.png - sample synthetic images
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import (ARTIFACTS_DIR, FIGURES_DIR, IN_DIM, N_CLASSES,
                        TRAIN, TRAIN_METRICS_PATH)
from app.models import SimpleCNN4
from app.synthetic_data import get_data, save_sample_figure


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        out = model(xb)
        correct += (out.argmax(dim=1) == yb).sum().item()
        total += yb.size(0)
    return correct / max(total, 1)


def plot_curves(history: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, history["loss"], marker="o", color="#e8590c")
    ax1.set_title("Training loss"); ax1.set_xlabel("epoch"); ax1.set_ylabel("loss")
    ax1.grid(alpha=0.3)
    ax2.plot(epochs, history["train_acc"], marker="o", label="train", color="#1864ab")
    ax2.plot(epochs, history["test_acc"], marker="s", label="test", color="#0ca678")
    ax2.set_title("Accuracy (polynomial-ReLU MLP)"); ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.suptitle("Baseline CNN - training curves")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description="Train the baseline CNN")
    ap.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    ap.add_argument("--batch-size", type=int, default=TRAIN["batch_size"])
    ap.add_argument("--lr", type=float, default=TRAIN["lr"])
    ap.add_argument("--weight-decay", type=float, default=TRAIN["weight_decay"])
    ap.add_argument("--train-size", type=int, default=4000)
    ap.add_argument("--test-size", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-regen", action="store_true",
                    help="regenerate the synthetic dataset instead of using cache")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[data] generating {args.train_size} train / {args.test_size} test "
          f"synthetic images (seed={args.seed})...")
    X_train, y_train, X_test, y_test = get_data(
        n_train=args.train_size, n_test=args.test_size,
        seed=args.seed, force=args.force_regen)

    tr = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    te = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    train_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(te, batch_size=args.batch_size, shuffle=False)

    model = SimpleCNN4(in_dim=IN_DIM, n_classes=N_CLASSES)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    print(f"[model] {model}")
    print(f"[train] epochs={args.epochs} batch={args.batch_size} lr={args.lr}")

    history = {"loss": [], "train_acc": [], "test_acc": []}
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, correct, total = [], 0, 0
        for xb, yb in train_loader:
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            correct += (out.argmax(dim=1) == yb).sum().item()
            total += yb.size(0)
        train_acc = correct / total
        test_acc = evaluate(model, test_loader)
        history["loss"].append(float(np.mean(losses)))
        history["train_acc"].append(float(train_acc))
        history["test_acc"].append(float(test_acc))
        print(f"  epoch {epoch:3d} | loss {np.mean(losses):.4f} "
              f"| train {train_acc:.3f} | test {test_acc:.3f}")
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), ARTIFACTS_DIR / "model.pt")

    history["best_test_acc"] = best_acc
    history["final_test_acc"] = history["test_acc"][-1]
    history["n_params"] = sum(p.numel() for p in model.parameters())
    with open(TRAIN_METRICS_PATH, "w") as f:
        json.dump(history, f, indent=2)

    plot_curves(history, FIGURES_DIR / "training_curves.png")
    save_sample_figure(FIGURES_DIR / "synthetic_samples.png")

    print(f"\n[done] best test accuracy: {best_acc:.4f}")
    print(f"  weights        -> artifacts/model.pt")
    print(f"  curves         -> docs/figures/training_curves.png")
    print(f"  sample images  -> docs/figures/synthetic_samples.png")


if __name__ == "__main__":
    main()
