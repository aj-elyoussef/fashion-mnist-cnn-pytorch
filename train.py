"""Train a model, keep the best validation checkpoint, then test it once.

Usage:
    python train.py --model cnn
    python train.py --model mlp
"""
import argparse
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import CLASS_NAMES, load_data, random_shift
from src.metrics import accuracy, confusion_matrix, per_class_report
from src.model import MODELS, count_parameters
from src.report import plot_confusion, plot_history, update_readme

ROOT = Path(__file__).resolve().parent


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None, augment=False):
    """One pass over the data. Trains only if an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total_loss, targets, preds = 0.0, [], []
    for images, labels in loader:
        if augment:
            images = random_shift(images)
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, labels)
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        total_loss += loss.item() * len(labels)
        targets.extend(labels.tolist())
        preds.extend(logits.argmax(dim=1).tolist())
    matrix = confusion_matrix(targets, preds, len(CLASS_NAMES))
    return total_loss / len(targets), accuracy(matrix), matrix


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS), default="cnn")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3, help="peak learning rate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "results" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = load_data(args.data_dir, args.batch_size, args.seed)
    model = MODELS[args.model]().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader)
    )
    print(f"Model: {args.model} | parameters: {count_parameters(model):,} | device: {device}")

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_acc, checkpoint = -1.0, out_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, _ = run_epoch(
            model, train_loader, loss_fn, device, optimizer, scheduler, augment=True
        )
        val_loss, val_acc, _ = run_epoch(model, val_loader, loss_fn, device)
        for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[key].append(value)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} "
              f"acc {train_acc:.2%} | val loss {val_loss:.4f} acc {val_acc:.2%}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), checkpoint)

    # The test set is used only here, after the checkpoint has been chosen.
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test_loss, test_acc, matrix = run_epoch(model, test_loader, loss_fn, device)
    precision, recall, f1 = per_class_report(matrix)

    metrics = {
        "model": args.model,
        "parameters": count_parameters(model),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "peak_learning_rate": args.lr,
        "seed": args.seed,
        "device": device.type,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "best_val_accuracy": best_acc,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "test_macro_f1": float(f1.mean()),
        "per_class": [
            {"name": n, "precision": float(p), "recall": float(r), "f1": float(f)}
            for n, p, r, f in zip(CLASS_NAMES, precision, recall, f1)
        ],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_history(history, out_dir / "curves.png")
    plot_confusion(matrix, CLASS_NAMES, out_dir / "confusion_matrix.png")
    update_readme(ROOT / "README.md", ROOT / "results")
    print(f"Test accuracy: {test_acc:.2%} | macro F1: {metrics['test_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
