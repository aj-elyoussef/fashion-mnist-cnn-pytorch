"""Save plots and write measured results into the README."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
LABELS = {"mlp": "MLP baseline", "cnn": "CNN"}


def plot_history(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        # Training values are measured on augmented images with dropout active.
        ax.plot(epochs, history[f"train_{key}"], label="train")
        ax.plot(epochs, history[f"val_{key}"], label="validation")
        ax.set(title=title, xlabel="Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(matrix, class_names, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(matrix, cmap="Blues")
    ticks = range(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=45, ha="right")
    ax.set_yticks(ticks, class_names)
    ax.set(xlabel="Predicted", ylabel="True", title="Test confusion matrix")
    threshold = matrix.max() / 2
    for i in ticks:
        for j in ticks:
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_results_markdown(results_dir) -> str:
    """Build the results section from whichever metric files exist."""
    results_dir = Path(results_dir)
    runs = {}
    for name in LABELS:
        path = results_dir / name / "metrics.json"
        if path.exists():
            runs[name] = json.loads(path.read_text())
    if not runs:
        return "_No results yet. Run the training script to fill in this section._"

    lines = [
        "| Model | Parameters | Epochs | Best val. accuracy | Test accuracy | Test macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in runs.items():
        lines.append(
            f"| {LABELS[name]} | {r['parameters']:,} | {r['epochs']} | "
            f"{r['best_val_accuracy']:.2%} | {r['test_accuracy']:.2%} | "
            f"{r['test_macro_f1']:.4f} |"
        )
    for name, r in runs.items():
        lines += [
            "", f"### {LABELS[name]} per-class results", "",
            "| Class | Precision | Recall | F1 |", "|---|---:|---:|---:|",
        ]
        lines += [
            f"| {c['name']} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} |"
            for c in r["per_class"]
        ]
        lines += [
            "", f"![{LABELS[name]} training curves](results/{name}/curves.png)",
            "", f"![{LABELS[name]} confusion matrix](results/{name}/confusion_matrix.png)",
        ]
    return "\n".join(lines)


def update_readme(readme_path, results_dir):
    readme_path = Path(readme_path)
    text = readme_path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError("README is missing the results markers")
    before = text.split(START)[0]
    after = text.split(END, 1)[1]
    block = build_results_markdown(results_dir)
    readme_path.write_text(f"{before}{START}\n{block}\n{END}{after}", encoding="utf-8")
