import numpy as np
import pytest

from src.metrics import accuracy, confusion_matrix, per_class_report
from src.report import END, START, plot_confusion, plot_history, update_readme


def test_confusion_matrix_and_accuracy():
    matrix = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 2], 3)
    assert matrix.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert accuracy(matrix) == 0.75


def test_per_class_report():
    precision, recall, f1 = per_class_report(np.array([[1, 1], [0, 2]]))
    assert precision.tolist() == pytest.approx([1.0, 2 / 3])
    assert recall.tolist() == pytest.approx([0.5, 1.0])
    assert f1.tolist() == pytest.approx([2 / 3, 0.8])


def test_missing_class_scores_zero():
    for scores in per_class_report(np.array([[2, 0], [0, 0]])):
        assert scores[1] == 0.0


def test_plots_are_saved(tmp_path):
    history = {k: [0.5, 0.4] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    plot_history(history, tmp_path / "c.png")
    plot_confusion(np.eye(2, dtype=int), ["a", "b"], tmp_path / "m.png")
    assert (tmp_path / "c.png").stat().st_size > 0
    assert (tmp_path / "m.png").stat().st_size > 0


def test_readme_update_is_repeatable(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"top\n{START}\nold\n{END}\nbottom\n")
    update_readme(readme, tmp_path)
    first = readme.read_text()
    update_readme(readme, tmp_path)
    assert readme.read_text() == first
    assert "old" not in first and first.startswith("top") and first.endswith("bottom\n")
