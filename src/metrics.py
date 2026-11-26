"""Evaluation metrics (NumPy only, so they are easy to test)."""
import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    """Rows are true classes, columns are predicted classes."""
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return matrix


def accuracy(matrix: np.ndarray) -> float:
    total = matrix.sum()
    return float(np.trace(matrix) / total) if total else 0.0


def per_class_report(matrix: np.ndarray):
    """Return (precision, recall, f1) arrays, using 0 where undefined."""
    correct = np.diag(matrix).astype(float)

    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b != 0)

    precision = divide(correct, matrix.sum(axis=0).astype(float))
    recall = divide(correct, matrix.sum(axis=1).astype(float))
    f1 = divide(2 * precision * recall, precision + recall)
    return precision, recall, f1
