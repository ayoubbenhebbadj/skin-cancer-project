"""Confusion matrix visualization utilities."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.common.constants import CLASS_NAMES


def plot_confusion_matrix(
    y_true,
    y_pred,
    classes: list[str] = CLASS_NAMES,
    title: str = "Confusion Matrix",
    normalize: bool = True,
    save_path: str | Path | None = None,
    dpi: int = 200,
) -> None:
    """Plot (and optionally save) a raw or row-normalized confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    if normalize:
        data = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
    else:
        data = cm
        fmt = "d"

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
    )
    plt.title(title)
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=dpi)
    plt.close()
