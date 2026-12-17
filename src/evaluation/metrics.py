"""Classification metrics, per-class report tables, and confusion pair extraction."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.common.constants import CLASS_NAMES


def compute_classification_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute image-level classification metrics matching cells 81, 84, 107, and 165."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def build_classification_report_df(
    y_true,
    y_pred,
    classes: list[str] = CLASS_NAMES,
) -> pd.DataFrame:
    """Return transposed per-class classification report DataFrame."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(report).transpose()


def extract_confusion_pairs(
    y_true,
    y_pred,
    classes: list[str] = CLASS_NAMES,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute confusion matrix and sorted off-diagonal error pairs (cells 108 & 166)."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    pairs = []
    for true_idx in range(len(classes)):
        for pred_idx in range(len(classes)):
            if true_idx != pred_idx and cm[true_idx, pred_idx] > 0:
                pairs.append(
                    {
                        "true_class": classes[true_idx],
                        "predicted_class": classes[pred_idx],
                        "count": int(cm[true_idx, pred_idx]),
                    }
                )
    pairs_df = (
        pd.DataFrame(pairs).sort_values("count", ascending=False).reset_index(drop=True)
        if pairs
        else pd.DataFrame(columns=["true_class", "predicted_class", "count"])
    )
    return cm, pairs_df
