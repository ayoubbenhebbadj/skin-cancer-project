"""Lesion-level mean probability aggregation and metric computation (cells 114 & 168)."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.common.constants import CLASS_NAMES


def aggregate_lesion_predictions(
    metadata_df: pd.DataFrame,
    probabilities: np.ndarray,
    classes: list[str] = CLASS_NAMES,
) -> pd.DataFrame:
    """Aggregate image-level class probabilities per lesion_id via unweighted mean."""
    lesion_label_counts = metadata_df.groupby("lesion_id")["dx"].nunique()
    if int((lesion_label_counts > 1).sum()) > 0:
        raise ValueError("Some lesions have inconsistent ground-truth diagnoses.")

    prob_cols = [f"prob_{c}" for c in classes]
    df = metadata_df[["image_id", "lesion_id", "dx"]].copy()
    for i, class_name in enumerate(classes):
        df[f"prob_{class_name}"] = probabilities[:, i]

    lesion_results = (
        df.groupby("lesion_id")
        .agg(
            true_label=("dx", "first"),
            n_images=("image_id", "count"),
            **{col: (col, "mean") for col in prob_cols},
        )
        .reset_index()
    )
    pred_indices = lesion_results[prob_cols].to_numpy().argmax(axis=1)
    lesion_results["predicted_label"] = [classes[i] for i in pred_indices]
    lesion_results["correct"] = lesion_results["true_label"] == lesion_results["predicted_label"]
    ordered_cols = ["lesion_id"] + prob_cols + ["true_label", "predicted_label", "correct", "n_images"]
    return lesion_results[ordered_cols]


def compute_lesion_level_metrics(lesion_results: pd.DataFrame) -> dict[str, float | int]:
    """Compute lesion-level accuracy, balanced accuracy, macro F1, and weighted F1."""
    y_true = lesion_results["true_label"]
    y_pred = lesion_results["predicted_label"]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "number_of_lesions": int(len(lesion_results)),
    }
