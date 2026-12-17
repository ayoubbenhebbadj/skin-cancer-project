"""Confidence, clinical/quality subgroup error analysis, and melanoma false negatives (cells 109–113, 166)."""

import numpy as np
import pandas as pd

from src.common.constants import CLASS_NAMES


def analyze_prediction_confidence(
    test_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    classes: list[str] = CLASS_NAMES,
) -> pd.DataFrame:
    """Attach predicted labels, confidence scores, and correctness flags to test metadata."""
    analysis_df = test_meta.copy()
    analysis_df["true_label"] = [classes[i] for i in y_true]
    analysis_df["predicted_label"] = [classes[i] for i in y_pred]
    analysis_df["confidence"] = probabilities.max(axis=1)
    analysis_df["correct"] = y_true == y_pred
    analysis_df["prediction_type"] = np.where(analysis_df["correct"], "Correct", "Incorrect")
    return analysis_df


def group_error_analysis(
    data: pd.DataFrame,
    column: str,
    min_samples: int = 10,
) -> pd.DataFrame:
    """Summarize sample count, accuracy, confidence, and error rate per subgroup (cell 110)."""
    result = (
        data.groupby(column, observed=True)
        .agg(
            samples=("correct", "size"),
            accuracy=("correct", "mean"),
            mean_confidence=("confidence", "mean"),
        )
        .reset_index()
    )
    result = result[result["samples"] >= min_samples].copy()
    result["error_rate"] = 1.0 - result["accuracy"]
    return result.sort_values("accuracy").reset_index(drop=True)


def build_error_analysis_df(
    analysis_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """Extract misclassified records with true/predicted class probabilities (cell 113)."""
    correct = y_true == y_pred
    errors_df = analysis_df.loc[~analysis_df["correct"]].copy()
    errors_df["true_probability"] = probabilities[np.where(~correct)[0], y_true[~correct]]
    errors_df["predicted_probability"] = probabilities[np.where(~correct)[0], y_pred[~correct]]
    error_columns = [
        "image_id",
        "lesion_id",
        "true_label",
        "predicted_label",
        "confidence",
        "true_probability",
        "predicted_probability",
        "age",
        "sex",
        "localization",
        "hair_frac",
        "dark_frac",
        "has_vignette",
    ]
    available_cols = [c for c in error_columns if c in errors_df.columns]
    return errors_df.sort_values("confidence", ascending=False)[available_cols].reset_index(drop=True)


def extract_melanoma_false_negatives(
    test_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    classes: list[str] = CLASS_NAMES,
) -> pd.DataFrame:
    """Extract test melanoma cases predicted as another class (cell 166)."""
    mel_idx = classes.index("mel")
    mel_fn_mask = (y_true == mel_idx) & (y_pred != mel_idx)
    mel_fn = test_meta.loc[mel_fn_mask].copy()
    mel_fn["predicted_class"] = [classes[i] for i in y_pred[mel_fn_mask]]
    mel_fn["predicted_confidence"] = probabilities[mel_fn_mask].max(axis=1)
    mel_fn["mel_probability"] = probabilities[mel_fn_mask, mel_idx]
    mel_fn["predicted_probability"] = probabilities[mel_fn_mask, y_pred[mel_fn_mask]]
    return mel_fn
