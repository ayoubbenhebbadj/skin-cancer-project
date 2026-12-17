"""Evaluation metrics, confusion matrices, error analysis, and lesion-level aggregation."""

from src.evaluation.error_analysis import (
    analyze_prediction_confidence,
    build_error_analysis_df,
    extract_melanoma_false_negatives,
    group_error_analysis,
)
from src.evaluation.lesion_level import (
    aggregate_lesion_predictions,
    compute_lesion_level_metrics,
)
from src.evaluation.metrics import (
    build_classification_report_df,
    compute_classification_metrics,
    extract_confusion_pairs,
)
from src.evaluation.plots import plot_confusion_matrix

__all__ = [
    "compute_classification_metrics",
    "build_classification_report_df",
    "extract_confusion_pairs",
    "plot_confusion_matrix",
    "analyze_prediction_confidence",
    "group_error_analysis",
    "build_error_analysis_df",
    "extract_melanoma_false_negatives",
    "aggregate_lesion_predictions",
    "compute_lesion_level_metrics",
]
