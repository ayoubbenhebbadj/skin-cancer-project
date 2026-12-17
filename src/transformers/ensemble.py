"""ConvNeXt + Swin probability blending and class-multiplier optimization (cells 83, 117–120)."""

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def blend_probabilities(
    conv_probs: np.ndarray,
    swin_probs: np.ndarray,
    conv_weight: float = 0.5,
) -> np.ndarray:
    """Compute convex linear blend of ConvNeXt and Swin predicted class probabilities."""
    swin_weight = 1.0 - conv_weight
    return conv_weight * conv_probs + swin_weight * swin_probs


def evaluate_probabilities(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Compute accuracy, balanced accuracy, macro F1, and weighted F1 from class scores."""
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predictions, average="weighted", zero_division=0)),
    }


def grid_search_ensemble_weights(
    y_true: np.ndarray,
    conv_probs: np.ndarray,
    swin_probs: np.ndarray,
    step: float = 0.02,
) -> pd.DataFrame:
    """Search ensemble blending weights on validation probabilities (cells 83 & 118)."""
    rows = []
    for conv_weight in np.arange(0.0, 1.0 + step / 2.0, step):
        conv_w = float(round(conv_weight, 6))
        swin_w = float(round(1.0 - conv_w, 6))
        combined = blend_probabilities(conv_probs, swin_probs, conv_weight=conv_w)
        metrics = evaluate_probabilities(y_true, combined)
        rows.append(
            {
                "convnext_weight": conv_w,
                "swin_weight": swin_w,
                **metrics,
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values(
        ["macro_f1", "balanced_accuracy", "accuracy"],
        ascending=False,
    ).reset_index(drop=True)


def optimize_class_multipliers(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    seed: int = 42,
    bounds: tuple[float, float] = (0.75, 1.50),
    maxiter: int = 35,
    popsize: int = 10,
) -> np.ndarray:
    """Optimize per-class probability multipliers via differential evolution to maximize Macro-F1 (cells 119–120)."""
    num_classes = probabilities.shape[1]

    def objective(weights):
        w = np.asarray(weights)
        adjusted_scores = probabilities * w[np.newaxis, :]
        y_pred_adjusted = adjusted_scores.argmax(axis=1)
        return -f1_score(y_true, y_pred_adjusted, average="macro", zero_division=0)

    result = differential_evolution(
        objective,
        bounds=[bounds] * num_classes,
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        tol=0.005,
        polish=True,
        workers=1,
    )
    return result.x
