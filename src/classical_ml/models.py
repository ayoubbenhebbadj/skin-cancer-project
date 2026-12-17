"""Classical ML classifier builders matching master notebook experiments."""

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.common.constants import CLASS_NAMES, DEFAULT_SEED


def build_svm_pipeline() -> Pipeline:
    """StandardScaler + RBF SVC with balanced class weights (cell 27)."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
        ]
    )


def build_random_forest(oob_score: bool = False, seed: int = DEFAULT_SEED) -> RandomForestClassifier:
    """RandomForestClassifier matching cells 33 and 139."""
    return RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        bootstrap=True,
        oob_score=oob_score,
        random_state=seed,
        n_jobs=-1,
    )


def build_xgboost(seed: int = DEFAULT_SEED, num_classes: int = 7):
    """XGBClassifier matching cell 40 (train with compute_sample_weight('balanced', y_train))."""
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )


def build_adaboost(
    n_estimators: int = 100,
    learning_rate: float = 0.5,
    max_depth: int = 2,
    seed: int = DEFAULT_SEED,
    weak_class_weight: str | None = None,
) -> AdaBoostClassifier:
    """AdaBoostClassifier matching corrected cell 140 (or cell 139 when weak_class_weight='balanced')."""
    weak_learner = DecisionTreeClassifier(
        max_depth=max_depth,
        class_weight=weak_class_weight,
        random_state=seed,
    )
    ada_params = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "random_state": seed,
    }
    if "estimator" in inspect.signature(AdaBoostClassifier).parameters:
        ada_params["estimator"] = weak_learner
    else:
        ada_params["base_estimator"] = weak_learner
    return AdaBoostClassifier(**ada_params)


def build_stacking_classifier(seed: int = DEFAULT_SEED, variant: str = "final") -> StackingClassifier:
    """StackingClassifier matching cell 141 ('final') or cell 139 ('initial')."""
    if variant == "final":
        estimators = [
            (
                "random_forest",
                RandomForestClassifier(
                    n_estimators=150,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
            (
                "extra_trees",
                ExtraTreesClassifier(
                    n_estimators=150,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
            (
                "logistic_regression",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "classifier",
                            LogisticRegression(
                                max_iter=1500,
                                class_weight="balanced",
                                random_state=seed,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    elif variant == "initial":
        estimators = [
            (
                "random_forest",
                RandomForestClassifier(
                    n_estimators=300,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
            (
                "extra_trees",
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
            (
                "linear_svm",
                make_pipeline(
                    StandardScaler(),
                    SVC(
                        kernel="linear",
                        probability=True,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ),
        ]
    else:
        raise ValueError(f"Unknown stacking variant: {variant}")

    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        ),
        cv=5,
        stack_method="predict_proba",
        n_jobs=-1,
        passthrough=False,
    )


def evaluate_and_save_classical(
    name: str,
    model,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    output_dir: str | Path,
    classes: list[str] = CLASS_NAMES,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int | str]:
    """Evaluate a fitted probabilistic classical model and export reports/predictions (cell 139)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    probabilities = model.predict_proba(X_valid)
    predictions = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_valid, predictions)
    balanced = balanced_accuracy_score(y_valid, predictions)
    macro_f1 = f1_score(y_valid, predictions, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_valid, predictions, average="weighted", zero_division=0)

    report = classification_report(
        y_valid,
        predictions,
        labels=np.arange(len(classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(out_dir / f"{name}_classification_report.csv")
    pd.DataFrame({"y_true": y_valid, "y_pred": predictions}).to_csv(
        out_dir / f"{name}_validation_predictions.csv", index=False
    )
    np.savez_compressed(
        out_dir / f"{name}_validation_predictions.npz",
        y_true=y_valid,
        y_pred=predictions,
        probabilities=probabilities,
    )
    pd.DataFrame(
        confusion_matrix(y_valid, predictions, labels=np.arange(len(classes))),
        index=classes,
        columns=classes,
    ).to_csv(out_dir / f"{name}_confusion_matrix.csv")

    return {
        "experiment": name,
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "seed": seed,
    }
