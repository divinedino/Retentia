"""
trainer.py
Model training, hyperparameter tuning, evaluation, and persistence.
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
import joblib
import os
import json
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# Default XGBoost hyperparameters (tuned for typical churn datasets)
# ---------------------------------------------------------------------------

DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "scale_pos_weight": 1,
    "use_label_encoder": False,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: Optional[dict] = None,
    threshold: float = 0.5,
) -> Tuple[XGBClassifier, dict]:
    """
    Train an XGBoost classifier and return (model, metrics_dict).
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    # Remove deprecated param if present
    p.pop("use_label_encoder", None)

    model = XGBClassifier(**p)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    metrics = evaluate_model(model, X_test, y_test, threshold=threshold)
    return model, metrics


def evaluate_model(
    model: XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute a full suite of classification metrics at the given probability threshold."""
    y_prob = model.predict_proba(X_test)[:, 1]
    return compute_threshold_metrics(y_test, y_prob, threshold=threshold)


def compute_threshold_metrics(
    y_test,
    y_prob,
    threshold: float = 0.5,
) -> dict:
    """Compute classification metrics, curves, and score distribution for a threshold."""
    y_true_arr = np.asarray(y_test)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    fpr, tpr, roc_thresholds = roc_curve(y_true_arr, y_prob_arr)
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_true_arr, y_prob_arr)

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy_score(y_true_arr, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true_arr, y_prob_arr), 4),
        "precision": round(precision_score(y_true_arr, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true_arr, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true_arr, y_pred, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred).tolist(),
        "classification_report": classification_report(y_true_arr, y_pred, output_dict=True, zero_division=0),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {
            "precision": precision_curve.tolist(),
            "recall": recall_curve.tolist(),
        },
        "y_prob": y_prob_arr.tolist(),
        "y_test": y_true_arr.tolist(),
    }


def cross_validate_model(
    X: np.ndarray,
    y: np.ndarray,
    params: Optional[dict] = None,
    cv: int = 5,
) -> dict:
    """Run stratified k-fold cross-validation and return mean ± std for key metrics."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    p.pop("use_label_encoder", None)
    model = XGBClassifier(**p)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    auc_scores = cross_val_score(model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    acc_scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy", n_jobs=-1)
    f1_scores = cross_val_score(model, X, y, cv=skf, scoring="f1", n_jobs=-1)

    return {
        "cv_roc_auc": f"{auc_scores.mean():.4f} ± {auc_scores.std():.4f}",
        "cv_accuracy": f"{acc_scores.mean():.4f} ± {acc_scores.std():.4f}",
        "cv_f1": f"{f1_scores.mean():.4f} ± {f1_scores.std():.4f}",
        "auc_scores": auc_scores.tolist(),
    }


def save_model(model: XGBClassifier, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str) -> XGBClassifier:
    return joblib.load(path)


def save_metrics(metrics: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Strip arrays before saving to JSON (keep scalars only)
    slim = {k: v for k, v in metrics.items()
            if not isinstance(v, (list, dict))}
    with open(path, "w") as f:
        json.dump(slim, f, indent=2)
