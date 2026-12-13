"""
predictor.py
Prediction helpers for single-customer and batch inference,
plus SHAP-based explainability.
"""

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from typing import List, Tuple, Optional


# ---------------------------------------------------------------------------
# Single prediction
# ---------------------------------------------------------------------------

def predict_single(
    model: XGBClassifier,
    X_preprocessed: np.ndarray,
) -> Tuple[int, float]:
    """
    Predict churn for one preprocessed customer row.
    Returns (predicted_class, churn_probability).
    """
    prob = model.predict_proba(X_preprocessed)[0, 1]
    cls = int(prob >= 0.5)
    return cls, round(float(prob), 4)


def predict_batch(
    model: XGBClassifier,
    X_preprocessed: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict churn for a batch.
    Returns (class_array, probability_array).
    """
    probs = model.predict_proba(X_preprocessed)[:, 1]
    classes = (probs >= 0.5).astype(int)
    return classes, probs


def risk_label(prob: float) -> str:
    """Classify churn probability into a human-readable risk tier."""
    if prob >= 0.75:
        return "🔴 High Risk"
    elif prob >= 0.45:
        return "🟡 Medium Risk"
    else:
        return "🟢 Low Risk"


# ---------------------------------------------------------------------------
# SHAP explainability
# ---------------------------------------------------------------------------

def compute_shap_values(
    model: XGBClassifier,
    X: np.ndarray,
    feature_names: List[str],
    max_rows: int = 200,
) -> Tuple[np.ndarray, shap.Explainer]:
    """
    Compute SHAP values for a dataset (capped at max_rows for speed).
    Returns (shap_values_array, explainer).
    """
    X_sample = X[:max_rows]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    return shap_values, explainer


def top_shap_features(
    shap_values: np.ndarray,
    feature_names: List[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Return a DataFrame of top N features ranked by mean absolute SHAP value."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({
        "feature": feature_names,
        "importance": mean_abs,
    }).sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    return df


def explain_single_prediction(
    explainer: shap.Explainer,
    X_row: np.ndarray,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    SHAP explanation for a single prediction.
    Returns a DataFrame with feature name, value, and SHAP contribution.
    """
    sv = explainer.shap_values(X_row)[0]
    df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": sv,
    }).sort_values("shap_value", key=abs, ascending=False).reset_index(drop=True)
    df["direction"] = df["shap_value"].apply(lambda x: "↑ Increases risk" if x > 0 else "↓ Decreases risk")
    return df
