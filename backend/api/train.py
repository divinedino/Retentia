"""
api/train.py
Model training endpoint.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
from fastapi import APIRouter, HTTPException

from preprocessor import prepare_data
from trainer import train_model, cross_validate_model
from predictor import compute_shap_values
import state
from persistence import save_model_artefacts, load_meta, save_meta

router = APIRouter()


@router.post("/")
def train(run_cv: bool = False, use_smote: bool = True):
    """Train the XGBoost model on the prepared dataset."""
    if state.prepared_data is None or "X_train" not in state.prepared_data:
        raise HTTPException(
            status_code=400,
            detail="Data not prepared. Call /api/data/prepare first.",
        )

    meta = load_meta()
    prepared = state.prepared_data

    # Re-prepare training split if user toggled SMOTE on/off on the Train page
    current_smote = prepared.get("use_smote", meta.get("use_smote", True))
    if bool(current_smote) != bool(use_smote) and "df_raw" in prepared:
        target_col = meta.get("target_col") or prepared.get("target_col")
        if target_col:
            df_raw = prepared["df_raw"]
            prepared = prepare_data(df_raw, target_col=target_col, use_smote=use_smote)
            prepared["use_smote"] = use_smote
            prepared["df_raw"] = df_raw
            state.prepared_data = prepared

    meta["use_smote"]     = use_smote
    meta["train_samples"] = int(prepared["X_train"].shape[0])
    save_meta(meta)

    active_threshold = float(meta.get("threshold", 0.5) or 0.5)

    model, metrics = train_model(
        prepared["X_train"],
        prepared["y_train"],
        prepared["X_test"],
        prepared["y_test"],
        threshold=active_threshold,
    )

    state.model   = model
    state.metrics = metrics

    # SHAP values
    shap_vals, explainer = compute_shap_values(
        model, prepared["X_test"], prepared["feature_names"]
    )
    state.shap_values   = shap_vals
    state.shap_explainer = explainer

    # Persist everything to disk
    save_model_artefacts(
        model=model,
        preprocessor=prepared["preprocessor"],
        shap_values=shap_vals,
        metrics=metrics,
    )

    cv_results = None
    if run_cv:
        X_all = np.vstack([prepared["X_train"], prepared["X_test"]])
        y_all = np.hstack([prepared["y_train"], prepared["y_test"]])
        cv_results = cross_validate_model(X_all, y_all)

    return {
        "message": "Model trained and saved to disk.",
        "metrics": {
            "accuracy":  metrics["accuracy"],
            "roc_auc":   metrics["roc_auc"],
            "precision": metrics["precision"],
            "recall":    metrics["recall"],
            "f1":        metrics["f1"],
        },
        "cv_results": cv_results,
    }
