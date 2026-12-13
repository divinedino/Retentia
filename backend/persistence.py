"""
persistence.py
Handles saving and restoring all application state across server restarts.

Layout on disk:
  backend/
    uploads/
      training_dataset.csv      ← last dataset loaded (demo or uploaded)
      <original_filename>.csv   ← copy of the user's upload kept by name
    models/
      xgb_churn_model.pkl       ← trained XGBoost model
      preprocessor.pkl          ← fitted sklearn ColumnTransformer
      shap_values.pkl           ← SHAP value matrix for the test set
    state.json                  ← lightweight metadata (paths, metrics, col names…)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR     = os.path.dirname(__file__)
UPLOADS_DIR  = os.path.join(BASE_DIR, "uploads")
MODELS_DIR   = os.path.join(BASE_DIR, "models")
STATE_FILE   = os.path.join(BASE_DIR, "state.json")

MODEL_PATH       = os.path.join(MODELS_DIR, "xgb_churn_model.pkl")
PREPROCESSOR_PATH= os.path.join(MODELS_DIR, "preprocessor.pkl")
SHAP_PATH        = os.path.join(MODELS_DIR, "shap_values.pkl")
TRAINING_CSV     = os.path.join(UPLOADS_DIR, "training_dataset.csv")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR,  exist_ok=True)


# ---------------------------------------------------------------------------
# Metadata (state.json) — only JSON-serialisable scalars/lists
# ---------------------------------------------------------------------------

def _default_meta() -> dict:
    return {
        "has_data":          False,
        "has_model":         False,
        "original_filename": None,
        "target_col":        None,
        "feature_names":     [],
        "numeric_cols":      [],
        "categorical_cols":  [],
        "label_map":         {},
        "categorical_options": {},
        "train_samples":     0,
        "test_samples":      0,
        "threshold":         0.5,
        "use_smote":         True,
        "metrics": {
            "accuracy":  None,
            "roc_auc":   None,
            "precision": None,
            "recall":    None,
            "f1":        None,
        },
        "trained_at": None,
    }


def load_meta() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                data = json.load(f)
            # Merge with defaults so new keys added in future versions are present
            merged = _default_meta()
            merged.update(data)
            return merged
        except Exception:
            pass
    return _default_meta()


def save_meta(meta: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(meta, f, indent=2)


def clear_model_state(app_state) -> None:
    """Clear any in-memory model/evaluation state from a previous dataset."""
    app_state.model          = None
    app_state.metrics        = None
    app_state.shap_values    = None
    app_state.shap_explainer = None


# ---------------------------------------------------------------------------
# CSV persistence
# ---------------------------------------------------------------------------

def save_training_csv(df: pd.DataFrame, original_name: Optional[str] = None) -> None:
    """Save the training dataframe to disk."""
    df.to_csv(TRAINING_CSV, index=False)
    if original_name:
        # Also save a named copy so the user can identify it
        named_path = os.path.join(UPLOADS_DIR, _safe_name(original_name))
        df.to_csv(named_path, index=False)


def load_training_csv() -> Optional[pd.DataFrame]:
    if os.path.exists(TRAINING_CSV):
        try:
            return pd.read_csv(TRAINING_CSV)
        except Exception:
            pass
    return None


def list_saved_csvs() -> list:
    """Return all CSVs in uploads/, excluding the canonical training_dataset.csv."""
    files = []
    for name in os.listdir(UPLOADS_DIR):
        if name.endswith(".csv") and name != "training_dataset.csv":
            path = os.path.join(UPLOADS_DIR, name)
            files.append({
                "name": name,
                "size_kb": round(os.path.getsize(path) / 1024, 1),
                "modified": os.path.getmtime(path),
            })
    return sorted(files, key=lambda f: f["modified"], reverse=True)


def _safe_name(filename: str) -> str:
    """Sanitise a filename so it's safe to store on disk."""
    base = os.path.basename(filename)
    safe = "".join(c if c.isalnum() or c in "._- " else "_" for c in base)
    return safe or "upload.csv"


# ---------------------------------------------------------------------------
# Model + artefact persistence
# ---------------------------------------------------------------------------

def save_model_artefacts(model, preprocessor, shap_values, metrics: dict) -> None:
    joblib.dump(model,        MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(shap_values,  SHAP_PATH)

    meta = load_meta()
    meta["has_model"]  = True
    meta["trained_at"] = _now()
    meta["metrics"]    = {
        "accuracy":  metrics.get("accuracy"),
        "roc_auc":   metrics.get("roc_auc"),
        "precision": metrics.get("precision"),
        "recall":    metrics.get("recall"),
        "f1":        metrics.get("f1"),
    }
    save_meta(meta)


def load_model_artefacts() -> tuple:
    """Return (model, preprocessor, shap_values) or (None, None, None)."""
    try:
        model        = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        shap_values  = joblib.load(SHAP_PATH)
        return model, preprocessor, shap_values
    except Exception:
        return None, None, None


# ---------------------------------------------------------------------------
# Startup restore
# ---------------------------------------------------------------------------

def restore_on_startup(app_state) -> bool:
    """
    Called once at server startup.
    Rehydrates app_state from disk if a previous session was saved.
    Returns True if a full restore (data + model) succeeded.
    """
    import sys
    sys.path.insert(0, os.path.join(BASE_DIR, "..", "src"))
    from preprocessor import prepare_data
    from predictor import compute_shap_values
    from trainer import evaluate_model

    meta = load_meta()

    # --- Restore dataset ---
    if not meta["has_data"]:
        return False

    df = load_training_csv()
    if df is None:
        return False

    target_col = meta.get("target_col")
    if not target_col:
        return False

    use_smote = bool(meta.get("use_smote", True))
    try:
        prepared = prepare_data(df, target_col=target_col, use_smote=use_smote)
    except Exception as e:
        print(f"[restore] prepare_data failed: {e}")
        return False

    prepared["use_smote"]            = use_smote
    app_state.prepared_data          = prepared
    app_state.prepared_data["df_raw"] = df
    print(f"[restore] Dataset restored — {prepared['X_train'].shape[0]} train rows")

    # --- Restore model ---
    if not meta["has_model"]:
        return True   # data restored, model not yet trained

    model, preprocessor, shap_values = load_model_artefacts()
    if model is None:
        return True

    # Re-attach the saved preprocessor (overrides the freshly fitted one so
    # it stays consistent with the saved model's feature space)
    app_state.prepared_data["preprocessor"] = preprocessor

    app_state.model       = model
    app_state.shap_values = shap_values

    # Re-derive full metrics from the test set
    try:
        threshold = float(meta.get("threshold", 0.5) or 0.5)
        app_state.metrics = evaluate_model(model, prepared["X_test"], prepared["y_test"], threshold=threshold)
    except Exception as e:
        print(f"[restore] evaluate_model failed: {e}")

    # Re-create SHAP explainer (lightweight — just wraps the model)
    try:
        import shap
        app_state.shap_explainer = shap.TreeExplainer(model)
    except Exception as e:
        print(f"[restore] shap explainer failed: {e}")

    print("[restore] Model and SHAP restored successfully")
    return True


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()
