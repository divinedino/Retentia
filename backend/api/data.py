"""
api/data.py
Endpoints for loading, validating, and preparing data.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import io
import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException

from data_loader import load_demo_data, validate_dataframe, detect_target_column, profile_dataframe
from preprocessor import prepare_data, encode_target, coerce_numeric_columns
import state
from persistence import (
    save_training_csv, list_saved_csvs, load_training_csv,
    load_meta, save_meta, _default_meta, clear_model_state,
)

router = APIRouter()


@router.post("/load-demo")
def load_demo():
    """Load the Telco demo dataset."""
    df = load_demo_data()
    return _process_df(df, original_name="telco_demo.csv")


@router.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    """Accept a CSV upload."""
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")
    return _process_df(df, original_name=file.filename)


@router.get("/saved")
def get_saved_files():
    """List all previously uploaded CSVs."""
    return list_saved_csvs()


@router.get("/inspect-current")
def inspect_current_dataset():
    """Build an EDA preview for the active saved dataset without changing session state."""
    df = load_training_csv()
    if df is None:
        raise HTTPException(status_code=404, detail="No saved dataset is available to inspect.")
    original_name = load_meta().get("original_filename")
    return _build_dataset_preview(df, original_name)


@router.post("/load-saved")
def load_saved(filename: str):
    """Re-load a previously saved CSV by filename."""
    from persistence import UPLOADS_DIR, _safe_name
    path = os.path.join(UPLOADS_DIR, _safe_name(filename))
    if not os.path.exists(path):
        # Try the canonical training dataset
        path = os.path.join(UPLOADS_DIR, "training_dataset.csv")
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="File not found.")
    df = pd.read_csv(path)
    return _process_df(df, original_name=filename)


def _process_df(df: pd.DataFrame, original_name: str = None) -> dict:
    preview = _build_dataset_preview(df, original_name)
    target_col = preview["target_col"]

    # Persist to disk immediately
    save_training_csv(df, original_name)

    # Clear stale model + preparation metadata from any previous dataset
    clear_model_state(state)
    meta = _default_meta()
    meta["has_data"]          = True
    meta["original_filename"] = original_name
    meta["target_col"]        = target_col
    save_meta(meta)

    # Keep in memory
    state.prepared_data = {"df_raw": df, "target_col": target_col}
    return preview


def _build_dataset_preview(df: pd.DataFrame, original_name: str = None) -> dict:
    """Create validation, profile, and chart data without mutating app state."""
    is_valid, msg = validate_dataframe(df)
    if not is_valid:
        raise HTTPException(status_code=422, detail=msg)

    target_col = detect_target_column(df)
    df_profiled, coerced_cols = coerce_numeric_columns(df, target_col=target_col)
    profile    = profile_dataframe(df_profiled)
    warnings   = [
        f"Column '{item['column']}': {item['count']} non-numeric value(s) "
        f"({', '.join(repr(e) for e in item['examples'])}) will be treated as missing and median-imputed."
        for item in coerced_cols
    ]

    # Churn distribution
    churn_dist = None
    if target_col:
        y_enc, label_map = encode_target(df[target_col])
        inv = {v: k for k, v in label_map.items()}
        churn_dist = {
            "labels": [inv.get(0, "No Churn"), inv.get(1, "Churn")],
            "values": [int((y_enc == 0).sum()), int((y_enc == 1).sum())],
        }

    # Feature samples for EDA charts (use coerced df so dirty numeric columns plot cleanly)
    numeric_sample = profile["numeric_cols"][:3]
    cat_sample     = profile["categorical_cols"][:3]
    feature_samples = {}
    if target_col:
        for col in numeric_sample + cat_sample:
            if pd.api.types.is_numeric_dtype(df_profiled[col]):
                feature_samples[col] = {
                    "type": "numeric",
                    "data": [
                        {"value": float(v), "churn": str(c)}
                        for v, c in zip(df_profiled[col], df_profiled[target_col])
                        if pd.notna(v)
                    ],
                }
            else:
                feature_samples[col] = {
                    "type": "categorical",
                    "data": [
                        {"value": str(v), "churn": str(c)}
                        for v, c in zip(df_profiled[col], df_profiled[target_col])
                        if pd.notna(v)
                    ],
                }

    return {
        "valid":            True,
        "message":          msg,
        "target_col":       target_col,
        "profile":          profile,
        "warnings":         warnings,
        "preview":          df.head(50).fillna("").to_dict(orient="records"),
        "columns":          df.columns.tolist(),
        "churn_distribution": churn_dist,
        "feature_samples":  feature_samples,
        "original_filename": original_name,
    }


@router.post("/prepare")
def prepare(target_col: str = None):
    """Preprocess the loaded dataset and make it ready for training."""
    if state.prepared_data is None or "df_raw" not in state.prepared_data:
        raise HTTPException(
            status_code=400,
            detail="No dataset loaded. Call /load-demo or /upload first.",
        )

    df  = state.prepared_data["df_raw"]
    col = target_col or state.prepared_data.get("target_col")
    if not col:
        raise HTTPException(
            status_code=400,
            detail="Could not detect target column. Provide target_col.",
        )

    prepared = prepare_data(df, target_col=col, use_smote=True)
    prepared["use_smote"] = True

    state.prepared_data           = prepared
    state.prepared_data["df_raw"] = df

    # Persist column metadata
    meta = load_meta()
    meta["target_col"]          = col
    meta["use_smote"]           = True
    meta["feature_names"]       = prepared["feature_names"]
    meta["numeric_cols"]        = prepared["numeric_cols"]
    meta["categorical_cols"]    = prepared["categorical_cols"]
    meta["label_map"]           = {str(k): int(v) for k, v in prepared["label_map"].items()}
    meta["train_samples"]       = int(prepared["X_train"].shape[0])
    meta["test_samples"]        = int(prepared["X_test"].shape[0])
    meta["categorical_options"] = {
        c: sorted(str(v) for v in prepared["X_raw"][c].dropna().unique().tolist())
        for c in prepared["categorical_cols"]
    }
    save_meta(meta)

    return {
        "message":             "Data prepared successfully.",
        "train_samples":       int(prepared["X_train"].shape[0]),
        "test_samples":        int(prepared["X_test"].shape[0]),
        "feature_count":       len(prepared["feature_names"]),
        "numeric_cols":        prepared["numeric_cols"],
        "categorical_cols":    prepared["categorical_cols"],
        "feature_names":       prepared["feature_names"],
        "label_map":           prepared["label_map"],
        "categorical_options": meta["categorical_options"],
    }
