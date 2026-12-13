"""
api/predict.py
Single-customer and batch prediction endpoints.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import io
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Any

from preprocessor import preprocess_single_input
from predictor import predict_single, predict_batch, risk_label, explain_single_prediction
from persistence import load_meta
from api.evaluate import (
    ID_CANDIDATES,
    VALUE_CANDIDATES,
    PLAN_CANDIDATES,
    find_matching_col,
    format_plan_value,
    format_money_value,
    summarize_shap_row,
)
import state

router = APIRouter()

# Target column names to strip before inference
TARGET_CANDIDATES = {"churn", "churned", "target", "label"}


class SingleInput(BaseModel):
    features: dict[str, Any]


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

def _validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Validate and clean an incoming batch CSV against the trained model's
    expected feature columns. Returns (cleaned_df, info_dict).

    Rules applied in order:
    1. Drop target column if present (not an error)
    2. Drop rows that are completely empty
    3. Check column overlap — reject if < 50% of expected columns are present
    4. Missing columns → added as NaN (imputer fills them)
    5. Extra/unknown columns → dropped with a warning
    6. Report row-level nulls so the user knows imputation happened
    """
    prepared = state.prepared_data
    expected_numeric = set(prepared["numeric_cols"])
    expected_cat     = set(prepared["categorical_cols"])
    expected_all     = expected_numeric | expected_cat

    # Keep original index & ID column before dropping extra columns so warnings can name exact rows
    raw_df = df.copy()
    id_col = find_matching_col(raw_df, ID_CANDIDATES)

    # 1. Drop target column
    for col in list(df.columns):
        if col.lower() in TARGET_CANDIDATES:
            df = df.drop(columns=[col])

    # 2. Drop fully empty rows (treat whitespace-only strings as empty)
    df = df.replace(r"^\s*$", np.nan, regex=True)
    empty_mask = df.isnull().all(axis=1)
    empty_rows = [int(idx) + 1 for idx in df.index[empty_mask]]
    df = df.loc[~empty_mask]
    dropped_empty = len(empty_rows)

    if len(df) == 0:
        raise HTTPException(
            status_code=422,
            detail="The uploaded file contains no valid rows after removing empty rows.",
        )

    # 3. Column overlap check — catch completely wrong datasets early
    present       = set(df.columns)
    matched_cols  = expected_all & present
    overlap_pct   = len(matched_cols) / len(expected_all) if expected_all else 1.0

    if overlap_pct < 0.5:
        expected_sample = sorted(expected_all)[:8]
        present_sample  = sorted(present)[:8]
        raise HTTPException(
            status_code=422,
            detail=(
                f"This CSV does not match the trained model. "
                f"Only {len(matched_cols)} of {len(expected_all)} expected columns were found "
                f"({overlap_pct:.0%} overlap) — this looks like a different dataset.\n\n"
                f"Expected columns include: {', '.join(expected_sample)}{'…' if len(expected_all) > 8 else ''}.\n"
                f"Your file has: {', '.join(present_sample)}{'…' if len(present) > 8 else ''}."
            ),
        )

    # 4. Missing columns — add as NaN, the sklearn imputer will fill them
    missing_cols = expected_all - present
    for col in missing_cols:
        df[col] = np.nan

    # 5. Unknown columns — drop silently
    extra_cols = present - expected_all - TARGET_CANDIDATES
    if extra_cols:
        df = df.drop(columns=[c for c in extra_cols if c in df.columns])

    def _row_prefix(idx) -> tuple[str, str | None]:
        row_label = f"Row {int(idx) + 1}"
        raw_id = raw_df.at[idx, id_col] if id_col else None
        id_part = str(raw_id).strip() if raw_id is not None and not pd.isna(raw_id) and str(raw_id).strip() else None
        return row_label, id_part

    # 6. Identify rows with originally blank values in present expected columns
    present_expected = [c for c in raw_df.columns if c in expected_all]
    null_mask = df[present_expected].isnull().any(axis=1) if present_expected else pd.Series(False, index=df.index)
    rows_with_nulls = int(null_mask.sum())

    null_row_details = []
    for idx in df.index[null_mask]:
        missing_in_row = [c for c in present_expected if pd.isna(df.at[idx, c])]
        row_label, id_part = _row_prefix(idx)
        cols_part = ", ".join(missing_in_row)
        if id_part:
            null_row_details.append(f"{row_label} ({id_part}: {cols_part})")
        else:
            null_row_details.append(f"{row_label} ({cols_part})")

    # 7. Coerce non-numeric garbage in expected numeric columns to NaN so median imputer handles them
    invalid_numeric_details = []
    for col in sorted(expected_numeric & present):
        raw_series = df[col]
        coerced = pd.to_numeric(raw_series, errors="coerce")
        bad_mask = raw_series.notna() & coerced.isna()
        if bad_mask.any():
            for idx in df.index[bad_mask]:
                row_label, id_part = _row_prefix(idx)
                bad_val = str(raw_series.at[idx]).strip()
                if id_part:
                    invalid_numeric_details.append(f"{row_label} ({id_part}: {col}='{bad_val}')")
                else:
                    invalid_numeric_details.append(f"{row_label} ({col}='{bad_val}')")
            df[col] = coerced

    return df, {
        "total_rows":              len(df),
        "dropped_empty":           dropped_empty,
        "empty_rows":              empty_rows,
        "missing_cols":            sorted(missing_cols),
        "extra_cols":              sorted(extra_cols),
        "rows_with_nulls":         rows_with_nulls,
        "null_row_details":        null_row_details,
        "invalid_numeric_count":   len(invalid_numeric_details),
        "invalid_numeric_details": invalid_numeric_details,
        "imputation_note":         (
            f"{rows_with_nulls} row(s) had missing values and were imputed."
            if rows_with_nulls > 0 else None
        ),
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/single")
def predict_single_customer(body: SingleInput):
    """Predict churn for one customer."""
    _require_model()

    prepared = state.prepared_data
    X_input  = preprocess_single_input(
        body.features,
        prepared["preprocessor"],
        prepared["numeric_cols"],
        prepared["categorical_cols"],
    )

    active_threshold = float(load_meta().get("threshold", 0.5) or 0.5)
    _, prob = predict_single(state.model, X_input)
    cls = int(prob >= active_threshold)
    shap_df   = explain_single_prediction(
        state.shap_explainer, X_input, prepared["feature_names"],
    )

    return {
        "prediction":       int(cls),
        "probability":      prob,
        "threshold":        active_threshold,
        "risk_label":       _risk_tier(prob, active_threshold),
        "shap_contributions": shap_df.to_dict(orient="records"),
    }


@router.post("/batch")
async def predict_batch_customers(file: UploadFile = File(...)):
    """Predict churn for all rows in an uploaded CSV."""
    _require_model()

    content = await file.read()
    try:
        df_batch = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    if df_batch.empty:
        raise HTTPException(status_code=422, detail="The uploaded CSV is empty.")

    prepared = state.prepared_data

    # Validate and clean
    df_clean, info = _validate_and_clean(df_batch.copy())

    # Preprocess
    try:
        X_batch = prepared["preprocessor"].transform(df_clean)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Preprocessing failed: {e}")

    active_threshold = float(load_meta().get("threshold", 0.5) or 0.5)
    med_cutoff       = min(0.45, active_threshold)
    _, probs = predict_batch(state.model, X_batch)
    classes = (probs >= active_threshold).astype(int)

    df_result = df_clean.copy()
    df_result["ChurnPrediction"]  = classes
    df_result["ChurnProbability"] = probs.round(4)
    df_result["RiskLabel"]        = [_risk_tier(p, active_threshold) for p in probs]

    # Keep original non-empty rows (including ID / extra columns) aligned with df_clean
    df_source = df_batch.loc[df_clean.index].reset_index(drop=True)

    # Replace NaN/Inf with None so the JSON serializer doesn't choke
    df_result = df_result.replace([np.nan, np.inf, -np.inf], None)

    high   = int((probs >= 0.75).sum())
    medium = int(((probs >= med_cutoff) & (probs < 0.75)).sum())
    low    = int((probs < med_cutoff).sum())

    at_risk = _build_batch_at_risk(
        df_source=df_source,
        X_batch=X_batch,
        probs=probs,
        feat_names=prepared["feature_names"],
        threshold=med_cutoff,
    )

    return {
        "total":     len(df_result),
        "threshold": active_threshold,
        "summary":   {"high_risk": high, "medium_risk": medium, "low_risk": low},
        "at_risk":   at_risk,
        "results":   df_result.to_dict(orient="records"),
        "warnings":  _build_warnings(info),
    }


@router.post("/batch/download")
async def download_batch(file: UploadFile = File(...)):
    """Same as /batch but returns a scored CSV for download."""
    result = await predict_batch_customers(file)
    df     = pd.DataFrame(result["results"])
    # Restore NaN for CSV export (None becomes empty cell, which is correct)
    csv_bytes = df.to_csv(index=False, na_rep='').encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=churn_predictions.csv"},
    )


@router.post("/batch/validate")
async def validate_batch(file: UploadFile = File(...)):
    """
    Dry-run validation — checks the CSV without running inference.
    Returns what's missing, what will be imputed, and whether it's safe to proceed.
    """
    _require_model()

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    if df.empty:
        raise HTTPException(status_code=422, detail="The uploaded CSV is empty.")

    try:
        _, info = _validate_and_clean(df.copy())
    except HTTPException:
        raise

    prepared     = state.prepared_data
    expected_all = set(prepared["numeric_cols"]) | set(prepared["categorical_cols"])

    return {
        "valid":           True,
        "total_rows":      info["total_rows"],
        "dropped_empty":   info["dropped_empty"],
        "missing_cols":    info["missing_cols"],
        "extra_cols":      info["extra_cols"],
        "rows_with_nulls": info["rows_with_nulls"],
        "expected_cols":   sorted(expected_all),
        "warnings":        _build_warnings(info),
        "ready_to_score":  True,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_row_list(items: list[str], max_items: int = 10) -> str:
    """Format a list of row labels with a concise overflow summary."""
    if len(items) <= max_items:
        return ", ".join(items)
    shown = ", ".join(items[:max_items])
    return f"{shown}, … and {len(items) - max_items} more"


def _build_warnings(info: dict) -> list[str]:
    warnings = []
    if info["dropped_empty"]:
        empty_labels = [f"Row {n}" for n in info.get("empty_rows", [])]
        suffix = f": {_format_row_list(empty_labels)}" if empty_labels else ""
        warnings.append(f"{info['dropped_empty']} completely empty row(s) were removed{suffix}.")
    if info["missing_cols"]:
        warnings.append(
            f"{len(info['missing_cols'])} expected column(s) were missing and filled with nulls "
            f"for imputation: {', '.join(info['missing_cols'])}."
        )
    if info["extra_cols"]:
        warnings.append(
            f"{len(info['extra_cols'])} unrecognised column(s) were ignored: "
            f"{', '.join(info['extra_cols'])}."
        )
    if info["rows_with_nulls"]:
        warnings.append(
            f"{info['rows_with_nulls']} row(s) had missing values — "
            f"median/mode imputation was applied automatically."
        )
    return warnings


def _build_batch_at_risk(
    df_source: pd.DataFrame,
    X_batch: np.ndarray,
    probs: np.ndarray,
    feat_names: list[str],
    top_n: int = 10,
    threshold: float = 0.45,
) -> list[dict]:
    """Return top_n highest-risk rows from a batch upload with SHAP reasons."""
    top_rows = sorted(
        ((i, float(p)) for i, p in enumerate(probs) if p >= threshold),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]

    if not top_rows:
        return []

    id_col    = find_matching_col(df_source, ID_CANDIDATES)
    value_col = find_matching_col(df_source, VALUE_CANDIDATES)
    plan_col  = find_matching_col(df_source, PLAN_CANDIDATES)

    shap_top = None
    if state.shap_explainer is not None:
        try:
            top_indices = [i for i, _ in top_rows]
            shap_top = state.shap_explainer.shap_values(X_batch[top_indices])
        except Exception:
            shap_top = None

    rows = []
    for pos, (i, prob) in enumerate(top_rows):
        row = df_source.iloc[i]
        raw_id = row[id_col] if id_col else None
        customer_id = (
            str(raw_id) if raw_id is not None and not pd.isna(raw_id) else f"Customer #{i + 1}"
        )

        reason = "High churn probability"
        contributions = []
        if shap_top is not None and pos < len(shap_top):
            reason, contributions = summarize_shap_row(shap_top[pos], feat_names)

        monthly_value = format_money_value(row[value_col]) if value_col else None
        plan          = format_plan_value(row[plan_col], plan_col) if plan_col else None

        rows.append({
            "index":         i,
            "customer_id":   customer_id,
            "probability":   round(prob, 4),
            "risk_label":    _risk_tier(prob, threshold),
            "reason":        reason,
            "monthly_value": monthly_value,
            "plan":          plan,
            "contributions": contributions,
        })

    return rows


def _risk_tier(prob: float, active_threshold: float = 0.5) -> str:
    """Return a clean risk label aligned with the active decision threshold."""
    med_cutoff = min(0.45, active_threshold)
    if prob >= 0.75:
        return "High Risk"
    if prob >= med_cutoff:
        return "Medium Risk"
    return "Low Risk"


def _require_model():
    if state.model is None:
        raise HTTPException(
            status_code=400,
            detail="No model trained yet. Train a model first.",
        )
