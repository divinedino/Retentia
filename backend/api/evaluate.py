"""
api/evaluate.py
Model evaluation, metrics, and at-risk customer endpoints.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from predictor import top_shap_features, predict_batch, risk_label
from trainer import compute_threshold_metrics
from persistence import load_meta, save_meta
import state

router = APIRouter()

# ---------------------------------------------------------------------------
# Human-readable labels for raw feature names
# ---------------------------------------------------------------------------

FEATURE_LABELS = {
    # Telco dataset
    "tenure":            "Short tenure",
    "monthlycharges":    "High monthly charges",
    "totalcharges":      "Low total charges",
    "contract":          "Month-to-month contract",
    "internetservice":   "Fiber optic internet",
    "onlinesecurity":    "No online security",
    "techsupport":       "No tech support",
    "paymentmethod":     "Electronic check payment",
    "paperlessbilling":  "Paperless billing",
    "multiplelines":     "Multiple lines",
    "seniorcitizen":     "Senior citizen",
    "partner":           "No partner on account",
    "dependents":        "No dependents",
    "phoneservice":      "Phone service active",
    "onlinebackup":      "No online backup",
    "deviceprotection":  "No device protection",
    "streamingtv":       "Streaming TV active",
    "streamingmovies":   "Streaming movies active",

    # Bank churn dataset
    "creditscore":       "Low credit score",
    "geography":         "High-churn region",
    "city":              "Region / city",
    "gender":            "Gender",
    "age":               "Age risk factor",
    "tenureyears":       "Short tenure",
    "balance":           "Account balance",
    "accountbalance":    "Account balance",
    "numofproducts":     "Number of products",
    "numberofproducts":  "Number of products",
    "numproducts":       "Number of products",
    "hascrcard":         "Credit card status",
    "hascreditcard":     "Credit card status",
    "isactivemember":    "Inactive member",
    "estimatedsalary":   "Estimated salary",
    "salary":            "Estimated salary",
    "exited":            "Previously churned",
    "complaintscore":    "Complaint history",
    "complaintslast12m": "Recent complaints",
    "satisfactionscore": "Low satisfaction score",
    "pointearned":       "Low points earned",
    "cardtype":          "Card type",
    "preferredchannel":  "Preferred channel",

    # SaaS churn dataset
    "contract_type":         "Contract type",
    "tenure_months":         "Short tenure",
    "monthly_price_usd":     "High monthly price",
    "total_charges_usd":     "Total charges",
    "discount_pct":          "Discount level",
    "seats":                 "Seat count",
    "late_payments_6m":      "Late payments",
    "logins_last_30d":       "Low login activity",
    "avg_session_minutes":   "Short session duration",
    "features_used":         "Low feature adoption",
    "days_since_last_login": "Days since last login",
    "support_tickets_90d":   "High support tickets",
    "avg_csat":              "Low CSAT score",
    "nps_score":             "Low NPS score",
    "used_api":              "API usage",
    "has_mobile_app":        "Mobile app usage",
    "autopay":               "Autopay status",
    "acquisition_channel":   "Acquisition channel",
}

OHE_PREFIX_LABELS = {
    "city":             "City",
    "geography":        "Region",
    "preferredchannel": "Channel",
    "gender":           "Gender",
    "contract":         "Contract",
    "contract_type":    "Contract",
    "paymentmethod":    "Payment",
    "payment_method":   "Payment",
    "internetservice":  "Internet",
    "cardtype":         "Card type",
    "plan":             "Plan",
    "industry":         "Industry",
    "country":          "Country",
}


def _readable_reason(feature_name: str) -> str:
    """Map a raw feature name to a plain-English churn reason."""
    lower = feature_name.lower()

    # Exact full-name match first (handles snake_case SaaS features)
    if lower in FEATURE_LABELS:
        return FEATURE_LABELS[lower]

    # Check if this is an OHE feature like "PreferredChannel_Branch" or "contract_type_Monthly"
    for prefix, display_prefix in OHE_PREFIX_LABELS.items():
        token = f"{prefix}_"
        if lower.startswith(token):
            val = feature_name[len(token):].replace("_", " ").strip()
            if val:
                return f"{display_prefix}: {val}"

    # Fallback prefix match on first underscore-delimited segment
    base = lower.split("_")[0]
    for length in range(len(base), 1, -1):
        match = FEATURE_LABELS.get(base[:length])
        if match:
            return match

    return feature_name.replace("_", " ").title()


ID_CANDIDATES = {
    "customerid", "customer_id", "id", "accountid", "account_id",
    "name", "customer", "rownumber",
}
VALUE_CANDIDATES = {
    "monthly_value", "monthlycharges", "monthly_charges", "monthly_price_usd",
    "mrr", "revenue", "account_value", "customer_value", "value",
}
PLAN_CANDIDATES = {
    "contract", "contract_type", "plan", "subscription", "tier",
    "cardtype", "card_type", "numofproducts", "numberofproducts",
    "numproducts", "num_products", "preferredchannel", "preferred_channel",
}
PRODUCT_COUNT_COLS = {"numofproducts", "numberofproducts", "numproducts", "num_products"}


def find_matching_col(df: pd.DataFrame, candidates: set[str]):
    """Return the first column in df whose lowercase name is in candidates."""
    if df is None:
        return None
    for col in df.columns:
        if col.lower() in candidates:
            return col
    return None


def format_plan_value(val, col_name: str | None) -> str | None:
    """Format a plan/tier/product-count value for display."""
    if val is None or pd.isna(val):
        return None
    if col_name and col_name.lower() in PRODUCT_COUNT_COLS:
        try:
            n = int(float(val))
            return f"{n} product" if n == 1 else f"{n} products"
        except (ValueError, TypeError):
            pass
    s = str(val).strip()
    return s if s else None


def format_money_value(val) -> str | None:
    """Format a numeric monetary value for display."""
    if val is None or pd.isna(val):
        return None
    try:
        num = float(val)
        if np.isnan(num) or np.isinf(num):
            return None
        return f"${num:,.0f}"
    except (ValueError, TypeError):
        return None


def summarize_shap_row(sv: np.ndarray, feat_names: list[str]) -> tuple[str, list[dict]]:
    """Return (top_reason, top_contributions) for a single SHAP vector."""
    positive_mask = sv > 0
    if positive_mask.any():
        top_idx = int(np.argmax(np.where(positive_mask, sv, -np.inf)))
    else:
        top_idx = int(np.argmax(sv))
    reason = _readable_reason(feat_names[top_idx])

    contributions = sorted(
        [
            {
                "feature":    feat_names[j],
                "label":      _readable_reason(feat_names[j]),
                "shap_value": round(float(sv[j]), 4),
                "pushes":     "churn" if sv[j] > 0 else "retention",
            }
            for j in range(len(sv))
        ],
        key=lambda x: abs(x["shap_value"]),
        reverse=True,
    )[:8]
    return reason, contributions


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

class ThresholdUpdate(BaseModel):
    threshold: float = Field(..., ge=0.05, le=0.95)


@router.get("/metrics")
def get_metrics():
    """Full evaluation metrics for the trained model."""
    if state.metrics is None:
        raise HTTPException(status_code=400, detail="No model trained yet.")
    m = state.metrics
    active_threshold = float(load_meta().get("threshold", 0.5) or 0.5)
    return {
        "threshold":  m.get("threshold", active_threshold),
        "accuracy":   m["accuracy"],
        "roc_auc":    m["roc_auc"],
        "precision":  m["precision"],
        "recall":     m["recall"],
        "f1":         m["f1"],
        "confusion_matrix": m["confusion_matrix"],
        "roc_curve":  m["roc_curve"],
        "pr_curve":   m["pr_curve"],
        "score_distribution": {
            "y_prob": m["y_prob"],
            "y_test": m["y_test"],
        },
        "classification_report": m["classification_report"],
    }


@router.put("/threshold")
def set_threshold(body: ThresholdUpdate):
    """Persist a decision threshold and update stored evaluation metrics."""
    new_threshold = round(float(body.threshold), 4)
    meta = load_meta()
    meta["threshold"] = new_threshold

    if state.metrics is not None:
        updated = compute_threshold_metrics(
            state.metrics["y_test"],
            state.metrics["y_prob"],
            threshold=new_threshold,
        )
        state.metrics = updated
        meta["metrics"] = {
            "accuracy":  updated["accuracy"],
            "roc_auc":   updated["roc_auc"],
            "precision": updated["precision"],
            "recall":    updated["recall"],
            "f1":        updated["f1"],
        }

    save_meta(meta)
    return {
        "threshold": new_threshold,
        "metrics": meta.get("metrics"),
    }


@router.get("/feature-importance")
def get_feature_importance(top_n: int = 15):
    """Top N features ranked by mean absolute SHAP value."""
    if (
        state.shap_values is None
        or state.prepared_data is None
        or "feature_names" not in state.prepared_data
    ):
        raise HTTPException(status_code=400, detail="No SHAP values available.")
    df = top_shap_features(
        state.shap_values,
        state.prepared_data["feature_names"],
        top_n=top_n,
    )
    return df.to_dict(orient="records")


@router.get("/at-risk")
def get_at_risk(top_n: int = 20, threshold: float = 0.45):
    """
    Top N highest-risk customers from the test set.

    Returns per-customer:
    - real identifier (from the data if an ID column exists)
    - churn probability + risk label
    - plain-English main reason (top positive SHAP feature)
    - account value and plan (if columns exist)
    - top SHAP contributions for the reach-out modal
    """
    if (
        state.model is None
        or state.prepared_data is None
        or "X_test" not in state.prepared_data
    ):
        raise HTTPException(status_code=400, detail="No model trained yet.")

    active_threshold = float(load_meta().get("threshold", 0.5) or 0.5)
    effective_threshold = min(threshold, active_threshold)
    threshold = effective_threshold

    prepared   = state.prepared_data
    X_test     = prepared["X_test"]
    X_raw      = prepared.get("X_raw")
    df_raw     = prepared.get("df_raw")
    feat_names = prepared["feature_names"]
    shap_mat   = state.shap_values          # (n_test, n_features)
    test_idx   = prepared.get("test_indices")  # may be None

    # Align df_raw with X_raw so dropped ID columns (AccountID, customerID, etc.) remain accessible
    source_df = X_raw
    if df_raw is not None:
        if X_raw is not None:
            try:
                source_df = df_raw.loc[X_raw.index]
            except Exception:
                source_df = df_raw if len(df_raw) == len(X_raw) else X_raw
        else:
            source_df = df_raw

    classes, probs = predict_batch(state.model, X_test)

    id_col    = find_matching_col(source_df, ID_CANDIDATES)
    value_col = find_matching_col(source_df, VALUE_CANDIDATES)
    plan_col  = find_matching_col(source_df, PLAN_CANDIDATES)

    def raw_val(row_i, col):
        """Safely read a value from source_df for test-set row i."""
        if col is None or source_df is None:
            return None
        try:
            idx = test_idx[row_i] if test_idx is not None else row_i
            return source_df.iloc[idx][col]
        except Exception:
            return None

    # Pick top_n indices sorted descending before computing any missing SHAP rows
    candidates = sorted(
        ((i, float(prob)) for i, prob in enumerate(probs) if prob >= threshold),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]

    rows = []
    for i, prob in candidates:
        raw_id = raw_val(i, id_col)
        customer_id = (
            str(raw_id) if raw_id is not None and not pd.isna(raw_id) else f"Customer #{i + 1}"
        )

        # SHAP reason (use precomputed matrix or compute on the fly if row > max_rows)
        reason        = "High churn probability"
        contributions = []
        sv = None
        if shap_mat is not None and i < len(shap_mat):
            sv = shap_mat[i]
        elif state.shap_explainer is not None:
            try:
                sv = state.shap_explainer.shap_values(X_test[i:i + 1])[0]
            except Exception:
                sv = None

        if sv is not None:
            reason, contributions = summarize_shap_row(sv, feat_names)

        monthly_value = format_money_value(raw_val(i, value_col))
        plan          = format_plan_value(raw_val(i, plan_col), plan_col)

        rows.append({
            "index":         i,
            "customer_id":   customer_id,
            "probability":   round(prob, 4),
            "risk_label":    risk_label(prob).replace("🔴 ", "").replace("🟡 ", "").replace("🟢 ", ""),
            "reason":        reason,
            "monthly_value": monthly_value,
            "plan":          plan,
            "contributions": contributions,
        })

    return rows
