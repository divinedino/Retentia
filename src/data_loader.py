"""
data_loader.py
Handles loading, validation, and initial profiling of customer datasets.
"""

import pandas as pd
import numpy as np
import io
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# Telco demo dataset (embedded so the app works with zero setup)
# ---------------------------------------------------------------------------

TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def load_demo_data() -> pd.DataFrame:
    """Load the IBM Telco churn dataset from GitHub."""
    try:
        df = pd.read_csv(TELCO_URL)
        return df
    except Exception:
        # Fallback: generate a small synthetic dataset so the app still works offline
        return _generate_synthetic_data(500)


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Parse a Streamlit UploadedFile object into a DataFrame."""
    content = uploaded_file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise ValueError(f"Could not parse file as CSV: {e}")
    return df


def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, str]:
    """
    Basic sanity checks on the loaded dataframe.
    Returns (is_valid, message).
    """
    if df.empty:
        return False, "The uploaded file is empty."
    if df.shape[0] < 50:
        return False, f"Dataset has only {df.shape[0]} rows — need at least 50 for meaningful training."
    if df.shape[1] < 3:
        return False, "Dataset has fewer than 3 columns."
    return True, "Dataset looks good."


def detect_target_column(df: pd.DataFrame) -> Optional[str]:
    """
    Heuristically find the churn/target column.
    Looks for columns named 'churn', 'churned', 'target', 'label' (case-insensitive).
    """
    candidates = ["churn", "churned", "target", "label", "attrition", "exited"]
    for col in df.columns:
        if col.strip().lower() in candidates:
            return col
    return None


def profile_dataframe(df: pd.DataFrame) -> dict:
    """Return a summary profile of the dataframe for display in the UI."""
    total = len(df)
    missing = df.isnull().sum().sum()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    return {
        "rows": total,
        "columns": df.shape[1],
        "numeric_features": len(numeric_cols),
        "categorical_features": len(categorical_cols),
        "missing_values": int(missing),
        "missing_pct": round(missing / (total * df.shape[1]) * 100, 2),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }


# ---------------------------------------------------------------------------
# Synthetic fallback
# ---------------------------------------------------------------------------

def _generate_synthetic_data(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "customerID": [f"CUST-{i:04d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": rng.integers(0, 72, n),
        "PhoneService": rng.choice(["Yes", "No"], n),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": rng.choice(["Yes", "No"], n),
        "PaymentMethod": rng.choice(
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n
        ),
        "MonthlyCharges": rng.uniform(18, 118, n).round(2),
        "TotalCharges": rng.uniform(18, 8000, n).round(2),
        "Churn": rng.choice(["Yes", "No"], n, p=[0.27, 0.73]),
    })
    return df
