"""
preprocessor.py
Full preprocessing pipeline: cleaning, encoding, scaling, train/test split,
and optional SMOTE oversampling for class imbalance.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import os
from typing import Tuple, List, Optional


# ---------------------------------------------------------------------------
# Column definitions for Telco dataset (auto-detected otherwise)
# ---------------------------------------------------------------------------

TELCO_DROP_COLS = ["customerID"]
TELCO_TARGET = "Churn"


def coerce_numeric_columns(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    min_numeric_ratio: float = 0.7,
) -> Tuple[pd.DataFrame, List[dict]]:
    """
    Normalize whitespace-only strings to NaN and convert string columns that are
    predominantly numeric (e.g. 'TotalCharges' or dirty numeric columns like
    [500, 'hundred', 800]) into numeric dtypes, coercing invalid text to NaN
    for median imputation.

    Returns (cleaned_df, coerced_info_list).
    """
    df = df.copy()
    coerced_info: List[dict] = []

    str_cols = df.select_dtypes(include=["object", "string", "category"]).columns
    for col in str_cols:
        if col == target_col:
            continue

        # Treat whitespace-only cells as missing (NaN) across all text/cat columns
        cleaned_series = df[col].replace(r"^\s*$", np.nan, regex=True)
        df[col] = cleaned_series

        non_null = cleaned_series.dropna()
        if len(non_null) == 0:
            continue

        converted = pd.to_numeric(non_null, errors="coerce")
        valid_count = int(converted.notna().sum())

        if col == "TotalCharges" or (
            valid_count >= 3 and (valid_count / len(non_null)) >= min_numeric_ratio
        ):
            invalid_mask = converted.isna()
            invalid_count = int(invalid_mask.sum())
            if invalid_count > 0:
                examples = [str(v) for v in non_null[invalid_mask].unique()[:5]]
                coerced_info.append({
                    "column": col,
                    "count": invalid_count,
                    "examples": examples,
                })
            df[col] = pd.to_numeric(cleaned_series, errors="coerce")

    return df, coerced_info


def clean_dataframe(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    - Drop rows where target is null
    - Coerce numeric-like string columns (e.g. TotalCharges or dirty numeric cells)
    - Drop high-cardinality ID-like columns (>90% unique strings)
    """
    df = df.copy()

    # Drop rows with missing target
    df = df.dropna(subset=[target_col])

    # Coerce whitespace & predominantly-numeric string columns
    df, _ = coerce_numeric_columns(df, target_col=target_col)

    # Drop high-cardinality ID columns (unique strings > 90% of rows)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col == target_col:
            continue
        if df[col].nunique() / len(df) > 0.9:
            df = df.drop(columns=[col])

    return df


def encode_target(series: pd.Series) -> Tuple[np.ndarray, dict]:
    """
    Encode the target column to 0/1.
    Returns (encoded_array, label_map).
    """
    le = LabelEncoder()
    encoded = le.fit_transform(series.astype(str))
    label_map = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
    return encoded, label_map


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """Build a sklearn ColumnTransformer for numeric + categorical features."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ], remainder="drop")

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer,
                      numeric_cols: List[str],
                      categorical_cols: List[str]) -> List[str]:
    """Extract feature names after fitting a ColumnTransformer."""
    cat_names = []
    if categorical_cols:
        ohe = preprocessor.named_transformers_["cat"]["encoder"]
        cat_names = ohe.get_feature_names_out(categorical_cols).tolist()
    return numeric_cols + cat_names


def prepare_data(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    use_smote: bool = True,
    random_state: int = 42,
) -> dict:
    """
    Full preparation pipeline.
    Returns a dict with everything the trainer needs.
    """
    df = clean_dataframe(df, target_col)

    y_raw = df[target_col]
    X = df.drop(columns=[target_col])

    y, label_map = encode_target(y_raw)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Store the integer positions of test rows so we can map back to X_raw later
    test_indices = list(X_test_raw.index.map(lambda idx: X.index.get_loc(idx)))

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    feature_names = get_feature_names(preprocessor, numeric_cols, categorical_cols)

    if use_smote and y_train.sum() / len(y_train) < 0.4:
        smote = SMOTE(random_state=random_state)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "label_map": label_map,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "X_raw": X,
        "y_raw": y,
        "test_indices": test_indices,
    }


def preprocess_single_input(input_dict: dict,
                             preprocessor: ColumnTransformer,
                             numeric_cols: List[str],
                             categorical_cols: List[str]) -> np.ndarray:
    """Transform a single customer's input dict for prediction."""
    all_cols = numeric_cols + categorical_cols
    row = {col: input_dict.get(col, np.nan) for col in all_cols}
    df = pd.DataFrame([row])
    return preprocessor.transform(df)


def save_preprocessor(preprocessor: ColumnTransformer, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str) -> ColumnTransformer:
    return joblib.load(path)
