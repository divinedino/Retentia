"""
visualizations.py
All Plotly chart generators used by the Streamlit app.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import List, Optional


BRAND_COLOR = "#4F46E5"       # indigo
DANGER_COLOR = "#EF4444"      # red
SUCCESS_COLOR = "#10B981"     # green
WARNING_COLOR = "#F59E0B"     # amber
NEUTRAL_COLOR = "#6B7280"     # gray


# ---------------------------------------------------------------------------
# Data exploration
# ---------------------------------------------------------------------------

def plot_churn_distribution(y: np.ndarray, label_map: dict) -> go.Figure:
    inv = {v: k for k, v in label_map.items()}
    labels = [inv.get(i, str(i)) for i in [0, 1]]
    counts = [int((y == 0).sum()), int((y == 1).sum())]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=counts,
        hole=0.5,
        marker_colors=[SUCCESS_COLOR, DANGER_COLOR],
        textinfo="label+percent",
    ))
    fig.update_layout(
        title="Churn Distribution",
        showlegend=True,
        height=350,
        margin=dict(t=50, b=20, l=20, r=20),
    )
    return fig


def plot_feature_distributions(df: pd.DataFrame, target_col: str, cols: List[str]) -> go.Figure:
    n = min(len(cols), 6)
    cols = cols[:n]
    rows = (n + 1) // 2
    fig = make_subplots(rows=rows, cols=2, subplot_titles=cols)

    churn_vals = df[target_col].astype(str).unique()
    colors = [SUCCESS_COLOR, DANGER_COLOR]

    for i, col in enumerate(cols):
        r, c = divmod(i, 2)
        for j, churn_val in enumerate(churn_vals):
            subset = df[df[target_col].astype(str) == churn_val][col].dropna()
            if pd.api.types.is_numeric_dtype(df[col]):
                fig.add_trace(go.Histogram(
                    x=subset, name=f"Churn={churn_val}",
                    marker_color=colors[j % 2], opacity=0.7,
                    showlegend=(i == 0),
                ), row=r + 1, col=c + 1)
            else:
                vc = subset.value_counts()
                fig.add_trace(go.Bar(
                    x=vc.index, y=vc.values,
                    name=f"Churn={churn_val}",
                    marker_color=colors[j % 2], opacity=0.8,
                    showlegend=(i == 0),
                ), row=r + 1, col=c + 1)

    fig.update_layout(
        height=280 * rows,
        barmode="overlay",
        title_text="Feature Distributions by Churn Status",
        margin=dict(t=60, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm: list, labels: Optional[List[str]] = None) -> go.Figure:
    if labels is None:
        labels = ["No Churn", "Churn"]
    z = np.array(cm)
    text = [[str(v) for v in row] for row in z]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=labels,
        y=labels,
        text=text,
        texttemplate="%{text}",
        colorscale=[[0, "#F0FDF4"], [1, BRAND_COLOR]],
        showscale=False,
    ))
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=380,
        margin=dict(t=50, b=50),
    )
    return fig


def plot_roc_curve(fpr: list, tpr: list, auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        name=f"XGBoost (AUC = {auc:.3f})",
        line=dict(color=BRAND_COLOR, width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(color=NEUTRAL_COLOR, width=1.5, dash="dash"),
    ))
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=400,
        legend=dict(x=0.6, y=0.1),
        margin=dict(t=50, b=50),
    )
    return fig


def plot_precision_recall_curve(precision: list, recall: list) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=recall, y=precision,
        mode="lines",
        fill="tozeroy",
        line=dict(color=BRAND_COLOR, width=2.5),
        fillcolor="rgba(79,70,229,0.15)",
    ))
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=400,
        margin=dict(t=50, b=50),
    )
    return fig


def plot_feature_importance(importance_df: pd.DataFrame) -> go.Figure:
    df = importance_df.sort_values("importance", ascending=True)
    fig = go.Figure(go.Bar(
        x=df["importance"],
        y=df["feature"],
        orientation="h",
        marker_color=BRAND_COLOR,
    ))
    fig.update_layout(
        title="Top Features by SHAP Importance",
        xaxis_title="Mean |SHAP value|",
        height=max(350, len(df) * 36),
        margin=dict(t=50, b=50, l=200),
    )
    return fig


def plot_shap_waterfall(shap_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    df = shap_df.head(top_n).copy()
    colors = [DANGER_COLOR if v > 0 else SUCCESS_COLOR for v in df["shap_value"]]

    fig = go.Figure(go.Bar(
        x=df["shap_value"],
        y=df["feature"],
        orientation="h",
        marker_color=colors,
        text=df["direction"],
        textposition="outside",
    ))
    fig.update_layout(
        title="SHAP Feature Contributions (This Customer)",
        xaxis_title="SHAP Value (impact on churn probability)",
        height=max(350, top_n * 40),
        margin=dict(t=50, b=50, l=220),
    )
    return fig


def plot_churn_probability_gauge(prob: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 40}},
        delta={"reference": 50, "increasing": {"color": DANGER_COLOR}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": BRAND_COLOR},
            "steps": [
                {"range": [0, 45], "color": "#D1FAE5"},
                {"range": [45, 75], "color": "#FEF3C7"},
                {"range": [75, 100], "color": "#FEE2E2"},
            ],
            "threshold": {
                "line": {"color": DANGER_COLOR, "width": 4},
                "thickness": 0.75,
                "value": 75,
            },
        },
        title={"text": "Churn Risk Score"},
    ))
    fig.update_layout(height=300, margin=dict(t=30, b=10, l=20, r=20))
    return fig


def plot_score_distribution(y_prob: list, y_test: list) -> go.Figure:
    probs = np.array(y_prob)
    labels = np.array(y_test)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=probs[labels == 0], name="No Churn",
        marker_color=SUCCESS_COLOR, opacity=0.7, nbinsx=40,
    ))
    fig.add_trace(go.Histogram(
        x=probs[labels == 1], name="Churn",
        marker_color=DANGER_COLOR, opacity=0.7, nbinsx=40,
    ))
    fig.update_layout(
        barmode="overlay",
        title="Predicted Probability Distribution",
        xaxis_title="Churn Probability",
        yaxis_title="Count",
        height=380,
        margin=dict(t=50, b=50),
    )
    return fig
