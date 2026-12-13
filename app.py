"""
app.py
Main Streamlit application for ChurnPredictor.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader import (
    load_demo_data,
    load_uploaded_file,
    validate_dataframe,
    detect_target_column,
    profile_dataframe,
)
from preprocessor import prepare_data, preprocess_single_input
from trainer import train_model, cross_validate_model, save_model, load_model
from predictor import (
    predict_single,
    predict_batch,
    risk_label,
    compute_shap_values,
    top_shap_features,
    explain_single_prediction,
)
from visualizations import (
    plot_churn_distribution,
    plot_feature_distributions,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_feature_importance,
    plot_shap_waterfall,
    plot_churn_probability_gauge,
    plot_score_distribution,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="ChurnPredictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "models/xgb_churn_model.pkl"


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False
if "prepared_data" not in st.session_state:
    st.session_state.prepared_data = None
if "model" not in st.session_state:
    st.session_state.model = None
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "shap_values" not in st.session_state:
    st.session_state.shap_values = None
if "shap_explainer" not in st.session_state:
    st.session_state.shap_explainer = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("📊 ChurnPredictor")
st.sidebar.markdown("**Customer Churn Prediction**")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📂 Data Upload & EDA",
        "🧠 Train Model",
        "📈 Model Evaluation",
        "🔮 Single Prediction",
        "📋 Batch Prediction",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Tech Stack**\n\n"
    "- Python 3.10+\n"
    "- Pandas, NumPy\n"
    "- Scikit-learn\n"
    "- XGBoost\n"
    "- SHAP\n"
    "- Streamlit"
)


# ---------------------------------------------------------------------------
# Page: Home
# ---------------------------------------------------------------------------

if page == "🏠 Home":
    st.title("🏠 Welcome to ChurnPredictor")
    st.markdown(
        """
        A production-grade machine learning application for predicting customer churn,
        designed to help businesses identify at-risk customers and take proactive action.
        """
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Algorithm", "XGBoost")
    with col2:
        st.metric("Explainability", "SHAP")
    with col3:
        st.metric("Deployment", "Streamlit")

    st.markdown("---")
    st.subheader("✨ Key Features")
    st.markdown(
        """
        - **📂 Data Upload** — Use the demo dataset or upload your own CSV
        - **🔍 Exploratory Data Analysis** — Automated profiling and visualizations
        - **🧠 Automated Training** — SMOTE oversampling, hyperparameter tuning
        - **📊 Model Evaluation** — ROC, precision-recall, confusion matrix, feature importance
        - **🔮 Single Prediction** — Interactive form for one customer
        - **📋 Batch Prediction** — Upload CSV and get churn probabilities for all customers
        - **🧩 SHAP Explainability** — Understand *why* a customer is flagged as high risk
        """
    )

    st.markdown("---")
    st.subheader("🚀 Getting Started")
    st.markdown(
        """
        1. Go to **📂 Data Upload & EDA** to load data
        2. Click **🧠 Train Model** to train the XGBoost classifier
        3. Review metrics in **📈 Model Evaluation**
        4. Make predictions in **🔮 Single Prediction** or **📋 Batch Prediction**
        """
    )


# ---------------------------------------------------------------------------
# Page: Data Upload & EDA
# ---------------------------------------------------------------------------

elif page == "📂 Data Upload & EDA":
    st.title("📂 Data Upload & Exploratory Data Analysis")

    data_source = st.radio(
        "Choose data source:",
        ["📦 Use Demo Dataset (Telco)", "📁 Upload Your Own CSV"],
    )

    df_raw = None

    if data_source == "📦 Use Demo Dataset (Telco)":
        with st.spinner("Loading demo dataset..."):
            df_raw = load_demo_data()
            st.success("✅ Demo dataset loaded successfully!")
    else:
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded_file:
            df_raw = load_uploaded_file(uploaded_file)
            st.success("✅ File uploaded successfully!")

    if df_raw is not None:
        is_valid, msg = validate_dataframe(df_raw)
        if not is_valid:
            st.error(f"❌ {msg}")
        else:
            st.info(msg)

            # Detect target
            target_col = detect_target_column(df_raw)
            if target_col is None:
                st.warning("⚠️ Could not auto-detect target column. Please specify manually.")
                target_col = st.selectbox("Select target column:", df_raw.columns.tolist())
            else:
                st.success(f"✅ Target column detected: **{target_col}**")

            # Profile
            profile = profile_dataframe(df_raw)
            st.markdown("### 📊 Dataset Summary")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Rows", profile["rows"])
            col2.metric("Columns", profile["columns"])
            col3.metric("Numeric Features", profile["numeric_features"])
            col4.metric("Categorical Features", profile["categorical_features"])

            if profile["missing_values"] > 0:
                st.warning(
                    f"⚠️ Dataset contains {profile['missing_values']} missing values "
                    f"({profile['missing_pct']}%) — will be imputed during preprocessing."
                )

            # Preview
            st.markdown("### 🔍 Data Preview")
            st.dataframe(df_raw.head(50), use_container_width=True)

            # Visualizations
            st.markdown("### 📊 Visualizations")
            y_raw = df_raw[target_col]

            # Churn distribution
            from preprocessor import encode_target
            y_enc, label_map = encode_target(y_raw)
            fig_dist = plot_churn_distribution(y_enc, label_map)
            st.plotly_chart(fig_dist, use_container_width=True)

            # Feature distributions (sample a few)
            numeric_sample = profile["numeric_cols"][:3]
            categorical_sample = profile["categorical_cols"][:3]
            sample_cols = numeric_sample + categorical_sample
            if sample_cols:
                fig_feat = plot_feature_distributions(df_raw, target_col, sample_cols)
                st.plotly_chart(fig_feat, use_container_width=True)

            # Store in session
            if st.button("✅ Confirm & Prepare Data for Training"):
                with st.spinner("Preparing data..."):
                    prepared = prepare_data(df_raw, target_col=target_col, use_smote=True)
                    st.session_state.prepared_data = prepared
                    st.session_state.data_loaded = True
                    st.success("✅ Data ready for training! Go to **🧠 Train Model**.")
    else:
        st.info("👆 Please select a data source above.")


# ---------------------------------------------------------------------------
# Page: Train Model
# ---------------------------------------------------------------------------

elif page == "🧠 Train Model":
    st.title("🧠 Train Model")

    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load and prepare data first in **📂 Data Upload & EDA**.")
    else:
        prepared = st.session_state.prepared_data
        st.success(f"✅ Data ready: {prepared['X_train'].shape[0]} training samples.")

        st.markdown("### ⚙️ Training Configuration")
        col1, col2 = st.columns(2)
        with col1:
            use_cv = st.checkbox("Run 5-fold cross-validation (slower)", value=False)
        with col2:
            st.info("Using pre-tuned XGBoost hyperparameters for typical churn datasets.")

        if st.button("🚀 Train Model"):
            with st.spinner("Training XGBoost classifier... this may take a minute."):
                model, metrics = train_model(
                    prepared["X_train"],
                    prepared["y_train"],
                    prepared["X_test"],
                    prepared["y_test"],
                )
                st.session_state.model = model
                st.session_state.metrics = metrics
                st.session_state.model_trained = True

                # Compute SHAP
                shap_vals, explainer = compute_shap_values(
                    model,
                    prepared["X_test"],
                    prepared["feature_names"],
                )
                st.session_state.shap_values = shap_vals
                st.session_state.shap_explainer = explainer

                # Save model
                save_model(model, MODEL_PATH)

                st.success("✅ Model trained successfully!")
                st.balloons()

                # Show metrics
                st.markdown("### 📊 Training Results")
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
                col2.metric("ROC-AUC", f"{metrics['roc_auc']:.2%}")
                col3.metric("Precision", f"{metrics['precision']:.2%}")
                col4.metric("Recall", f"{metrics['recall']:.2%}")

                if use_cv:
                    with st.spinner("Running cross-validation..."):
                        cv_results = cross_validate_model(
                            np.vstack([prepared["X_train"], prepared["X_test"]]),
                            np.hstack([prepared["y_train"], prepared["y_test"]]),
                        )
                        st.markdown("### 🔁 Cross-Validation Results")
                        st.json(cv_results)


# ---------------------------------------------------------------------------
# Page: Model Evaluation
# ---------------------------------------------------------------------------

elif page == "📈 Model Evaluation":
    st.title("📈 Model Evaluation")

    if not st.session_state.model_trained:
        st.warning("⚠️ Train the model first in **🧠 Train Model**.")
    else:
        metrics = st.session_state.metrics
        prepared = st.session_state.prepared_data
        shap_vals = st.session_state.shap_values

        st.markdown("### 📊 Performance Metrics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        col2.metric("ROC-AUC", f"{metrics['roc_auc']:.2%}")
        col3.metric("Precision", f"{metrics['precision']:.2%}")
        col4.metric("Recall", f"{metrics['recall']:.2%}")

        st.markdown("---")

        # Confusion Matrix
        col1, col2 = st.columns(2)
        with col1:
            fig_cm = plot_confusion_matrix(metrics["confusion_matrix"])
            st.plotly_chart(fig_cm, use_container_width=True)
        with col2:
            fig_roc = plot_roc_curve(
                metrics["roc_curve"]["fpr"],
                metrics["roc_curve"]["tpr"],
                metrics["roc_auc"],
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        # Precision-Recall
        col1, col2 = st.columns(2)
        with col1:
            fig_pr = plot_precision_recall_curve(
                metrics["pr_curve"]["precision"],
                metrics["pr_curve"]["recall"],
            )
            st.plotly_chart(fig_pr, use_container_width=True)
        with col2:
            fig_dist = plot_score_distribution(metrics["y_prob"], metrics["y_test"])
            st.plotly_chart(fig_dist, use_container_width=True)

        # SHAP feature importance
        st.markdown("### 🔍 Feature Importance (SHAP)")
        top_feats = top_shap_features(shap_vals, prepared["feature_names"], top_n=15)
        fig_imp = plot_feature_importance(top_feats)
        st.plotly_chart(fig_imp, use_container_width=True)

        with st.expander("📋 See Full Classification Report"):
            st.json(metrics["classification_report"])


# ---------------------------------------------------------------------------
# Page: Single Prediction
# ---------------------------------------------------------------------------

elif page == "🔮 Single Prediction":
    st.title("🔮 Single Customer Prediction")

    if not st.session_state.model_trained:
        st.warning("⚠️ Train the model first in **🧠 Train Model**.")
    else:
        prepared = st.session_state.prepared_data
        model = st.session_state.model
        explainer = st.session_state.shap_explainer

        st.markdown("### 📝 Enter Customer Details")
        st.info("Fill in as many fields as possible. Missing values will be imputed.")

        # Build form dynamically from features
        input_dict = {}
        numeric_cols = prepared["numeric_cols"]
        categorical_cols = prepared["categorical_cols"]

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Numeric Features**")
            for col in numeric_cols:
                input_dict[col] = st.number_input(col, value=0.0, step=0.1)

        with col2:
            st.markdown("**Categorical Features**")
            for col in categorical_cols:
                # Try to infer options from raw data
                options = [""] + sorted(prepared["X_raw"][col].astype(str).unique().tolist())
                input_dict[col] = st.selectbox(col, options)

        if st.button("🔮 Predict Churn Risk"):
            with st.spinner("Computing prediction..."):
                X_input = preprocess_single_input(
                    input_dict,
                    prepared["preprocessor"],
                    numeric_cols,
                    categorical_cols,
                )
                cls, prob = predict_single(model, X_input)

                st.markdown("---")
                st.markdown("### 🎯 Prediction Result")

                col1, col2 = st.columns([1, 2])
                with col1:
                    fig_gauge = plot_churn_probability_gauge(prob)
                    st.plotly_chart(fig_gauge, use_container_width=True)
                with col2:
                    st.markdown(f"**Churn Risk:** {risk_label(prob)}")
                    st.markdown(f"**Churn Probability:** {prob * 100:.1f}%")
                    if cls == 1:
                        st.error("⚠️ **This customer is predicted to CHURN.**")
                    else:
                        st.success("✅ **This customer is predicted to STAY.**")

                # SHAP explanation
                st.markdown("### 🧩 Why This Prediction?")
                shap_df = explain_single_prediction(
                    explainer,
                    X_input,
                    prepared["feature_names"],
                )
                fig_waterfall = plot_shap_waterfall(shap_df, top_n=12)
                st.plotly_chart(fig_waterfall, use_container_width=True)

                with st.expander("📊 See All SHAP Contributions"):
                    st.dataframe(shap_df, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Batch Prediction
# ---------------------------------------------------------------------------

elif page == "📋 Batch Prediction":
    st.title("📋 Batch Prediction")

    if not st.session_state.model_trained:
        st.warning("⚠️ Train the model first in **🧠 Train Model**.")
    else:
        st.markdown("### 📂 Upload Customer CSV")
        st.info("Upload a CSV with the same features as the training data (target column optional).")

        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

        if uploaded_file:
            df_batch = load_uploaded_file(uploaded_file)
            st.success(f"✅ Loaded {len(df_batch)} rows.")
            st.dataframe(df_batch.head(), use_container_width=True)

            if st.button("🚀 Run Batch Prediction"):
                with st.spinner("Processing batch..."):
                    prepared = st.session_state.prepared_data
                    model = st.session_state.model

                    # Drop target if present
                    target_candidates = ["churn", "churned", "target", "label"]
                    for col in df_batch.columns:
                        if col.lower() in target_candidates:
                            df_batch = df_batch.drop(columns=[col])

                    # Preprocess
                    X_batch = prepared["preprocessor"].transform(df_batch)

                    # Predict
                    classes, probs = predict_batch(model, X_batch)

                    df_result = df_batch.copy()
                    df_result["ChurnPrediction"] = classes
                    df_result["ChurnProbability"] = probs
                    df_result["RiskLabel"] = [risk_label(p) for p in probs]

                    st.success("✅ Predictions complete!")
                    st.markdown("### 📊 Results")
                    st.dataframe(df_result, use_container_width=True)

                    # Download link
                    csv = df_result.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Results as CSV",
                        csv,
                        "churn_predictions.csv",
                        "text/csv",
                    )

                    # Summary stats
                    st.markdown("### 📈 Summary")
                    high_risk = (probs >= 0.75).sum()
                    medium_risk = ((probs >= 0.45) & (probs < 0.75)).sum()
                    low_risk = (probs < 0.45).sum()

                    col1, col2, col3 = st.columns(3)
                    col1.metric("🔴 High Risk", int(high_risk))
                    col2.metric("🟡 Medium Risk", int(medium_risk))
                    col3.metric("🟢 Low Risk", int(low_risk))


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.caption("Built with ❤️ using Streamlit, XGBoost, and SHAP")
