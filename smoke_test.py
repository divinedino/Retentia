import sys
sys.path.insert(0, 'src')

from data_loader import load_demo_data, validate_dataframe, detect_target_column
from preprocessor import prepare_data
from trainer import train_model
from predictor import predict_batch, risk_label, compute_shap_values, top_shap_features

print("Loading demo data...")
df = load_demo_data()
print(f"  Loaded: {df.shape}")

target = detect_target_column(df)
print(f"  Target: {target}")

print("Preparing data...")
prepared = prepare_data(df, target_col=target, use_smote=True)
print(f"  Train: {prepared['X_train'].shape}, Test: {prepared['X_test'].shape}")

print("Training model...")
model, metrics = train_model(
    prepared["X_train"], prepared["y_train"],
    prepared["X_test"],  prepared["y_test"],
)
print(f"  Accuracy : {metrics['accuracy']}")
print(f"  ROC-AUC  : {metrics['roc_auc']}")
print(f"  Precision: {metrics['precision']}")
print(f"  Recall   : {metrics['recall']}")
print(f"  F1       : {metrics['f1']}")

print("Running batch prediction...")
classes, probs = predict_batch(model, prepared["X_test"])
print(f"  Predicted {classes.sum()} churners out of {len(classes)} customers")
print(f"  High risk   : {(probs >= 0.75).sum()}")
print(f"  Medium risk : {((probs >= 0.45) & (probs < 0.75)).sum()}")
print(f"  Low risk    : {(probs < 0.45).sum()}")

print("Computing SHAP values...")
shap_vals, explainer = compute_shap_values(model, prepared["X_test"], prepared["feature_names"])
top = top_shap_features(shap_vals, prepared["feature_names"], top_n=5)
print("  Top 5 features by SHAP importance:")
print(top.to_string(index=False))

print()
print("ALL TESTS PASSED")
