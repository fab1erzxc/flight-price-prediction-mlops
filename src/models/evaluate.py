"""
evaluate.py - Model Comparison and Best Model Evaluation

This module queries the local MLflow experiment to compare all trained models,
identifies the best model (lowest RMSE), generates a feature importance plot
for the best model, and saves it to the reports directory.

Author: Autonomous MLOps Agent
Phase: 5.1 - Best Model Selection and Evaluation
"""

# ---------------------------------------------------------------------------
# Standard library imports
# ---------------------------------------------------------------------------
import os
import pickle
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# File paths
PROCESSED_DATA_PATH = "data/processed/processed_flights.csv"
PIPELINE_PATH = "data/processed/preprocessing_pipeline.pkl"

# MLflow configuration
MLFLOW_TRACKING_URI = "mlruns"  # Local MLflow tracking directory
EXPERIMENT_NAME = "flight_price_prediction"

# Output paths
FIGURES_DIR = "reports/figures"
FEATURE_IMPORTANCE_PLOT = os.path.join(FIGURES_DIR, "feature_importance.png")

# ---------------------------------------------------------------------------
# Step 1: Connect to MLflow and query all runs
# ---------------------------------------------------------------------------
print("=" * 60)
print("MODEL COMPARISON - MLflow Query")
print("=" * 60)

# Set MLflow tracking URI
client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# Get the experiment by name
experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
experiment_id = experiment.experiment_id
print(f"\nExperiment: {EXPERIMENT_NAME}")
print(f"Experiment ID: {experiment_id}")

# Search all runs in the experiment
runs = client.search_runs(
    experiment_ids=[experiment_id],
    order_by=["metrics.test_rmse ASC"],  # Sort by RMSE ascending (best first)
)

print(f"\nTotal runs found: {len(runs)}")
print("\n" + "-" * 60)
print(f"{'Model':<25} {'RMSE':>12} {'MAE':>12} {'R²':>10}")
print("-" * 60)

# Collect all model results
model_results = []
for run in runs:
    model_type = run.data.params.get("model_type", "Unknown")
    
    # Skip runs that don't have the required metrics (e.g., incomplete runs)
    if "test_rmse" not in run.data.metrics:
        print(f"  Skipping run {run.info.run_id}: missing test_rmse metric")
        continue
    
    rmse = run.data.metrics["test_rmse"]
    mae = run.data.metrics["test_mae"]
    r2 = run.data.metrics["test_r2"]
    run_id = run.info.run_id
    
    model_results.append({
        "model": model_type,
        "run_id": run_id,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    })
    
    print(f"{model_type:<25} {rmse:>12,.2f} {mae:>12,.2f} {r2:>10.4f}")

print("-" * 60)

# ---------------------------------------------------------------------------
# Step 2: Identify the best model (lowest RMSE)
# ---------------------------------------------------------------------------
best_result = model_results[0]  # Already sorted by RMSE ascending
best_model_name = best_result["model"]
best_run_id = best_result["run_id"]
best_rmse = best_result["rmse"]

print(f"\nBest Model: {best_model_name}")
print(f"Best Run ID: {best_run_id}")
print(f"Best RMSE: {best_rmse:,.2f}")

# ---------------------------------------------------------------------------
# Step 3: Load the best model
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("LOADING BEST MODEL")
print("=" * 60)

# Map model names to their local file paths (saved during training)
MODEL_PATHS = {
    "LinearRegression": "src/models/lr_model.pkl",
    "RandomForestRegressor": "src/models/rf_model.pkl",
    "XGBRegressor": "src/models/xgb_model.pkl",
    "MLPRegressor": "src/models/mlp_model.pkl",
}

# Load the model from the local file system
model_file = MODEL_PATHS.get(best_model_name)
if model_file is None:
    raise ValueError(f"Unknown model type: {best_model_name}")

with open(model_file, "rb") as f:
    best_model = pickle.load(f)
print(f"Model '{best_model_name}' loaded from: {model_file}")

# ---------------------------------------------------------------------------
# Step 4: Load processed data to get feature names
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("LOADING PROCESSED DATA FOR FEATURE NAMES")
print("=" * 60)

df = pd.read_csv(PROCESSED_DATA_PATH)
TARGET_COL = "price"
feature_cols = [c for c in df.columns if c != TARGET_COL]
X = df[feature_cols].values

print(f"Feature matrix shape: {X.shape}")
print(f"Number of features: {len(feature_cols)}")
print(f"Features: {feature_cols}")

# ---------------------------------------------------------------------------
# Step 5: Extract and compute feature importances
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("EXTRACTING FEATURE IMPORTANCES")
print("=" * 60)

# Extract feature importances based on model type
if hasattr(best_model, "feature_importances_"):
    # Tree-based models (Random Forest, XGBoost)
    importances = best_model.feature_importances_
    print(f"Using feature_importances_ attribute (model type: {best_model_name})")
elif hasattr(best_model, "coef_"):
    # Linear models (Linear Regression, MLP)
    importances = np.abs(best_model.coef_)
    print(f"Using absolute coef_ attribute (model type: {best_model_name})")
else:
    raise AttributeError(f"Cannot extract feature importances from {best_model_name}")

# Create a DataFrame for sorting and visualization
feature_importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": importances
}).sort_values("importance", ascending=True)

# Display top 10 most important features
print(f"\nTop 10 Most Important Features:")
print("-" * 40)
top_n = min(10, len(feature_importance_df))
for idx, row in feature_importance_df.tail(top_n).iterrows():
    print(f"  {row['feature']:<25} {row['importance']:.4f}")

# ---------------------------------------------------------------------------
# Step 6: Generate Feature Importance Plot
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("GENERATING FEATURE IMPORTANCE PLOT")
print("=" * 60)

# Ensure figures directory exists
os.makedirs(FIGURES_DIR, exist_ok=True)

# Create the figure
fig, ax = plt.subplots(figsize=(10, max(8, len(feature_cols) * 0.35)))

# Sort features by importance (ascending for horizontal bar chart)
sorted_df = feature_importance_df.sort_values("importance", ascending=True)

# Create horizontal bar chart with a gradient color scheme
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_df)))
bars = ax.barh(
    range(len(sorted_df)),
    sorted_df["importance"].values,
    color=colors,
    edgecolor="black",
    linewidth=0.5,
    alpha=0.85
)

# Customize the plot
ax.set_yticks(range(len(sorted_df)))
ax.set_yticklabels(sorted_df["feature"].values, fontsize=9)
ax.set_xlabel("Feature Importance (Weight)", fontsize=11, fontweight="bold")
ax.set_title(
    f"Feature Importance - Best Model: {best_model_name}\n(RMSE: {best_rmse:,.2f})",
    fontsize=13,
    fontweight="bold",
    pad=15
)
ax.invert_yaxis()  # Highest importance at top
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.4f}"))

# Add grid for readability
ax.grid(axis="x", alpha=0.3, linestyle="--")
ax.set_axisbelow(True)

# Add value labels on bars
for i, (bar, val) in enumerate(zip(bars, sorted_df["importance"].values)):
    if val > sorted_df["importance"].median():  # Only label significant features
        ax.text(
            val + sorted_df["importance"].median() * 0.1,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=7,
            fontweight="bold"
        )

# Tight layout to prevent label cutoff
plt.tight_layout()

# Save the figure
plt.savefig(FEATURE_IMPORTANCE_PLOT, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Feature importance plot saved to: {FEATURE_IMPORTANCE_PLOT}")

# ---------------------------------------------------------------------------
# Step 7: Final Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("TASK 5.1 COMPLETE: Model Comparison Summary")
print("=" * 60)
print(f"\n{'Model':<25} {'RMSE':>12} {'MAE':>12} {'R²':>10}")
print("-" * 60)
for result in model_results:
    winner = " <-- BEST" if result["model"] == best_model_name else ""
    print(f"{result['model']:<25} {result['rmse']:>12,.2f} {result['mae']:>12,.2f} {result['r2']:>10.4f}{winner}")
print("-" * 60)
print(f"\nWinner: {best_model_name} (RMSE: {best_rmse:,.2f})")
print(f"Feature importance plot: {FEATURE_IMPORTANCE_PLOT}")
print("=" * 60)