"""
train_mlp.py - Multi-Layer Perceptron (MLP) Neural Network Training

This module trains an MLPRegressor neural network on the preprocessed flight price
dataset, evaluates it on a test set, and logs all parameters, metrics, and
the model artifact to MLflow for experiment tracking.

Author: Autonomous MLOps Agent
Phase: 4.4 - MLP (Neural Network)
"""

# ---------------------------------------------------------------------------
# Standard library imports
# ---------------------------------------------------------------------------
import os
import pickle
import warnings

# Suppress sklearn/MLflow deprecation warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import mlflow
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# File paths
PROCESSED_DATA_PATH = "data/processed/processed_flights.csv"
PIPELINE_PATH = "data/processed/preprocessing_pipeline.pkl"

# MLflow configuration
MLFLOW_TRACKING_URI = "mlruns"  # Local MLflow tracking directory
EXPERIMENT_NAME = "flight_price_prediction"
RUN_NAME = "mlp_neural_network"

# Training hyperparameters
TEST_SIZE = 0.2
RANDOM_STATE = 42

# MLP hyperparameters
# hidden_layer_sizes: Architecture of the neural network
# (100, 50) means: input -> 100 neurons -> 50 neurons -> output
HIDDEN_LAYER_SIZES = (100, 50)
MAX_ITER = 500          # Maximum number of iterations
BATCH_SIZE = 64         # Mini-batch size for stochastic optimization
LEARNING_RATE = 0.001   # Adaptive learning rate (adam optimizer)
LEARNING_RATE_INIT = 0.001
ALPHA = 0.0001          # L2 regularization parameter (weight decay)
EARLY_STOPPING = True
VALIDATION_FRACTION = 0.1  # 10% of training data for validation
BETA_1 = 0.9            # Exponential decay for first moment estimates
BETA_2 = 0.999          # Exponential decay for second moment estimates
EPSILON = 1e-8          # Numerical constant for adam optimizer
N_ITER_NO_CHANGE = 15   # Maximum number of iterations with no improvement
VERBOSE = True          # Print training progress

# ---------------------------------------------------------------------------
# Set MLflow experiment
# ---------------------------------------------------------------------------
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# ---------------------------------------------------------------------------
# Step 1: Load the preprocessed dataset
# ---------------------------------------------------------------------------
print("=" * 60)
print("LOADING PROCESSED DATA")
print("=" * 60)
df = pd.read_csv(PROCESSED_DATA_PATH)
print(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")

# ---------------------------------------------------------------------------
# Step 2: Separate features (X) and target (y)
# ---------------------------------------------------------------------------
# The target column is 'price' - the last column in the processed DataFrame
TARGET_COL = "price"
feature_cols = [c for c in df.columns if c != TARGET_COL]
X = df[feature_cols].values
y = df[TARGET_COL].values

print(f"\nFeature matrix (X): {X.shape}")
print(f"Target vector (y): {y.shape}")
print(f"Target statistics:")
print(f"  - Mean:  {y.mean():,.2f}")
print(f"  - Std:   {y.std():,.2f}")
print(f"  - Min:   {y.min():,.2f}")
print(f"  - Max:   {y.max():,.2f}")

# ---------------------------------------------------------------------------
# Step 3: Split data into training and testing sets
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"\nTrain set: {X_train.shape[0]} samples")
print(f"Test set:  {X_test.shape[0]} samples")

# ---------------------------------------------------------------------------
# Step 4: Feature scaling (critical for neural networks)
# ---------------------------------------------------------------------------
# Neural networks are sensitive to feature scales. StandardScaler ensures
# all features have zero mean and unit variance, which helps the optimizer
# converge faster and more reliably.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling applied (StandardScaler).")
print("  - fit_transform on training set")
print("  - transform on test set (to prevent data leakage)")

# ---------------------------------------------------------------------------
# Step 5: Train MLP (Multi-Layer Perceptron) model
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("TRAINING MLP NEURAL NETWORK MODEL")
print("=" * 60)

# Initialize the MLP Regressor with carefully chosen hyperparameters
mlp_model = MLPRegressor(
    # Architecture: input layer -> 100 hidden neurons -> 50 hidden neurons -> output
    hidden_layer_sizes=HIDDEN_LAYER_SIZES,
    
    # Activation function for hidden layers
    activation='relu',  # Rectified Linear Unit - commonly used, avoids vanishing gradient
    
    # Optimization algorithm: adam - adaptive moment estimation
    solver='adam',
    
    # Initial learning rate (used by adam solver internally)
    learning_rate_init=LEARNING_RATE_INIT,
    
    # Maximum number of iterations (epochs)
    max_iter=MAX_ITER,
    
    # Mini-batch size for stochastic optimization
    batch_size=BATCH_SIZE,
    
    # Optimization parameters for adam solver
    beta_1=BETA_1,
    beta_2=BETA_2,
    epsilon=EPSILON,
    
    # L2 regularization (weight decay) to prevent overfitting
    alpha=ALPHA,
    
    # Early stopping: stop if validation loss doesn't improve for N_ITER_NO_CHANGE iterations
    early_stopping=EARLY_STOPPING,
    validation_fraction=VALIDATION_FRACTION,
    n_iter_no_change=N_ITER_NO_CHANGE,
    
    # Random seed for reproducibility
    random_state=RANDOM_STATE,
    
    # Verbose mode: print training progress
    verbose=VERBOSE,
    
    # Maximum number of iterations without improvement before stopping (for early stopping)
    tol=1e-4,
)

# Fit the model on training data
print(f"\nTraining MLP with architecture: {HIDDEN_LAYER_SIZES}")
print(f"  - Activation: {mlp_model.activation}")
print(f"  - Solver: {mlp_model.solver}")
print(f"  - Max iterations: {mlp_model.max_iter}")
print(f"  - Alpha (L2 reg): {mlp_model.alpha}")
print(f"  - Early stopping: {mlp_model.early_stopping}")

mlp_model.fit(X_train_scaled, y_train)
print(f"\nModel trained successfully.")
print(f"  - Number of iterations run: {mlp_model.n_iter_}")
print(f"  - Loss (final): {mlp_model.loss_:.6f}")
print(f"  - N features input: {mlp_model.n_features_in_}")
print(f"  - Hidden layer sizes: {mlp_model.hidden_layer_sizes}")

# ---------------------------------------------------------------------------
# Step 6: Evaluate the model
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("EVALUATING MODEL")
print("=" * 60)

# Make predictions on test set
y_pred = mlp_model.predict(X_test_scaled)

# Compute evaluation metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

# Also compute R² score
from sklearn.metrics import r2_score
r2 = r2_score(y_test, y_pred)

print(f"\nTest Set Metrics:")
print(f"  - RMSE: {rmse:,.2f}")
print(f"  - MAE:  {mae:,.2f}")
print(f"  - R²:   {r2:.4f}")

# ---------------------------------------------------------------------------
# Step 7: Log to MLflow
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("LOGGING TO MLFLOW")
print("=" * 60)

# Store the run ID before the context manager exits
run_id = None
with mlflow.start_run(run_name=RUN_NAME) as run:
    # Log hyperparameters
    mlflow.log_param("model_type", "MLPRegressor")
    mlflow.log_param("test_size", TEST_SIZE)
    mlflow.log_param("random_state", RANDOM_STATE)
    mlflow.log_param("n_features", X_train_scaled.shape[1])
    mlflow.log_param("n_train_samples", X_train_scaled.shape[0])
    mlflow.log_param("n_test_samples", X_test_scaled.shape[0])
    
    # MLP-specific hyperparameters
    mlflow.log_param("hidden_layer_sizes", str(HIDDEN_LAYER_SIZES))
    mlflow.log_param("activation", mlp_model.activation)
    mlflow.log_param("solver", mlp_model.solver)
    mlflow.log_param("max_iter", mlp_model.max_iter)
    mlflow.log_param("batch_size", mlp_model.batch_size)
    mlflow.log_param("learning_rate_init", mlp_model.learning_rate_init)
    mlflow.log_param("alpha", mlp_model.alpha)
    mlflow.log_param("early_stopping", mlp_model.early_stopping)
    mlflow.log_param("validation_fraction", mlp_model.validation_fraction)
    mlflow.log_param("beta_1", mlp_model.beta_1)
    mlflow.log_param("beta_2", mlp_model.beta_2)
    mlflow.log_param("epsilon", mlp_model.epsilon)
    mlflow.log_param("n_iter_no_change", mlp_model.n_iter_no_change)
    mlflow.log_param("n_iter_", mlp_model.n_iter_)
    mlflow.log_param("loss_final", mlp_model.loss_)

    # Log metrics
    mlflow.log_metric("test_rmse", rmse)
    mlflow.log_metric("test_mae", mae)
    mlflow.log_metric("test_r2", r2)

    # Log the model as a pickle file
    model_artifact_path = "mlp_model.pkl"
    with open(model_artifact_path, "wb") as f:
        pickle.dump(mlp_model, f)
    mlflow.log_artifact(model_artifact_path, artifact_path="models")

    # Clean up temporary artifact file
    os.remove(model_artifact_path)

    # Capture the run ID while the run is still active
    run_id = run.info.run_id

    print(f"Model logged to MLflow experiment: {EXPERIMENT_NAME}")
    print(f"Run ID: {run_id}")

# ---------------------------------------------------------------------------
# Step 8: Save the model locally as well
# ---------------------------------------------------------------------------
MODEL_SAVE_PATH = "src/models/mlp_model.pkl"
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
with open(MODEL_SAVE_PATH, "wb") as f:
    pickle.dump(mlp_model, f)
print(f"\nModel saved locally to: {MODEL_SAVE_PATH}")

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("TASK 4.4 COMPLETE: MLP Neural Network")
print("=" * 60)
print(f"RMSE: {rmse:,.2f}")
print(f"MAE:  {mae:,.2f}")
print(f"R²:   {r2:.4f}")
print(f"MLflow Run ID: {run_id}")
print("=" * 60)