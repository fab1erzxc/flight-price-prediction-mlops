"""
build_features.py - Data Preprocessing Pipeline

This module loads the raw sample dataset, applies a sklearn Pipeline for
preprocessing (missing value imputation, numerical scaling, categorical
one-hot encoding), and saves the processed DataFrame and the fitted
preprocessing pipeline for downstream model training.

Author: Autonomous MLOps Agent
"""

import os
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_RAW_PATH = "data/raw/flights_sample.csv"
DATA_PROCESSED_PATH = "data/processed/processed_flights.csv"
PIPELINE_SAVE_PATH = "data/processed/preprocessing_pipeline.pkl"

# Columns to exclude from features (IDs, target, etc.)
ID_COLS = ["Unnamed: 0", "flight"]
TARGET_COL = "price"

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print(f"Loading raw data from {DATA_RAW_PATH}...")
df = pd.read_csv(DATA_RAW_PATH)
print(f"Loaded {len(df)} rows x {df.shape[1]} columns.")
print(f"Columns: {list(df.columns)}")

# ---------------------------------------------------------------------------
# Separate target from features
# ---------------------------------------------------------------------------
# Drop ID columns and target for feature matrix
feature_cols = [c for c in df.columns if c not in ID_COLS + [TARGET_COL]]
X = df[feature_cols].copy()
y = df[TARGET_COL].copy()

# Identify numerical and categorical columns
numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

print(f"\nNumerical columns ({len(numerical_cols)}): {numerical_cols}")
print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")

# ---------------------------------------------------------------------------
# Build preprocessing ColumnTransformer
# ---------------------------------------------------------------------------

# Numerical pipeline: impute missing values + scale
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Categorical pipeline: impute missing values + one-hot encode
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

# Combine into full preprocessing pipeline using ColumnTransformer
full_pipeline = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_cols),
        ("cat", categorical_transformer, categorical_cols),
    ],
    remainder="drop",  # Drop any remaining columns not specified
)

print(f"\nPreprocessing pipeline built:")
print(f"  - Numerical columns: {numerical_cols}")
print(f"  - Categorical columns: {categorical_cols}")

# ---------------------------------------------------------------------------
# Fit pipeline and transform data
# ---------------------------------------------------------------------------
print("\nFitting pipeline and transforming data...")
X_transformed = full_pipeline.fit_transform(X)

# Get feature names after one-hot encoding
ohe = full_pipeline.named_transformers_["cat"].named_steps["onehot"]
cat_feature_names = ohe.get_feature_names_out(categorical_cols).tolist()
all_feature_names = numerical_cols + cat_feature_names

# Convert to DataFrame with proper column names
X_processed = pd.DataFrame(X_transformed, columns=all_feature_names, index=X.index)

# Combine with target
df_processed = pd.concat([X_processed, y], axis=1)

print(f"Processed shape: {df_processed.shape}")
print(f"Processed columns: {list(df_processed.columns)}")

# ---------------------------------------------------------------------------
# Save processed data
# ---------------------------------------------------------------------------
print(f"\nSaving processed data to {DATA_PROCESSED_PATH}...")
df_processed.to_csv(DATA_PROCESSED_PATH, index=False)
print(f"Saved {len(df_processed)} rows x {df_processed.shape[1]} columns.")

# ---------------------------------------------------------------------------
# Save preprocessing pipeline for later use
# ---------------------------------------------------------------------------
print(f"Saving preprocessing pipeline to {PIPELINE_SAVE_PATH}...")
joblib.dump(full_pipeline, PIPELINE_SAVE_PATH)
print("Pipeline saved successfully.")

# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("PREPROCESSING SUMMARY")
print("=" * 60)
print(f"Input rows:  {len(df)}")
print(f"Output features (after encoding): {len(all_feature_names)}")
print(f"Numerical features (scaled): {len(numerical_cols)}")
print(f"Categorical features (one-hot): {len(cat_feature_names)}")
print(f"Target column: {TARGET_COL}")
print(f"Output path: {DATA_PROCESSED_PATH}")
print(f"Pipeline path: {PIPELINE_SAVE_PATH}")
print("=" * 60)
print("\nTask 3.1 complete: Preprocessing pipeline built and saved.")