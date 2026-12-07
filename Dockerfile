# =============================================================================
# Dockerfile - Flight Price Prediction FastAPI API
# 
# This Dockerfile builds a containerized FastAPI application that serves the
# best-trained Random Forest model for flight price prediction.
# 
# Usage:
#   docker build -t flight-price-prediction .
#   docker run -p 8000:8000 flight-price-prediction
#
# Author: Autonomous MLOps Agent
# Phase: 7.1 - Containerization
# =============================================================================

# ---- Stage 1: Base Image ----
# Use Python 3.10 slim image for a small, secure base
FROM python:3.10-slim

# ---- Stage 2: Set Environment Variables ----
# Set Python to run in unbuffered mode (logs stream immediately)
ENV PYTHONUNBUFFERED=1
# Set working directory inside container
ENV APP_HOME=/app
# Disable MLflow auto-tracking to avoid conflicts
ENV MLFLOW_TRACKING_URI=

# ---- Stage 3: Create Working Directory ----
RUN mkdir -p ${APP_HOME}
WORKDIR ${APP_HOME}

# ---- Stage 4: Install System Dependencies ----
# Install any system-level dependencies needed by Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# ---- Stage 5: Copy and Install Python Dependencies ----
# First, copy just requirements.txt to leverage Docker cache
COPY requirements.txt .
# Install Python packages (includes pandas, numpy, scikit-learn, xgboost, fastapi, uvicorn, dvc)
# Also install joblib (used for pipeline loading in main.py)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir joblib

# ---- Stage 6: Copy Application Code and Artifacts ----
# Copy the entire application source code (includes src/api/main.py, src/api/templates/)
COPY src/ ./src/
# Copy processed data (preprocessing pipeline)
COPY data/processed/ ./data/processed/

# Note: The model (rf_model.pkl) is embedded in the preprocessing_pipeline.pkl
# or loaded separately from src/models/rf_model.pkl
COPY src/models/rf_model.pkl ./src/models/rf_model.pkl

# ---- Stage 6.1: Verify Templates Directory ----
# The templates directory is already copied via COPY src/ above (src/api/templates/index.html)
# This explicit copy ensures the templates directory is present at the expected path
COPY src/api/templates/ ./src/api/templates/

# ---- Stage 7: Expose Port ----
# The FastAPI app runs on port 8000
EXPOSE 8000

# ---- Stage 8: Health Check ----
# Verify the API is healthy
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# ---- Stage 9: Start the Application ----
# Run the FastAPI app with uvicorn ASGI server
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]