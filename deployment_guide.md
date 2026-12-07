# Flight Price Prediction - Deployment Guide

> **Author:** Макар Деркач (Makar Derkach)  
> **Course:** AINE 204 - Artificial Intelligence Tools  
> **Institution:** Final International University  
> **Last Updated:** 2026-05-03  

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Full Retraining Pipeline (on flights.csv 300k rows)](#2-full-retraining-pipeline)
3. [Running Locally via Uvicorn](#3-running-locally-via-uvicorn)
4. [Docker Build & Run](#4-docker-build--run)
5. [Testing the Web UI](#5-testing-the-web-ui)
6. [Troubleshooting](#6-troubleshooting)
7. [Project File Structure](#7-project-file-structure)

---

## 1. Prerequisites

Before proceeding, ensure the following software is installed on your Windows machine:

### 1.1 Miniconda (Python Environment Manager)

1. Download Miniconda from [https://docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html)
2. Run the installer and follow the setup wizard
3. Verify installation by opening **PowerShell** and running:
   ```powershell
   conda --version
   ```
   Expected output: `conda <version_number>`

### 1.2 Git (Version Control)

1. Download Git for Windows from [https://git-scm.com/download/win](https://git-scm.com/download/win)
2. Run the installer (keep default settings)
3. Verify installation:
   ```powershell
   git --version
   ```
   Expected output: `git version <version_number>`

### 1.3 Docker Desktop (Containerization)

1. Download Docker Desktop from [https://www.docker.com/products/docker-desktop/](https://www.docker.com/products/docker-desktop/)
2. Run the installer and follow the setup wizard
3. **Important:** After installation, restart your computer
4. Launch Docker Desktop and wait for the whale icon in the system tray to show "Docker Desktop is running"
5. Verify installation:
   ```powershell
   docker --version
   docker-compose --version
   ```

### 1.4 Clone the Repository

If you haven't already, clone or copy this project to your local machine:

```powershell
cd <path-to-repo>
```

---

## 2. Full Retraining Pipeline

This section walks through the complete process of setting up the environment, retraining all models on the **full 300,153-row** `flights.csv` dataset, and building the final artifacts.

> **⚠️ Note:** The development phase used a 5,000-row sample (`flights_sample.csv`) to save VRAM and speed up iteration. For the final production model, we will use the **full dataset**.

### 2.1 Step 1: Create Conda Environment

Open PowerShell and run:

```powershell
# Navigate to project directory
cd <path-to-repo>

# Create the conda environment (Python 3.10)
conda create -n flight_mlops python=3.10 -y

# Activate the environment
conda activate flight_mlops
```

### 2.2 Step 2: Install Python Dependencies

```powershell
# Upgrade pip first
python -m pip install --upgrade pip

# Install all required packages
pip install pandas numpy scikit-learn xgboost mlflow fastapi uvicorn dvc joblib

# Verify installation
pip list | Select-String "pandas|numpy|scikit-learn|xgboost|mlflow|fastapi|uvicorn|dvc"
```

### 2.3 Step 3: Initialize DVC (Data Version Control)

```powershell
# Initialize DVC in the project
dvc init

# If DVC remote storage is configured (e.g., AWS S3, Google Drive), authenticate and configure:
# dvc remote add myremote s3://my-bucket/path
# dvc remote modify myremote aws_access_key_id YOUR_ACCESS_KEY
# dvc remote modify myremote aws_secret_access_key YOUR_SECRET_KEY

# Commit DVC configuration to Git
git add .dvc .dvcignore
git commit -m "Initialize DVC configuration"
```

### 2.4 Step 4: Data Ingestion (Full Dataset)

The current `src/data/make_dataset.py` samples 5,000 rows for development. To use the **full 300,153 rows**, modify the script:

**File:** `src/data/make_dataset.py`

Change this line:
```python
sampled_df = df.sample(n=5000, random_state=42)
```

To:
```python
sampled_df = df  # Use all 300,153 rows
```

Then run:
```powershell
python src/data/make_dataset.py
```

This will copy `flights.csv` to `data/raw/flights.csv`.

**Track with DVC:**
```powershell
dvc add data/raw/flights.csv
dvc remote add storage gdrive<your_google_drive_id>  # Optional: configure your remote
dvc push data/raw/flights.csv storage
git add data/raw/flights.csv.dvc .gitignore
git commit -m "Add raw flight data to DVC"
```

### 2.5 Step 5: Exploratory Data Analysis (EDA)

Run the EDA script to generate visualizations:

```powershell
python src/features/eda.py
```

**Output:** Visualizations saved to `reports/figures/`:
- `price_distribution.png` — Price histogram and KDE
- `price_by_airline.png` — Price distribution by airline
- `price_vs_days_left.png` — Price vs. days before departure scatter plot

### 2.6 Step 6: Feature Engineering (Preprocessing Pipeline)

Build the ColumnTransformer pipeline:

```powershell
python src/features/build_features.py
```

**Output:**
- `data/processed/processed_flights.csv` — Preprocessed dataset (37 features + price target)
- `data/processed/preprocessing_pipeline.pkl` — Saved ColumnTransformer pipeline

**Track with DVC:**
```powershell
dvc add data/processed/processed_flights.csv
dvc add data/processed/preprocessing_pipeline.pkl
dvc push data/processed/processed_flights.csv storage
dvc push data/processed/preprocessing_pipeline.pkl storage
git add data/processed/*.csv.dvc data/processed/*.pkl.dvc
git commit -m "Add processed data and pipeline to DVC"
```

### 2.7 Step 7: Train All Models

Run each training script sequentially. Each script logs metrics and model artifacts to **MLflow** (stored in `mlruns/` directory).

#### 7.1 Linear Regression Baseline

```powershell
python src/models/train_lr.py
```
- **Model:** `RandomForestRegressor` → `LinearRegression`
- **Artifact:** `src/models/lr_model.pkl`
- **Expected Metrics:** RMSE ~6,958, MAE ~4,773, R² ~0.907

#### 7.2 Random Forest (Best Model)

```powershell
python src/models/train_rf.py
```
- **Model:** `RandomForestRegressor(n_estimators=100, max_depth=20)`
- **Artifact:** `src/models/rf_model.pkl`
- **Expected Metrics:** RMSE ~4,963, MAE ~2,737, R² ~0.953

#### 7.3 XGBoost

```powershell
python src/models/train_xgb.py
```
- **Model:** `XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1)`
- **Artifact:** `src/models/xgb_model.pkl`
- **Expected Metrics:** RMSE ~5,007, MAE ~2,887, R² ~0.952

#### 7.4 Neural Network (MLP)

```powershell
python src/models/train_mlp.py
```
- **Model:** `MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500)`
- **Artifact:** `src/models/mlp_model.pkl`
- **Expected Metrics:** RMSE ~5,753, MAE ~3,558, R² ~0.936

### 2.8 Step 8: Model Evaluation & Best Model Selection

Run the evaluation script to compare all models via MLflow and select the best:

```powershell
python src/models/evaluate.py
```

**Output:**
- `reports/figures/feature_importance.png` — Feature importance plot for the best model
- Console output: Model comparison table with RMSE, MAE, R² for all models

The best model (lowest RMSE) is automatically selected and saved to `src/models/best_model.pkl`.

### 2.9 Step 9: Git Commit All Artifacts

```powershell
# Stage all changes
git add src/ data/ reports/ mlruns/

# Commit
git commit -m "Complete model training and evaluation pipeline"

# Push to GitHub (if remote configured)
git push origin main
```

---

## 3. Running Locally via Uvicorn

This section explains how to run the FastAPI server locally for development and testing.

### 3.1 Activate the Conda Environment

```powershell
conda activate flight_mlops
```

### 3.2 Start the FastAPI Server

```powershell
# Start with auto-reload for development
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Or without reload for production
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

**Expected Console Output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete.
```

### 3.3 Verify the Server is Running

Open a **new PowerShell window** and test the endpoints:

#### Health Check

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health" | ConvertTo-Json
```

**Expected Response:**
```json
{
  "status": "healthy",
  "model": "RandomForestRegressor",
  "version": "1.0.0"
}
```

#### Prediction Endpoint

```powershell
$body = @{
    airline = "IndiGo"
    flight = "6E-736"
    source_city = "Delhi"
    departure_time = "Early morning"
    stops = "0"
    arrival_time = "Morning"
    destination_city = "Bangalore"
    class = "Economy"
    duration = 3.0
    days_left = 30
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method POST -Body $body -ContentType "application/json" | ConvertTo-Json
```

**Expected Response:**
```json
{
  "predicted_price": 3777.57,
  "airline": "IndiGo",
  "source_city": "Delhi",
  "destination_city": "Bangalore",
  "class": "Economy",
  "stops": "0",
  "days_left": 30
}
```

### 3.4 Access the Web UI

Open your browser and navigate to:

```
http://localhost:8000
```

You should see the dark-themed Flight Price Predictor interface with a form containing all 10 input fields.

### 3.5 Stop the Server

In the PowerShell window running uvicorn, press **Ctrl+C** to stop the server.

To deactivate the conda environment:
```powershell
conda deactivate
```

---

## 4. Docker Build & Run

This section explains how to build and run the project as a Docker container for production deployment.

### 4.1 Build the Docker Image

Open PowerShell in the project root directory:

```powershell
cd <path-to-repo>

# Build the Docker image
docker build -t flight-price-prediction .
```

**Build Output (abbreviated):**
```
[+] Building 701.8s (14/14) FINISHED
 => [internal] load build definition from Dockerfile
 => => transferring dockerfile: 2.5kB
 => [1/9] FROM python:3.10-slim
 => CACHED [2/9] Step 2/9 : ENV PYTHONUNBUFFERED=1
 => [3/9] RUN mkdir -p /app
 => [4/9] RUN apt-get update && apt-get install -y gcc g++
 => [5/9] COPY requirements.txt .
 => [6/9] RUN pip install --no-cache-dir -r requirements.txt
 => [7/9] COPY src/ ./src/
 => [8/9] COPY data/processed/ ./data/processed/
 => [9/9] COPY src/models/rf_model.pkl ./src/models/rf_model.pkl
 => exporting to image
 => naming to docker.io/library/flight-price-prediction
```

**Image Size:** ~1.4 GB

### 4.2 Run the Container

```powershell
# Run the container in detached mode, mapping port 8000
docker run -d -p 8000:8000 --name flight-api flight-price-prediction
```

**Expected Output:** Container ID hash (e.g., `a1b2c3d4e5f6...`)

### 4.3 Verify the Container is Running

```powershell
# Check running containers
docker ps

# Check logs
docker logs flight-api
```

**Expected `docker ps` output:**
```
CONTAINER ID   IMAGE                      PORTS                    NAMES
a1b2c3d4e5f6   flight-price-prediction    0.0.0.0:8000->8000/tcp   flight-api
```

### 4.4 Test the Containerized API

#### Health Check

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health" | ConvertTo-Json
```

#### Prediction

```powershell
$body = @{
    airline = "IndiGo"
    flight = "6E-736"
    source_city = "Delhi"
    departure_time = "Early morning"
    stops = "0"
    arrival_time = "Morning"
    destination_city = "Bangalore"
    class = "Economy"
    duration = 3.0
    days_left = 30
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method POST -Body $body -ContentType "application/json" | ConvertTo-Json
```

### 4.5 Access the Web UI in Docker

Open your browser and navigate to:

```
http://localhost:8000
```

The dark-themed Flight Price Predictor web interface should load with all 10 input fields.

### 4.6 Stop and Remove the Container

```powershell
# Stop the container
docker stop flight-api

# Remove the container
docker rm flight-api
```

### 4.7 Rebuild After Changes

If you make changes to the code or models, rebuild the Docker image:

```powershell
# Stop and remove existing container
docker stop flight-api 2>$null; docker rm flight-api 2>$null

# Rebuild the image (force rebuild with --no-cache if needed)
docker build --no-cache -t flight-price-prediction .

# Run again
docker run -d -p 8000:8000 --name flight-api flight-price-prediction
```

---

## 5. Testing the Web UI

### 5.1 Opening the Interface

1. Ensure the server is running (via uvicorn or Docker)
2. Open your browser (Chrome, Edge, Firefox)
3. Navigate to: **http://localhost:8000**

### 5.2 Filling the Form

The web UI displays a dark-themed form with the following fields:

| Field | Type | Options | Description |
|-------|------|---------|-------------|
| **Airline** | Dropdown | IndiGo, Air India, Jet Airways, SpiceJet, GoAir, Vistara | Select your airline |
| **Flight** | Text Input | e.g., `6E-736` | Enter flight number |
| **Source City** | Dropdown | Delhi, Mumbai, Kolkata, Chennai | Select departure city |
| **Departure Time** | Dropdown | Early morning, Morning, Afternoon, Evening, Night | Select departure time slot |
| **Stops** | Dropdown | 0, 1, 2, 3 | Number of stops |
| **Arrival Time** | Dropdown | Morning, Afternoon, Evening, Night | Select arrival time slot |
| **Destination City** | Dropdown | Bangalore, Hyderabad, Delhi, Mumbai | Select destination city |
| **Class** | Dropdown | Economy, Business | Travel class |
| **Duration (hours)** | Number Input | e.g., `3.0` | Flight duration |
| **Days Left** | Number Input | e.g., `30` | Days before departure |

### 5.3 Example Test Case

Fill the form with these values:

- **Airline:** IndiGo
- **Flight:** 6E-736
- **Source City:** Delhi
- **Departure Time:** Early morning
- **Stops:** 0
- **Arrival Time:** Morning
- **Destination City:** Bangalore
- **Class:** Economy
- **Duration:** 3.0
- **Days Left:** 30

Click **Predict Price**.

**Expected Result Card:**
```
Predicted Price: ₹3,777.57

Flight Details:
  Airline: IndiGo
  Route: Delhi → Bangalore
  Class: Economy
  Stops: 0
  Duration: 3.0 hours
  Days Left: 30
```

### 5.4 Error Handling

If you see an error card:

- **"Prediction failed: ..."** — Check that all fields are filled correctly
- **"Server is not running"** — Ensure uvicorn or Docker is running on port 8000
- **Network error** — Verify the URL is `http://localhost:8000`

---

## 6. Troubleshooting

### 6.1 sklearn Pickle Compatibility Issues

**Problem:** `AttributeError: module sklearn.utils._msgpack not available` or pickle loading errors.

**Solution:** Ensure scikit-learn version 1.7.2 (compatible with pickle serialization):

```powershell
conda activate flight_mlops
pip install scikit-learn==1.7.2
```

Then retrain the model:
```powershell
python src/models/train_rf.py
```

### 6.2 DVC Authentication Errors

**Problem:** `ERROR: remote storage not configured` when running `dvc push`.

**Solution:** Configure a DVC remote (choose one):

**Option A: Google Drive**
```powershell
dvc remote add storage gdrive<your_drive_id>
dvc remote modify storage gdrive_user_credentials true
```

**Option B: AWS S3**
```powershell
dvc remote add storage s3://your-bucket/path
dvc remote modify storage aws_access_key_id YOUR_KEY
dvc remote modify storage aws_secret_access_key YOUR_SECRET
```

**Option C: Local filesystem**
```powershell
dvc remote add storage /path/to/remote/storage
```

Then initialize and push:
```powershell
dvc init
dvc push data/raw/flights.csv storage
dvc push data/processed/processed_flights.csv storage
```

### 6.3 Docker Build Fails

**Problem:** `Dockerfile:23: unexpected end of file` or syntax errors.

**Solution:** Ensure the Dockerfile uses Unix-style line endings:
```powershell
# Check line endings
git config --global core.autocrlf input

# Re-edit the Dockerfile with LF line endings
```

**Problem:** `pip install` fails with compilation errors.

**Solution:** Ensure Build Tools for Visual Studio 2022 are installed (required for compiling C extensions):
```powershell
# Download from https://visualstudio.microsoft.com/visual-cpp-build-tools/
# Check "Desktop development with C++" workload
```

### 6.4 Port 8000 Already in Use

**Problem:** `OSError: [WinError 10048] Only one usage of each socket address is permitted`.

**Solution:** Find and kill the process using port 8000:
```powershell
# Find the process
netstat -ano | findstr :8000

# Kill the process (replace PID with the actual process ID)
taskkill /PID <PID> /F
```

Or use a different port:
```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8001
docker run -d -p 8001:8000 --name flight-api flight-price-prediction
```

### 6.5 Conda Environment Issues

**Problem:** `conda: command not found` or environment activation fails.

**Solution:**
```powershell
# Check if conda is in PATH
conda --version

# If not found, add to PATH manually:
# %USERPROFILE%\miniconda3\Scripts;%USERPROFILE%\miniconda3\Library\bin

# If environment is corrupted, recreate it:
conda env remove -n flight_mlops -y
conda create -n flight_mlops python=3.10 -y
conda activate flight_mlops
pip install -r requirements.txt
```

### 6.6 MLflow Tracking Issues

**Problem:** MLflow metrics not appearing in the UI.

**Solution:**
```powershell
# Check MLflow experiment directory exists
ls mlruns/

# Start MLflow UI to view results
mlflow ui

# Open browser to http://localhost:5000
```

### 6.7 Large Dataset Memory Issues

**Problem:** `MemoryError` when processing the full 300k rows.

**Solution:**
1. Reduce batch processing in `build_features.py`
2. Use a machine with more RAM (recommended: 16GB+)
3. Process data in chunks:
   ```python
   # In build_features.py, add chunking
   chunk_size = 50000
   chunks = pd.read_csv('data/raw/flights.csv', chunksize=chunk_size)
   ```

---

## 7. Project File Structure

```
ClineFinalProject/
├── .clinerules                    # Custom instructions for the AI agent
├── .dockerignore                  # Files to exclude from Docker build
├── .dvcignore                     # DVC ignore file
├── .gitignore                     # Git ignore file
├── Dockerfile                     # Multi-stage Docker build definition
├── flights.csv                    # Raw dataset (300,153 rows × 12 columns) — tracked by DVC
├── predict_test.json              # Sample prediction request for testing
├── requirements.txt               # Python dependencies
├── deployment_guide.md            # This deployment guide
├── ToDo.md                        # Task tracker with execution logs
│
├── data/
│   ├── processed/                 # Preprocessed artifacts
│   │   ├── processed_flights.csv  # 37 features + price target — tracked by DVC
│   │   └── preprocessing_pipeline.pkl  # ColumnTransformer pipeline
│   └── raw/
│       └── flights.csv            # Raw dataset — tracked by DVC
│
├── reports/
│   ├── Final_Report.md            # Comprehensive project report
│   └── figures/
│       ├── price_distribution.png
│       ├── price_by_airline.png
│       ├── price_vs_days_left.png
│       └── feature_importance.png
│
├── mlruns/                        # MLflow experiment tracking data
│
├── src/
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                # FastAPI application (GET /, POST /predict, GET /health)
│   │   └── templates/
│   │       └── index.html         # Dark-themed web UI
│   ├── data/
│   │   └── make_dataset.py        # Data ingestion script
│   ├── features/
│   │   ├── build_features.py      # Feature engineering (ColumnTransformer)
│   │   └── eda.py                 # Exploratory Data Analysis
│   └── models/
│       ├── train_lr.py            # Linear Regression training
│       ├── train_rf.py            # Random Forest training (best model)
│       ├── train_xgb.py           # XGBoost training
│       ├── train_mlp.py           # Neural Network training
│       ├── evaluate.py            # Model comparison and best model selection
│       ├── lr_model.pkl           # Linear Regression model artifact
│       ├── rf_model.pkl           # Random Forest model artifact
│       ├── xgb_model.pkl          # XGBoost model artifact
│       └── mlp_model.pkl          # MLP model artifact
```

---

## Quick Start Commands

For a fast start, copy and paste these commands:

### Option A: Local Uvicorn (Fastest for Development)

```powershell
cd <path-to-repo>
conda activate flight_mlops
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open **http://localhost:8000** in your browser.

### Option B: Docker (Production-Ready)

```powershell
cd <path-to-repo>
docker build -t flight-price-prediction .
docker run -d -p 8000:8000 --name flight-api flight-price-prediction
```

Then open **http://localhost:8000** in your browser.

### Option C: Full Retraining on 300k Rows

```powershell
cd <path-to-repo>
conda create -n flight_mlops python=3.10 -y
conda activate flight_mlops
pip install pandas numpy scikit-learn==1.7.2 xgboost mlflow fastapi uvicorn dvc joblib
dvc init
python src/data/make_dataset.py
python src/features/eda.py
python src/features/build_features.py
python src/models/train_lr.py
python src/models/train_rf.py
python src/models/train_xgb.py
python src/models/train_mlp.py
python src/models/evaluate.py
dvc add data/raw/flights.csv data/processed/processed_flights.csv data/processed/preprocessing_pipeline.pkl
dvc push
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Grading Professor Checklist

For grading purposes, verify the following:

- [ ] **Conda environment** `flight_mlops` is created and activated
- [ ] **All models** are trained (LR, RF, XGBoost, MLP)
- [ ] **MLflow experiment** `flight_price_prediction` shows 4 runs with logged metrics
- [ ] **Best model** (RandomForest, R²=0.9527) is selected by `evaluate.py`
- [ ] **FastAPI server** responds to `GET /health` with `{"status":"healthy"}`
- [ ] **Prediction endpoint** `POST /predict` returns valid JSON with `predicted_price`
- [ ] **Web UI** at `GET /` displays the dark-themed flight price predictor form
- [ ] **Docker image** `flight-price-prediction` builds successfully (~1.4GB)
- [ ] **Docker container** runs and serves both endpoints on port 8000
- [ ] **DVC** tracks `flights.csv` and `processed_flights.csv`
- [ ] **Git** contains all source code commits
- [ ] **EDA visualizations** exist in `reports/figures/`
- [ ] **Final report** exists at `reports/Final_Report.md`

---

*End of Deployment Guide*