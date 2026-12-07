"""
main.py - FastAPI RESTful API for Flight Price Prediction

This module serves the best-trained model (RandomForestRegressor) and the
preprocessing pipeline to predict flight prices via a REST API.

Endpoint: POST /predict
Input: Raw flight features as JSON
Output: Predicted price in INR (₹)

Author: Autonomous MLOps Agent
Phase: 6.1 - API Development
"""

import os
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration - Load model and pipeline artifacts
# ---------------------------------------------------------------------------

# Base directory (project root) - go up from src/api/ to project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Path to the HTML template
TEMPLATES_DIR = Path(__file__).parent / "templates"

# Paths to saved artifacts
MODEL_PATH = os.path.join(BASE_DIR, "src", "models", "rf_model.pkl")
PIPELINE_PATH = os.path.join(BASE_DIR, "data", "processed", "preprocessing_pipeline.pkl")

# Load the best model (RandomForestRegressor)
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
print(f"Loaded model from {MODEL_PATH}")

# Load the preprocessing pipeline (ColumnTransformer)
preprocessing_pipeline = joblib.load(PIPELINE_PATH)
print(f"Loaded preprocessing pipeline from {PIPELINE_PATH}")

# ---------------------------------------------------------------------------
# FastAPI app initialization
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Flight Price Prediction API",
    description="Predicts flight ticket prices using a Random Forest model",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Pydantic request model - defines the expected JSON input
# ---------------------------------------------------------------------------
class FlightPriceRequest(BaseModel):
    """Request body for the /predict endpoint."""
    airline: str = Field(..., description="Airline name (e.g., 'IndiGo', 'Air India')")
    flight: str = Field(..., description="Flight number (e.g., '6E-736')")
    source_city: str = Field(..., description="Source city (e.g., 'Delhi', 'Mumbai', 'Kolkata')")
    departure_time: str = Field(..., description="Departure time slot (e.g., 'Early morning', 'Night')")
    stops: str = Field(..., description="Number of stops (e.g., '0', '1', '2')")
    arrival_time: str = Field(..., description="Arrival time slot (e.g., 'Morning', 'Evening')")
    destination_city: str = Field(..., description="Destination city (e.g., 'Bangalore', 'Hyderabad')")
    class_: str = Field(..., alias="class", description="Travel class (e.g., 'Business', 'Economy')")
    duration: float = Field(..., description="Flight duration in hours")
    days_left: int = Field(..., description="Number of days left before departure")

# ---------------------------------------------------------------------------
# Pydantic response model
# ---------------------------------------------------------------------------
class FlightPriceResponse(BaseModel):
    """Response body for the /predict endpoint."""
    predicted_price: float = Field(..., description="Predicted flight price in INR (₹)")
    airline: str
    source_city: str
    destination_city: str
    class_: str = Field(..., alias="class")
    stops: str
    days_left: int

# ---------------------------------------------------------------------------
# Web UI endpoint - serves the flight price predictor interface
# ---------------------------------------------------------------------------
@app.get("/")
def web_ui():
    """Serve the Flight Price Predictor web interface."""
    template_path = TEMPLATES_DIR / "index.html"
    if template_path.exists():
        return HTMLResponse(content=template_path.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="Web interface not found")

# ---------------------------------------------------------------------------
# Health check endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    """Health check endpoint to verify the API is running."""
    return {
        "status": "healthy",
        "model": "RandomForestRegressor",
        "version": "1.0.0"
    }

# ---------------------------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------------------------
@app.post("/predict", response_model=FlightPriceResponse)
def predict_price(request: FlightPriceRequest):
    """
    Predict the price of a flight based on input features.

    The request body should contain:
    - airline: Airline name
    - flight: Flight number
    - source_city: Departure city
    - departure_time: Time slot of departure
    - stops: Number of stops (0, 1, 2, etc.)
    - arrival_time: Time slot of arrival
    - destination_city: Destination city
    - class: Travel class (Business, Economy, etc.)
    - duration: Flight duration in hours
    - days_left: Days before departure

    Returns the predicted price in INR.
    """
    try:
        # Step 1: Build a DataFrame matching the raw input schema expected by the pipeline
        input_data = pd.DataFrame([{
            "airline": request.airline,
            "flight": request.flight,
            "source_city": request.source_city,
            "departure_time": request.departure_time,
            "stops": request.stops,
            "arrival_time": request.arrival_time,
            "destination_city": request.destination_city,
            "class": request.class_,
            "duration": request.duration,
            "days_left": request.days_left,
        }])

        # Step 2: Apply the preprocessing pipeline (imputation + scaling + one-hot encoding)
        # The pipeline drops 'Unnamed: 0' and 'flight' columns internally via remainder="drop"
        # but we need to exclude 'flight' before passing to transform
        feature_cols = [c for c in input_data.columns if c not in ["Unnamed: 0", "flight"]]
        X_raw = input_data[feature_cols]
        X_transformed = preprocessing_pipeline.transform(X_raw)

        # Step 3: Use the pipeline output directly
        # Note: RandomForest doesn't require feature scaling, and the ColumnTransformer
        # already applies StandardScaler to numerical columns internally.
        # The second scaler from train_rf.py was only for consistency during training.
        X_processed = X_transformed

        # Step 4: Make prediction
        predicted_price = float(model.predict(X_processed)[0])

        # Step 5: Return response
        response_data = {
            "predicted_price": round(predicted_price, 2),
            "airline": request.airline,
            "source_city": request.source_city,
            "destination_city": request.destination_city,
            "class": request.class_,
            "stops": request.stops,
            "days_left": request.days_left,
        }
        return FlightPriceResponse(**response_data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# ---------------------------------------------------------------------------
# Run with: uvicorn src.api.main:app --host 0.0.0.0 --port 8000
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    print("Starting Flight Price Prediction API on http://0.0.0.0:8000")
    print("Try: curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{\"airline\":\"IndiGo\",\"flight\":\"6E-736\",\"source_city\":\"Delhi\",\"departure_time\":\"Early morning\",\"stops\":\"0\",\"arrival_time\":\"Morning\",\"destination_city\":\"Bangalore\",\"class\":\"Economy\",\"duration\":3.0,\"days_left\":30}'")
    uvicorn.run(app, host="0.0.0.0", port=8000)