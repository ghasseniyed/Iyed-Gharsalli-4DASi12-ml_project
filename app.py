from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.joblib"
SCALER_PATH = BASE_DIR / "scaler.joblib"


# FastAPI application
app = FastAPI(
    title="Bank Customer Churn API",
    description="Predict whether a customer will leave the bank",
    version="1.0.0",
)


# Load model and scaler once
model = load_model(str(MODEL_PATH))
scaler = joblib.load(SCALER_PATH)


# Expected input features
class CustomerFeatures(BaseModel):
    CreditScore: int = Field(ge=0)
    Gender: Literal["Female", "Male"]
    Age: int = Field(gt=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1)
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float = Field(ge=0)


# Health check endpoint
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_type": type(model).__name__,
    }


# Prediction endpoint
@app.post("/predict")
def predict_customer(customer: CustomerFeatures):
    try:
        data = customer.model_dump()

        # Encode gender as during training
        data["Gender"] = {
            "Female": 0,
            "Male": 1,
        }[data["Gender"]]

        # Convert input to DataFrame
        features = pd.DataFrame([data])

        # Preserve training feature order
        features = features.loc[:, scaler.feature_names_in_]

        # Apply saved scaler
        scaled_features = scaler.transform(features)

        # Reuse the modular prediction function
        prediction = predict(
            scaled_features,
            model=model,
        )

        result = int(prediction[0])

        return {
            "prediction": result,
            "message": ("Customer will leave" if result == 1 else "Customer will stay"),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed",
        ) from exc
