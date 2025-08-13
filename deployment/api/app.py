from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from pathlib import Path

app = FastAPI(title="Breast Cancer Prediction API", version="1.0")

MODEL_PATH = Path(__file__).parents[2] / "models/logreg_model.pkl"
SCALER_PATH = Path(__file__).parents[2] / "models/scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

class InputData(BaseModel):
    features: list[float]

@app.get("/")
def home():
    return {"message": "Breast Cancer Prediction API is running."}

@app.post("/predict")
def predict(data: InputData):
    try:
        features_array = np.array(data.features).reshape(1, -1)
        scaled_features = scaler.transform(features_array)
        prediction = model.predict(scaled_features)[0]
        probability = model.predict_proba(scaled_features)[0][1]
        return {
            "prediction": int(prediction),
            "probability_malignant": float(probability)
        }
    except Exception as e:
        return {"error": str(e)}
