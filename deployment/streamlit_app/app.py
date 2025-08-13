import streamlit as st
import joblib
import numpy as np
from pathlib import Path

st.title("Breast Cancer Prediction Demo")

MODEL_PATH = Path(__file__).parents[2] / "models/logreg_model.pkl"
SCALER_PATH = Path(__file__).parents[2] / "models/scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

st.write("## Enter 30 features as comma-separated values (no brackets)")
features_input = st.text_area("Enter features:", 
"""
14.0,20.0,90.0,600.0,0.1,0.2,0.3,0.1,0.2,0.05,
16.0,1.5,2.0,25.0,0.02,0.03,0.04,0.01,0.02,0.003,
15.0,25.0,100.0,800.0,0.15,0.25,0.3,0.1,0.2,0.07
""")

if st.button("Predict"):
    try:
        features_list = [float(x.strip()) for x in features_input.split(",")]
        if len(features_list) != 30:
            st.error("Please enter exactly 30 numeric values!")
        else:
            features_array = np.array(features_list).reshape(1, -1)
            scaled_features = scaler.transform(features_array)
            prediction = model.predict(scaled_features)[0]
            probability = model.predict_proba(scaled_features)[0][1]
            st.write("## Prediction Results")
            st.write("**Prediction:**", "Malignant" if prediction == 1 else "Benign")
            st.write("**Probability of Malignant:**", f"{probability:.2f}")
    except ValueError:
        st.error("Please enter valid numeric values separated by commas.")
