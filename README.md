# Breast Cancer Classification - Logistic Regression

## 📌 Overview
This project uses the **Breast Cancer Wisconsin dataset** to build a Logistic Regression model for classifying tumors as benign or malignant.

## 🚀 Features
- Data loading and preprocessing pipeline
- Logistic Regression model training
- Model evaluation and metrics
- FastAPI endpoint for predictions
- Streamlit web interface for demo

## 🛠 Installation
```bash
git clone https://github.com/yourusernamehere/breast_cancer_classification.git
cd breast_cancer_classification
pip install -r requirements.txt

```

## ⚡ Usage
Train the model:
```bash
python scripts/run_training.py
```

Run API:
```bash
uvicorn deployment.api.app:app --reload
```

Run Streamlit app:
```bash
streamlit run deployment/streamlit_app/app.py
```

## 📊 Results
The Logistic Regression model achieves high accuracy on test data.

## 📜 License
MIT License
