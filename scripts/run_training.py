import yaml
from src.data.data_loader import load_data
from src.data.preprocess import preprocess_data
from src.models.train import train_model
from src.models.evaluate import evaluate_model
import os

if __name__ == "__main__":
    config = yaml.safe_load(open("config.yaml"))
    os.makedirs(config['paths']['model_dir'], exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(
        X, y,
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state']
    )
    model = train_model(X_train, y_train, os.path.join(config['paths']['model_dir'], "logreg_model.pkl"))
    joblib.dump(scaler, os.path.join(config['paths']['model_dir'], "scaler.pkl"))
    results = evaluate_model(model, X_test, y_test)
    print(results)
