from sklearn.datasets import load_breast_cancer
import pandas as pd

def load_data():
    dataset = load_breast_cancer()
    X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    y = pd.Series(dataset.target)
    return X, y
