import pytest
import numpy as np
from sklearn.dummy import DummyClassifier
from src.ml.evaluate import ModelEvaluator

def test_model_evaluation():
    X_test = np.array([[1.0], [2.0], [3.0], [4.0]])
    y_test = np.array([0, 0, 1, 1])
    
    model = DummyClassifier(strategy="most_frequent")
    model.fit(X_test, y_test)
    
    res = ModelEvaluator.evaluate_model(model, X_test, y_test, model_name="Dummy")
    assert "accuracy" in res
    assert "precision" in res
    assert "recall" in res
    assert "f1_score" in res
