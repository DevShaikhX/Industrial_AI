import pytest
from src.nlp.preprocessing import TextPreprocessor
from src.nlp.classification import ReportClassifier

def test_nlp_preprocessing():
    preprocessor = TextPreprocessor()
    clean = preprocessor.clean_text("Machine M-001: Abnormal vibration observed.")
    tokens = preprocessor.tokenize_and_remove_stopwords(clean)
    
    assert "abnormal" in tokens
    assert "vibration" in tokens

def test_nlp_classifier():
    classifier = ReportClassifier()
    reports = ["Spindle motor overheating", "Hydraulic pressure loss"]
    cats = ["Thermal", "Hydraulic"]
    
    classifier.fit(reports, cats)
    res = classifier.predict("Motor temperature high")
    
    assert "predicted_category" in res
    assert "condition_signal" in res
