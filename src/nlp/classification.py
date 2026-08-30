import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from src.nlp.preprocessing import TextPreprocessor
from src.utils.logger import get_logger

logger = get_logger("NLPClassification")

class ReportClassifier:
    """TF-IDF text classifier and keyword extraction engine for technician reports."""

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
        self.model = MultinomialNB()
        self.is_fitted = False

    def fit(self, reports: List[str], categories: List[str]):
        """Fits TF-IDF vectorizer and text classification model."""
        logger.info(f"Fitting NLP report classifier on {len(reports)} technician reports...")
        clean_reports = [self.preprocessor.preprocess(r) for r in reports]
        X = self.vectorizer.fit_transform(clean_reports)
        self.model.fit(X, categories)
        self.is_fitted = True

    def predict(self, report_text: str) -> Dict[str, Any]:
        """Predicts report issue category and condition signal."""
        clean_text = self.preprocessor.preprocess(report_text)
        if not self.is_fitted or not clean_text:
            # Fallback keyword heuristic
            cat = "Other"
            if "vibration" in report_text.lower() or "bearing" in report_text.lower():
                cat = "Mechanical"
            elif "voltage" in report_text.lower() or "current" in report_text.lower():
                cat = "Electrical"
            elif "temperature" in report_text.lower() or "overheat" in report_text.lower():
                cat = "Thermal"
            elif "pressure" in report_text.lower() or "hydraulic" in report_text.lower():
                cat = "Hydraulic"
            
            signal = "Critical" if any(w in report_text.lower() for w in ["critical", "fail", "runaway", "damage"]) else ("Concern" if any(w in report_text.lower() for w in ["warning", "elevated", "wear", "high"]) else "Normal")
            return {
                "predicted_category": cat,
                "condition_signal": signal,
                "confidence": 0.85
            }

        X_vec = self.vectorizer.transform([clean_text])
        pred_cat = self.model.predict(X_vec)[0]
        probs = self.model.predict_proba(X_vec)[0]
        conf = float(np.max(probs))

        # Operational condition signal logic
        signal = "Normal"
        text_lower = report_text.lower()
        if any(kw in text_lower for kw in ["critical", "failure", "burst", "runaway", "damaged"]):
            signal = "Critical"
        elif any(kw in text_lower for kw in ["abnormal", "unusual", "warning", "elevated", "wear", "noise"]):
            signal = "Concern"

        return {
            "predicted_category": pred_cat,
            "condition_signal": signal,
            "confidence": round(conf, 4)
        }

    def extract_keywords(self, report_text: str, top_n: int = 5) -> List[str]:
        """Extracts top TF-IDF keywords from text report."""
        clean_text = self.preprocessor.preprocess(report_text)
        tokens = self.preprocessor.tokenize_and_remove_stopwords(clean_text)
        if not self.is_fitted:
            return list(set(tokens))[:top_n]

        X_vec = self.vectorizer.transform([clean_text]).toarray()[0]
        feature_names = np.array(self.vectorizer.get_feature_names_out())
        
        top_indices = X_vec.argsort()[::-1][:top_n]
        keywords = [feature_names[i] for i in top_indices if X_vec[i] > 0]
        
        return keywords if keywords else tokens[:top_n]
