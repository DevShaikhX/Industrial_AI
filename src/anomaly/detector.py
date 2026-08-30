import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.ensemble import IsolationForest
from src.utils.logger import get_logger

logger = get_logger("AnomalyDetector")

class IsolationForestDetector:
    """Isolation Forest anomaly detection module for industrial sensor logs."""

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(contamination=contamination, random_state=random_state, n_jobs=-1)

    def fit_predict(self, df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
        """Fits Isolation Forest model and appends anomaly predictions and scores."""
        logger.info(f"Fitting Isolation Forest on {len(df)} samples with features {feature_cols}...")
        X = df[feature_cols].fillna(0.0).values
        
        self.model.fit(X)
        preds = self.model.predict(X)  # 1 for inlier/normal, -1 for outlier/anomaly
        scores = self.model.score_samples(X)  # Lower score indicates higher anomaly likelihood

        res_df = df.copy()
        res_df["anomaly_flag"] = preds
        res_df["anomaly_status"] = np.where(preds == -1, "Anomaly", "Normal")
        # Normalize anomaly score to [0, 100] scale (higher score = more anomalous)
        min_s, max_s = scores.min(), scores.max()
        norm_scores = 100.0 * (1.0 - (scores - min_s) / (max_s - min_s + 1e-6))
        res_df["anomaly_score"] = np.round(norm_scores, 2)

        # Identify primary affected sensor for anomalous rows
        affected_sensors = []
        for idx, row in res_df.iterrows():
            if row["anomaly_status"] == "Anomaly":
                # Find sensor feature with largest z-score deviation
                sub_vals = row[feature_cols]
                max_dev_col = sub_vals.astype(float).abs().idxmax()
                affected_sensors.append(max_dev_col)
            else:
                affected_sensors.append("None")

        res_df["affected_sensor"] = affected_sensors
        logger.info(f"Anomaly detection complete. Total anomalies detected: {(preds == -1).sum()}")
        return res_df
