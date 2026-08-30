import pandas as pd
from typing import Dict, Any
from src.anomaly.detector import IsolationForestDetector
from src.utils.logger import get_logger

logger = get_logger("AnomalyService")

class AnomalyService:
    """Service layer for running anomaly detection and aggregating results."""

    def __init__(self):
        self.detector = IsolationForestDetector()

    def detect_anomalies(self, sensor_df: pd.DataFrame) -> pd.DataFrame:
        """Runs Isolation Forest anomaly detection on numerical sensor features."""
        feature_cols = ["temperature", "vibration", "pressure", "power_consumption"]
        return self.detector.fit_predict(sensor_df, feature_cols)

    def get_anomaly_summary(self, anomaly_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculates anomaly rate, counts per machine, and top abnormal machines."""
        total_records = len(anomaly_df)
        if total_records == 0 or "anomaly_status" not in anomaly_df.columns:
            return {"total_anomalies": 0, "anomaly_rate": 0.0}

        anomalies_cnt = int((anomaly_df["anomaly_status"] == "Anomaly").sum())
        anomaly_rate = round((anomalies_cnt / total_records) * 100.0, 2)

        top_machines = anomaly_df[anomaly_df["anomaly_status"] == "Anomaly"]["machine_id"].value_counts().head(5).to_dict()

        return {
            "total_anomalies": anomalies_cnt,
            "anomaly_rate_pct": anomaly_rate,
            "top_abnormal_machines": top_machines
        }
