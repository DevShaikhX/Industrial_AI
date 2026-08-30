import numpy as np
import pandas as pd
from typing import Dict, Any
from src.utils.config import SENSOR_THRESHOLDS
from src.utils.logger import get_logger

logger = get_logger("DataValidator")

class DataValidator:
    """Validates industrial datasets and generates comprehensive data quality reports."""

    def __init__(self, thresholds: Dict[str, Dict[str, float]] = SENSOR_THRESHOLDS):
        self.thresholds = thresholds

    def generate_quality_report(self, df: pd.DataFrame, dataset_name: str = "Sensor Data") -> Dict[str, Any]:
        """Generates a complete data quality assessment report."""
        logger.info(f"Generating data quality report for {dataset_name}...")
        
        row_count = len(df)
        col_count = len(df.columns)
        
        # Missing values summary
        missing_counts = df.isnull().sum().to_dict()
        missing_pcts = (df.isnull().sum() / max(1, row_count) * 100).round(2).to_dict()

        # Duplicates
        duplicate_count = int(df.duplicated().sum())

        # Data types
        dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

        # Numerical ranges & Out-of-range checks
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        range_summary = {}
        out_of_range_counts = {}

        for col in numeric_cols:
            min_val = float(df[col].min()) if not df[col].dropna().empty else None
            max_val = float(df[col].max()) if not df[col].dropna().empty else None
            range_summary[col] = {"min": min_val, "max": max_val}

            # Threshold range checks
            if col in self.thresholds:
                thresh = self.thresholds[col]
                invalid_cnt = int(((df[col] < thresh["normal_min"]) | (df[col] > thresh["critical"])).sum())
                out_of_range_counts[col] = invalid_cnt

        # Outlier counts using IQR
        iqr_outliers = {}
        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            cnt = int(((df[col] < lower_bound) | (df[col] > upper_bound)).sum())
            iqr_outliers[col] = cnt

        # Machine ID & Date range info if present
        machine_count = int(df["machine_id"].nunique()) if "machine_id" in df.columns else 0
        date_range = {}
        if "timestamp" in df.columns:
            ts_col = pd.to_datetime(df["timestamp"], errors="coerce")
            date_range = {
                "start": str(ts_col.min()),
                "end": str(ts_col.max())
            }

        report = {
            "dataset_name": dataset_name,
            "row_count": row_count,
            "column_count": col_count,
            "duplicate_count": duplicate_count,
            "machine_count": machine_count,
            "date_range": date_range,
            "data_types": dtypes,
            "missing_counts": missing_counts,
            "missing_percentages": missing_pcts,
            "numeric_ranges": range_summary,
            "out_of_range_counts": out_of_range_counts,
            "iqr_outlier_counts": iqr_outliers
        }

        return report
