import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from scipy import stats
from src.utils.config import PROCESSED_DATA_DIR, SENSOR_THRESHOLDS
from src.utils.logger import get_logger

logger = get_logger("DataCleaner")

class DataCleaner:
    """Handles dataset cleaning, imputation, type casting, and outlier identification."""

    def __init__(self, thresholds: Dict[str, Dict[str, float]] = SENSOR_THRESHOLDS):
        self.thresholds = thresholds

    def clean_sensor_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Cleans raw sensor dataset, performs imputations, converts datatypes, drops duplicates."""
        logger.info("Starting sensor data cleaning pipeline...")
        cleaned_df = df.copy()
        cleaning_stats = {}

        # 1. Remove duplicate records
        initial_rows = len(cleaned_df)
        cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
        dropped_duplicates = initial_rows - len(cleaned_df)
        cleaning_stats["duplicates_removed"] = dropped_duplicates

        # 2. Datatype Conversions
        if "timestamp" in cleaned_df.columns:
            cleaned_df["timestamp"] = pd.to_datetime(cleaned_df["timestamp"])
            # Sort by machine_id and timestamp for proper time-series forward fill
            cleaned_df = cleaned_df.sort_values(by=["machine_id", "timestamp"]).reset_index(drop=True)

        if "machine_id" in cleaned_df.columns:
            cleaned_df["machine_id"] = cleaned_df["machine_id"].astype(str)

        # 3. Missing Value Handling
        # Numerical sensor columns
        sensor_cols = ["temperature", "vibration", "pressure", "voltage", "current", "rpm", "power_consumption", "humidity", "tool_wear"]
        missing_imputed = {}

        for col in sensor_cols:
            if col in cleaned_df.columns:
                missing_cnt = cleaned_df[col].isnull().sum()
                if missing_cnt > 0:
                    # Apply forward-fill per machine first (time-series continuity), then median fallback
                    cleaned_df[col] = cleaned_df.groupby("machine_id")[col].ffill()
                    median_val = cleaned_df[col].median()
                    cleaned_df[col] = cleaned_df[col].fillna(median_val)
                    missing_imputed[col] = int(missing_cnt)

        cleaning_stats["missing_values_imputed"] = missing_imputed

        # 4. Statistical Outlier Identification (IQR & Z-score)
        # Note: In industrial maintenance, outliers are flagged rather than indiscriminately deleted,
        # because high vibration/temp signals physical equipment fault!
        outlier_flags = {}
        for col in sensor_cols:
            if col in cleaned_df.columns:
                # IQR Method
                q1 = cleaned_df[col].quantile(0.25)
                q3 = cleaned_df[col].quantile(0.75)
                iqr = q3 - q1
                iqr_outliers = (cleaned_df[col] < (q1 - 1.5 * iqr)) | (cleaned_df[col] > (q3 + 1.5 * iqr))

                # Z-Score Method
                z_scores = np.abs(stats.zscore(cleaned_df[col].dropna()))
                z_outliers = z_scores > 3.0

                outlier_flags[col] = {
                    "iqr_count": int(iqr_outliers.sum()),
                    "zscore_count": int(z_outliers.sum())
                }

        cleaning_stats["outlier_summary"] = outlier_flags

        # Save clean dataset
        output_file = PROCESSED_DATA_DIR / "sensor_readings_clean.csv"
        cleaned_df.to_csv(output_file, index=False)
        logger.info(f"Cleaned dataset saved to {output_file} ({len(cleaned_df)} rows).")

        return cleaned_df, cleaning_stats
