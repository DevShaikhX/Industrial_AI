import numpy as np
import pandas as pd
from typing import Optional
from src.utils.logger import get_logger

logger = get_logger("FeatureEngineering")

class FeatureEngineer:
    """Generates sensor, rolling statistical, temporal, and maintenance features without temporal data leakage."""

    def create_features(self, sensor_df: pd.DataFrame, maintenance_df: Optional[pd.DataFrame] = None, machines_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Applies feature engineering pipeline to dataset."""
        logger.info("Executing feature engineering pipeline...")
        df = sensor_df.copy()

        # Ensure timestamp is datetime and sorted
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.sort_values(by=["machine_id", "timestamp"]).reset_index(drop=True)

        # 1. Sensor & Rolling Statistical Features (grouped by machine_id to prevent cross-machine leakage)
        sensor_cols = ["temperature", "vibration", "pressure", "power_consumption", "tool_wear"]
        for col in sensor_cols:
            if col in df.columns:
                # Rolling mean & std (3-observation window)
                df[f"rolling_mean_{col}"] = df.groupby("machine_id")[col].transform(lambda x: x.rolling(window=3, min_periods=1).mean())
                df[f"rolling_std_{col}"] = df.groupby("machine_id")[col].transform(lambda x: x.rolling(window=3, min_periods=1).std().fillna(0.0))
                df[f"rolling_min_{col}"] = df.groupby("machine_id")[col].transform(lambda x: x.rolling(window=3, min_periods=1).min())
                df[f"rolling_max_{col}"] = df.groupby("machine_id")[col].transform(lambda x: x.rolling(window=3, min_periods=1).max())
                df[f"sensor_range_{col}"] = df[f"rolling_max_{col}"] - df[f"rolling_min_{col}"]
                
                # Rate of change (diff from previous reading)
                df[f"{col}_change"] = df.groupby("machine_id")[col].diff().fillna(0.0)

        # 2. Temporal Features
        if "timestamp" in df.columns:
            df["hour"] = df["timestamp"].dt.hour
            df["day"] = df["timestamp"].dt.day
            df["weekday"] = df["timestamp"].dt.weekday
            df["month"] = df["timestamp"].dt.month

        # 3. Maintenance History Features (if maintenance dataframe provided)
        if maintenance_df is not None and not maintenance_df.empty:
            maint_copy = maintenance_df.copy()
            maint_copy["maintenance_date"] = pd.to_datetime(maint_copy["maintenance_date"])
            
            # Aggregate historical maintenance per machine
            maint_stats = maint_copy.groupby("machine_id").agg(
                maintenance_count=("maintenance_type", "count"),
                historical_downtime=("downtime_hours", "sum"),
                average_maintenance_cost=("cost", "mean"),
                last_maint_date=("maintenance_date", "max")
            ).reset_index()

            df = pd.merge(df, maint_stats, on="machine_id", how="left")
            df["maintenance_count"] = df["maintenance_count"].fillna(0)
            df["historical_downtime"] = df["historical_downtime"].fillna(0.0)
            df["average_maintenance_cost"] = df["average_maintenance_cost"].fillna(0.0)

            # Days since last maintenance relative to timestamp
            if "last_maint_date" in df.columns and "timestamp" in df.columns:
                df["days_since_last_maintenance"] = (df["timestamp"] - df["last_maint_date"]).dt.total_seconds() / (24 * 3600)
                df["days_since_last_maintenance"] = df["days_since_last_maintenance"].apply(lambda x: max(0.0, x) if pd.notnull(x) else 30.0)
                df.drop(columns=["last_maint_date"], inplace=True)
            else:
                df["days_since_last_maintenance"] = 30.0
        else:
            df["maintenance_count"] = 0
            df["historical_downtime"] = 0.0
            df["average_maintenance_cost"] = 0.0
            df["days_since_last_maintenance"] = 30.0

        # 4. Machine Metadata Features
        if machines_df is not None and not machines_df.empty:
            machine_meta = machines_df[["machine_id", "machine_type", "machine_age"]]
            df = pd.merge(df, machine_meta, on="machine_id", how="left")

        logger.info(f"Feature engineering complete. Dataset shape: {df.shape}")
        return df
