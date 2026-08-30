import pytest
import pandas as pd
from src.features.engineering import FeatureEngineer

def test_feature_engineering():
    sensor_df = pd.DataFrame({
        "machine_id": ["M-001", "M-001", "M-001"],
        "timestamp": ["2025-01-01 00:00:00", "2025-01-01 01:00:00", "2025-01-01 02:00:00"],
        "temperature": [70.0, 75.0, 80.0],
        "vibration": [2.0, 2.2, 2.5]
    })
    engineer = FeatureEngineer()
    df_feat = engineer.create_features(sensor_df)
    
    assert "rolling_mean_temperature" in df_feat.columns
    assert "rolling_std_vibration" in df_feat.columns
    assert "hour" in df_feat.columns
