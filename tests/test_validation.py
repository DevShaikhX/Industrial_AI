import pytest
import pandas as pd
from src.data.validator import DataValidator
from src.data.cleaner import DataCleaner

def test_validator():
    df = pd.DataFrame({
        "machine_id": ["M-001", "M-002"],
        "temperature": [75.0, 120.0],
        "vibration": [2.0, 8.5]
    })
    validator = DataValidator()
    report = validator.generate_quality_report(df, "Test Dataset")
    
    assert report["row_count"] == 2
    assert report["column_count"] == 3

def test_cleaner():
    df = pd.DataFrame({
        "machine_id": ["M-001", "M-001", "M-002"],
        "timestamp": ["2025-01-01 00:00:00", "2025-01-01 01:00:00", "2025-01-01 00:00:00"],
        "temperature": [75.0, None, 80.0],
        "vibration": [2.0, 2.5, 3.0]
    })
    cleaner = DataCleaner()
    cleaned_df, stats = cleaner.clean_sensor_data(df)
    
    assert cleaned_df["temperature"].isnull().sum() == 0
    assert len(cleaned_df) == 3
