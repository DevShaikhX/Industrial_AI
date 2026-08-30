import pytest
import pandas as pd
from src.data.generator import IndustrialDataGenerator
from src.data.loader import DataLoader

def test_data_generation():
    generator = IndustrialDataGenerator(seed=42, machine_count=5, observation_count=100)
    data = generator.run()
    
    assert "machines" in data
    assert "sensor_readings" in data
    assert len(data["machines"]) == 5
    assert len(data["sensor_readings"]) > 50

def test_data_loader():
    loader = DataLoader()
    raw_data = loader.load_all_raw()
    
    assert isinstance(raw_data["machines"], pd.DataFrame)
    assert isinstance(raw_data["sensor_readings"], pd.DataFrame)
    assert not raw_data["machines"].empty
