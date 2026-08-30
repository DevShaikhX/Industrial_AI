import pandas as pd
from pathlib import Path
from typing import Optional, Dict
from sqlalchemy.orm import Session
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.utils.logger import get_logger
from database.database import SessionLocal
from database.models import Machine, SensorReading, FailureRecord, MaintenanceRecord, TechnicianReport

logger = get_logger("DataLoader")

class DataLoader:
    """Data loader service for CSV datasets and SQLite database queries."""

    def __init__(self, raw_dir: Path = RAW_DATA_DIR, processed_dir: Path = PROCESSED_DATA_DIR):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir

    def load_raw_csv(self, filename: str) -> pd.DataFrame:
        """Loads a CSV file from the raw data directory."""
        filepath = self.raw_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Raw CSV dataset '{filename}' not found at {filepath}")
        logger.info(f"Loading raw CSV dataset: {filepath}")
        return pd.read_csv(filepath)

    def load_processed_csv(self, filename: str) -> pd.DataFrame:
        """Loads a processed CSV file from the processed directory."""
        filepath = self.processed_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Processed CSV dataset '{filename}' not found at {filepath}")
        logger.info(f"Loading processed dataset: {filepath}")
        return pd.read_csv(filepath)

    def load_all_raw(self) -> Dict[str, pd.DataFrame]:
        """Loads all raw dataset components."""
        return {
            "machines": self.load_raw_csv("machines.csv"),
            "sensor_readings": self.load_raw_csv("sensor_readings.csv"),
            "failures": self.load_raw_csv("failures.csv"),
            "maintenance": self.load_raw_csv("maintenance.csv"),
            "technician_reports": self.load_raw_csv("technician_reports.csv"),
            "images": self.load_raw_csv("images.csv")
        }

    def query_machines_db(self) -> pd.DataFrame:
        """Queries machine records from SQLite database."""
        db: Session = SessionLocal()
        try:
            query = db.query(Machine)
            df = pd.read_sql(query.statement, db.bind)
            return df
        finally:
            db.close()

    def query_sensor_readings_db(self, machine_id: Optional[str] = None) -> pd.DataFrame:
        """Queries sensor readings from SQLite database."""
        db: Session = SessionLocal()
        try:
            query = db.query(SensorReading)
            if machine_id:
                query = query.filter(SensorReading.machine_id == machine_id)
            df = pd.read_sql(query.statement, db.bind)
            return df
        finally:
            db.close()
