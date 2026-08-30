import pandas as pd
from typing import Dict, Any, List
from database.database import SessionLocal
from database.models import MaintenanceRecord
from src.utils.logger import get_logger

logger = get_logger("MaintenanceService")

class MaintenanceService:
    """Service layer for querying and tracking maintenance records."""

    @staticmethod
    def get_maintenance_history(machine_id: str = None) -> pd.DataFrame:
        """Queries maintenance events from SQLite database."""
        db = SessionLocal()
        try:
            query = db.query(MaintenanceRecord)
            if machine_id:
                query = query.filter(MaintenanceRecord.machine_id == machine_id)
            df = pd.read_sql(query.statement, db.bind)
            return df
        finally:
            db.close()

    @staticmethod
    def compute_maintenance_kpis(maintenance_df: pd.DataFrame) -> Dict[str, Any]:
        """Computes key maintenance summary metrics."""
        if maintenance_df.empty:
            return {
                "total_events": 0,
                "total_cost": 0.0,
                "average_cost": 0.0,
                "total_downtime": 0.0,
                "average_downtime": 0.0
            }

        total_events = len(maintenance_df)
        total_cost = float(maintenance_df["cost"].sum())
        avg_cost = float(maintenance_df["cost"].mean())
        total_downtime = float(maintenance_df["downtime_hours"].sum())
        avg_downtime = float(maintenance_df["downtime_hours"].mean())

        return {
            "total_events": total_events,
            "total_cost": round(total_cost, 2),
            "average_cost": round(avg_cost, 2),
            "total_downtime": round(total_downtime, 1),
            "average_downtime": round(avg_downtime, 1)
        }
