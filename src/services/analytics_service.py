import pandas as pd
from typing import Dict, Any
from src.utils.logger import get_logger

logger = get_logger("AnalyticsService")

class AnalyticsService:
    """Aggregates plant-level KPIs and performance analytics."""

    @staticmethod
    def get_plant_kpis(machines_df: pd.DataFrame, sensor_df: pd.DataFrame, maintenance_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculates dynamic plant-level KPIs for Home and Analytics dashboards."""
        total_machines = len(machines_df) if not machines_df.empty else 0
        active_machines = len(machines_df[machines_df["status"] == "Active"]) if not machines_df.empty else 0
        
        # Sensor failures
        total_obs = len(sensor_df) if not sensor_df.empty else 1
        failures_count = int(sensor_df["failure"].sum()) if "failure" in sensor_df.columns else 0
        failure_rate = round((failures_count / total_obs) * 100.0, 2)

        # Maintenance totals
        total_downtime = round(float(maintenance_df["downtime_hours"].sum()), 1) if not maintenance_df.empty else 0.0
        total_maint_cost = round(float(maintenance_df["cost"].sum()), 2) if not maintenance_df.empty else 0.0

        return {
            "total_machines": total_machines,
            "active_machines": active_machines,
            "machines_requiring_attention": total_machines - active_machines,
            "total_sensor_observations": total_obs,
            "total_failures_logged": failures_count,
            "failure_rate_pct": failure_rate,
            "total_downtime_hours": total_downtime,
            "total_maintenance_cost": total_maint_cost
        }
