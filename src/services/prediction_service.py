import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
from src.utils.config import HEALTH_SCORE_WEIGHTS, RISK_THRESHOLDS
from src.utils.logger import get_logger

logger = get_logger("PredictionService")

class MaintenanceDecisionEngine:
    """Industrial Decision Support Engine combining multi-modal signals into Health Score, Risk Level, Priority, and Recommendations."""

    def __init__(self, weights: Dict[str, float] = HEALTH_SCORE_WEIGHTS, thresholds: Dict[str, float] = RISK_THRESHOLDS):
        self.weights = weights
        self.thresholds = thresholds

    def calculate_health_score(
        self,
        failure_prob: float,
        anomaly_score: float = 0.0,
        temp_val: float = 60.0,
        vib_val: float = 2.0,
        operating_hours: float = 1000.0,
        days_since_maint: float = 15.0
    ) -> float:
        """Calculates transparent 0-100 Machine Health Score based on formula:
        Health = 100 - (35 * FailureProb + 25 * AnomalyScore/100 + 20 * SensorPenalty + 10 * MaintPenalty + 10 * HoursPenalty)
        """
        # Sensor Stability Penalty
        temp_penalty = max(0.0, (temp_val - 80.0) / 30.0) if temp_val > 80.0 else 0.0
        vib_penalty = max(0.0, (vib_val - 4.5) / 4.0) if vib_val > 4.5 else 0.0
        sensor_penalty = min(1.0, (temp_penalty + vib_penalty) / 2.0)

        # Maintenance History Penalty
        maint_penalty = min(1.0, max(0.0, (days_since_maint - 60.0) / 120.0))

        # Operating Hours Penalty
        hours_penalty = min(1.0, max(0.0, operating_hours / 20000.0))

        # Weighted calculation
        total_deduction = (
            55.0 * failure_prob +
            0.25 * min(100.0, anomaly_score) +
            25.0 * sensor_penalty +
            10.0 * maint_penalty +
            10.0 * hours_penalty
        )

        health_score = max(0.0, min(100.0, 100.0 - total_deduction))
        return round(float(health_score), 1)

    def determine_risk_level(self, failure_prob: float, health_score: float) -> str:
        """Determines Risk Level (Low, Medium, High, Critical) based on failure probability and health score."""
        prob_pct = failure_prob * 100.0
        if prob_pct >= self.thresholds["critical"] or health_score <= 20.0:
            return "Critical"
        elif prob_pct >= self.thresholds["high"] or health_score <= 40.0:
            return "High"
        elif prob_pct >= self.thresholds["medium"] or health_score <= 60.0:
            return "Medium"
        else:
            return "Low"

    def determine_maintenance_priority(self, risk_level: str, failure_type: str = "No Failure") -> str:
        """Maps Risk Level and Failure Type to Maintenance Priority."""
        if risk_level == "Critical" or failure_type in ["Overheating", "Mechanical Failure"]:
            return "Critical"
        elif risk_level == "High":
            return "High"
        elif risk_level == "Medium":
            return "Medium"
        else:
            return "Low"

    def generate_recommendations(
        self,
        risk_level: str,
        predicted_failure_type: str,
        health_score: float,
        nlp_signal: Optional[str] = None,
        cv_condition: Optional[str] = None
    ) -> List[str]:
        """Generates clear decision-support maintenance action suggestions."""
        recommendations = []

        if risk_level == "Critical":
            recommendations.append("🚨 IMMEDIATE MANUAL INSPECTION: Halt operation if safe and dispatch senior technician.")
        elif risk_level == "High":
            recommendations.append("⚠️ HIGH RISK: Schedule priority inspection within 24 hours.")
        elif risk_level == "Medium":
            recommendations.append("🔍 ATTENTION: Monitor equipment closely during next operational shift.")
        else:
            recommendations.append("✅ NOMINAL: Resume standard operating inspection schedule.")

        # Failure-type specific actions
        if predicted_failure_type == "Overheating":
            recommendations.append("Thermography Check: Inspect spindle cooling fluid lines, radiator blockage, and thermal sensor calibration.")
        elif predicted_failure_type == "Mechanical Failure":
            recommendations.append("Vibration Analysis: Check bearing race wear, shaft alignment, and mounting bolt torque.")
        elif predicted_failure_type == "Tool Wear":
            recommendations.append("Tooling Check: Inspect cutting tool insert wear index and schedule tool bit replacement.")
        elif predicted_failure_type == "Power Failure":
            recommendations.append("Electrical Audit: Check power supply voltage stability, grounding line, and drive unit current draw.")

        # Multi-modal signals
        if nlp_signal == "Critical":
            recommendations.append("NLP Report Signal: Technician report notes severe operational noise/damage. Review recent shift logs.")

        if cv_condition and cv_condition not in ["Normal", "Low Confidence"]:
            recommendations.append(f"Computer Vision Alert: Surface inspection detected '{cv_condition}'. Conduct physical surface check.")

        return recommendations

    def evaluate_machine_health(
        self,
        failure_prob: float,
        predicted_failure_type: str = "No Failure",
        anomaly_score: float = 0.0,
        temp_val: float = 60.0,
        vib_val: float = 2.0,
        operating_hours: float = 1000.0,
        days_since_maint: float = 15.0,
        nlp_signal: Optional[str] = None,
        cv_condition: Optional[str] = None
    ) -> Dict[str, Any]:
        """Evaluates complete industrial decision-support state for a machine."""
        health_score = self.calculate_health_score(failure_prob, anomaly_score, temp_val, vib_val, operating_hours, days_since_maint)
        risk_level = self.determine_risk_level(failure_prob, health_score)
        priority = self.determine_maintenance_priority(risk_level, predicted_failure_type)
        actions = self.generate_recommendations(risk_level, predicted_failure_type, health_score, nlp_signal, cv_condition)

        return {
            "health_score": health_score,
            "failure_probability": round(float(failure_prob), 4),
            "failure_probability_pct": f"{failure_prob * 100:.1f}%",
            "risk_level": risk_level,
            "maintenance_priority": priority,
            "predicted_failure_type": predicted_failure_type,
            "recommended_actions": actions
        }
