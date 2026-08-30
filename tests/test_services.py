import pytest
from src.services.prediction_service import MaintenanceDecisionEngine

def test_decision_engine():
    engine = MaintenanceDecisionEngine()
    
    # Test healthy machine
    res_healthy = engine.evaluate_machine_health(failure_prob=0.05, temp_val=65.0, vib_val=2.0)
    assert res_healthy["health_score"] > 80.0
    assert res_healthy["risk_level"] == "Low"

    # Test critical machine
    res_critical = engine.evaluate_machine_health(failure_prob=0.92, temp_val=105.0, vib_val=8.0)
    assert res_critical["health_score"] < 30.0
    assert res_critical["risk_level"] == "Critical"
    assert res_critical["maintenance_priority"] == "Critical"
