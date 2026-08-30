import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
IMAGES_DIR = DATA_DIR / "images"
SAMPLE_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure directories exist
for folder in [RAW_DATA_DIR, PROCESSED_DATA_DIR, IMAGES_DIR, SAMPLE_DIR, MODELS_DIR, DATABASE_DIR, REPORTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# System & Data Parameters
RANDOM_SEED = 42
DEFAULT_MACHINE_COUNT = 100
DEFAULT_OBSERVATION_COUNT = 50000

# Database Configuration
DATABASE_URI = f"sqlite:///{DATABASE_DIR / 'industrialai.db'}"

# Sensor Thresholds (Normal Operating Ranges)
SENSOR_THRESHOLDS = {
    "temperature": {"normal_min": 20.0, "normal_max": 80.0, "warning": 90.0, "critical": 105.0, "unit": "°C"},
    "vibration": {"normal_min": 0.5, "normal_max": 4.5, "warning": 6.5, "critical": 8.5, "unit": "mm/s"},
    "pressure": {"normal_min": 1.0, "normal_max": 5.0, "warning": 6.0, "critical": 7.5, "unit": "bar"},
    "voltage": {"normal_min": 210.0, "normal_max": 230.0, "warning": 240.0, "critical": 250.0, "unit": "V"},
    "current": {"normal_min": 5.0, "normal_max": 20.0, "warning": 25.0, "critical": 30.0, "unit": "A"},
    "rpm": {"normal_min": 1000.0, "normal_max": 3000.0, "warning": 3400.0, "critical": 3800.0, "unit": "RPM"},
    "power_consumption": {"normal_min": 10.0, "normal_max": 50.0, "warning": 60.0, "critical": 75.0, "unit": "kW"},
    "humidity": {"normal_min": 30.0, "normal_max": 60.0, "warning": 75.0, "critical": 85.0, "unit": "%"}
}

# Health Score Weights
HEALTH_SCORE_WEIGHTS = {
    "failure_probability": 0.35,
    "anomaly_score": 0.25,
    "sensor_stability": 0.20,
    "maintenance_history": 0.10,
    "operating_hours": 0.10
}

# Risk Thresholds
RISK_THRESHOLDS = {
    "critical": 80.0,   # Failure probability > 80% or Health < 20
    "high": 60.0,       # Failure probability > 60% or Health < 40
    "medium": 30.0,     # Failure probability > 30% or Health < 60
    "low": 0.0          # Health >= 60
}

# Failure Categories
FAILURE_TYPES = [
    "No Failure",
    "Overheating",
    "Tool Wear",
    "Mechanical Failure",
    "Power Failure",
    "Other"
]

# Machine Types
MACHINE_TYPES = [
    "CNC Milling Machine",
    "Industrial Lathe",
    "Hydraulic Press",
    "Rotary Compressor",
    "Injection Molding Machine"
]

# NLP Categories
NLP_ISSUE_CATEGORIES = [
    "Mechanical",
    "Electrical",
    "Thermal",
    "Hydraulic",
    "Lubrication",
    "Safety",
    "Other"
]

# Computer Vision Classes
CV_CLASSES = [
    "Normal",
    "Corrosion",
    "Crack",
    "Surface Damage",
    "Leak",
    "Component Damage"
]

# CV Low Confidence Threshold
CV_CONFIDENCE_THRESHOLD = 0.65
