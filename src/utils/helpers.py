import json
import joblib
from pathlib import Path
from typing import Any, Dict

def save_artifact(obj: Any, filepath: Path) -> None:
    """Saves a python object using joblib."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, filepath)

def load_artifact(filepath: Path) -> Any:
    """Loads a python object using joblib if it exists."""
    if not filepath.exists():
        raise FileNotFoundError(f"Artifact not found at {filepath}")
    return joblib.load(filepath)

def save_json(data: Dict[str, Any], filepath: Path) -> None:
    """Saves dictionary data to a JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def load_json(filepath: Path) -> Dict[str, Any]:
    """Loads JSON file into dictionary."""
    if not filepath.exists():
        raise FileNotFoundError(f"JSON file not found at {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def format_currency(value: float) -> str:
    """Formats float as currency string."""
    return f"${value:,.2f}"

def format_percentage(value: float) -> str:
    """Formats float (0 to 1 or 0 to 100) as percentage string."""
    if value <= 1.0:
        value *= 100
    return f"{value:.1f}%"
