import json
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

notebook_configs = [
    {
        "filename": "01_python_foundations.ipynb",
        "title": "01 — Python Foundations for Industrial Predictive Maintenance",
        "sections": [
            ("Objective", "Learn Python variables, data types, control flow, functions, OOP, and exception handling for industrial data pipelines."),
            ("Python Data Structures", "```python\nmachine_config = {'id': 'M-001', 'type': 'CNC Milling', 'sensors': ['temp', 'vib']}\nprint(machine_config)\n```"),
            ("OOP & Inheritance", "```python\nclass IndustrialMachine:\n    def __init__(self, machine_id):\n        self.machine_id = machine_id\n```")
        ]
    },
    {
        "filename": "02_data_cleaning.ipynb",
        "title": "02 — Industrial Data Validation, Cleaning & Imputation",
        "sections": [
            ("Objective", "Inspect raw sensor data, handle missing values via forward-fill & median imputation, and detect statistical outliers."),
            ("Missing Values & Outlier Analysis", "```python\nimport pandas as pd\nimport numpy as np\n# Forward fill and IQR analysis\n```")
        ]
    },
    {
        "filename": "03_eda.ipynb",
        "title": "03 — Exploratory Data Analysis & Industrial Telemetry",
        "sections": [
            ("Objective", "Perform exploratory data analysis on sensor telemetry, failure distributions, and maintenance logs using Matplotlib, Seaborn, and Plotly."),
            ("Visualizations", "```python\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n```")
        ]
    },
    {
        "filename": "04_statistics.ipynb",
        "title": "04 — Applied Statistics, Probability & Mathematics",
        "sections": [
            ("Objective", "Compute descriptive statistics, conditional probabilities, covariance matrices, perform hypothesis testing (t-test & Chi-square), and demonstrate Gradient Descent."),
            ("Hypothesis Testing & Gradient Descent", "```python\nfrom scipy import stats\nimport numpy as np\n```")
        ]
    },
    {
        "filename": "05_feature_engineering.ipynb",
        "title": "05 — Sensor, Temporal & Maintenance Feature Engineering",
        "sections": [
            ("Objective", "Construct rolling statistical features, rate-of-change metrics, temporal variables, and historical maintenance features without temporal data leakage."),
            ("Feature Pipeline", "```python\nfrom src.features.engineering import FeatureEngineer\n```")
        ]
    },
    {
        "filename": "06_supervised_ml.ipynb",
        "title": "06 — Supervised Machine Learning & Model Comparison",
        "sections": [
            ("Objective", "Train Logistic Regression, KNN, SVM, Random Forest, Gradient Boosting, and XGBoost models. Evaluate using dynamic Recall and ROC-AUC metrics."),
            ("Model Evaluation", "```python\nfrom src.ml.train import ModelTrainer\n```")
        ]
    },
    {
        "filename": "07_unsupervised_ml.ipynb",
        "title": "07 — Unsupervised Learning: Clustering & Anomaly Detection",
        "sections": [
            ("Objective", "Implement K-Means clustering, Elbow method selection, Silhouette evaluation, PCA dimension reduction, and Isolation Forest anomaly detection."),
            ("Clustering & Isolation Forest", "```python\nfrom src.anomaly.detector import IsolationForestDetector\n```")
        ]
    },
    {
        "filename": "08_neural_network.ipynb",
        "title": "08 — Structured Data Neural Networks for Failure Prediction",
        "sections": [
            ("Objective", "Design and train multi-layer dense neural networks for failure prediction using ReLU, Dropout regularization, and Early Stopping."),
            ("Neural Network", "```python\n# Keras / TensorFlow Dense Architecture\n```")
        ]
    },
    {
        "filename": "09_nlp.ipynb",
        "title": "09 — NLP Technician Report Classification & Cosine Similarity",
        "sections": [
            ("Objective", "Preprocess technician text reports, extract TF-IDF keywords, classify issue categories, and retrieve similar historical cases via Cosine Similarity."),
            ("NLP Search", "```python\nfrom src.nlp.similarity import ReportSimilaritySearch\n```")
        ]
    },
    {
        "filename": "10_computer_vision.ipynb",
        "title": "10 — Computer Vision Component Inspection & Defect Classification",
        "sections": [
            ("Objective", "Classify industrial equipment surface defects (Corrosion, Crack, Leak, Damage), evaluate confidence thresholds, and trigger inspection warnings."),
            ("Vision Inspection", "```python\nfrom src.vision.predict import ImageInspectionPredictor\n```")
        ]
    }
]

for config in notebook_configs:
    cells = []
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [f"# {config['title']}\n"]
    })
    for sec_title, code_str in config["sections"]:
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"## {sec_title}\n"]
        })
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [code_str]
        })

    nb_content = {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    nb_path = NOTEBOOKS_DIR / config["filename"]
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb_content, f, indent=2)

print("Created 10 Jupyter Notebooks in notebooks/")
