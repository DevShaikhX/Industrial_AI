# IndustrialAI — Predictive Maintenance & Equipment Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)](https://streamlit.io/)

IndustrialAI is an educational, end-to-end industrial predictive maintenance and equipment intelligence platform. It monitors industrial machine fleets using telemetry sensor logs, maintenance history, technician reports, and machine component inspection images to predict failure probability, detect anomalies, classify failure types, and deliver actionable decision-support recommendations.

---

## 📌 Project Overview & Architecture

```
IndustrialAI Architecture Pipeline:

 Machines & Sensors
        ↓
  Data Generator / Database Layer (SQLite + SQLAlchemy)
        ↓
  Data Cleaner & Validator (Imputation, IQR/Z-score outlier detection)
        ↓
  EDA & Applied Statistics (Descriptive stats, Empirical probability, Hypothesis testing, Linear Algebra, Gradient Descent)
        ↓
  Feature Engineering (Sensor rolling stats, Temporal features, Maintenance history)
        ↓
  Multi-Model ML & Anomaly Pipeline (Logistic Regression, KNN, SVM, Random Forest, Gradient Boosting, XGBoost, K-Means, Isolation Forest)
        ↓
  NLP & Computer Vision Modules (TF-IDF Classifier + Cosine Similarity Search, Surface Defect Inspection)
        ↓
  Industrial Decision Engine (0-100 Health Score, Risk Level, Maintenance Priority, Actionable Recommendations)
        ↓
  Interactive 13-Page Streamlit Dashboard
```

---

## 🚀 Key Features

- **Dynamic 13-Page Streamlit Multi-Page App**:
  - `Home`: Fleet KPIs, failure rate, active machines, maintenance cost.
  - `01 Machine Overview`: Search, filter, and sort full machine inventory.
  - `02 Machine Monitoring`: Interactive Plotly time-series charts for sensor telemetry.
  - `03 Predict Failure`: On-demand risk level, 0-100 health score, and failure prediction.
  - `04 Anomaly Detection`: Isolation Forest abnormal sensor pattern identification.
  - `05 Maintenance History`: Cost tracking, downtime analysis, and technician logs.
  - `06 Industrial Analytics`: Plant-level utilization, failure type breakdown, scatter plots.
  - `07 NLP Reports`: Unstructured technician report classification and historical case lookup via TF-IDF + Cosine Similarity.
  - `08 Computer Vision`: Automated surface defect inspection (Normal, Corrosion, Crack, Surface Damage, Leak, Component Damage) with low-confidence warning flags.
  - `09 ML Model Comparison`: Dynamic leaderboard sorted by user-selected metric (Recall, Precision, F1, ROC-AUC, CV).
  - `10 Clustering`: K-Means clustering, Elbow method curve, Silhouette scores, 2D/3D PCA visualization.
  - `11 Statistics`: Descriptive statistics, conditional probabilities, covariance matrices, t-tests, Chi-square tests, NumPy linear algebra, and Gradient Descent optimization.
  - `12 Reports`: Plant-level summary export in CSV and JSON formats.

---

## 📦 Installation & Quickstart

```bash
# 1. Clone repository
git clone https://github.com/industrialai/industrialai.git
cd IndustrialAI

# 2. Create virtual environment
python -m venv .venv

# Windows activation
.venv\Scripts\activate

# 3. Install requirements
pip install -r requirements.txt

# 4. Generate synthetic dataset & seed SQLite database
python -m src.data.generator

# 5. Train Supervised ML Models
python -m src.ml.train

# 6. Launch Streamlit Application
streamlit run app/Home.py
```

---

## 🛡️ Educational Disclaimer & Safety Notice

Per guidelines, IndustrialAI is an **educational predictive maintenance prototype**. All failure probabilities, health scores, risk levels, and recommendations are presented as **decision-support signals** to assist human operators. They are NOT safety-critical autonomous control actions and must not replace qualified engineering inspection.
"# Industrial_AI" 
