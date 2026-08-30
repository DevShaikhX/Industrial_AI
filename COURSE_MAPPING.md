# Course Mapping Document — IndustrialAI

This document maps every core topic from the Data Science & Machine Learning course syllabus directly to its implementation in the IndustrialAI codebase and educational notebooks.

| Course Topic | Codebase Implementation | Educational Notebook |
| :--- | :--- | :--- |
| **Python Variables & Datatypes** | `src/utils/config.py`, `database/models.py` | `notebooks/01_python_foundations.ipynb` |
| **Conditional Statements** | `src/services/prediction_service.py` (`MaintenanceDecisionEngine`) | `notebooks/01_python_foundations.ipynb` |
| **Loops & Iterations** | `src/data/generator.py`, `src/statistics/analysis.py` | `notebooks/01_python_foundations.ipynb` |
| **Functions & Modules** | `src/utils/helpers.py`, `src/utils/logger.py` | `notebooks/01_python_foundations.ipynb` |
| **Object-Oriented Programming (OOP)** | `IndustrialDataGenerator`, `DataCleaner`, `ModelTrainer` | `notebooks/01_python_foundations.ipynb` |
| **NumPy Numerical Calculation** | `src/statistics/analysis.py` (`demonstrate_linear_algebra`) | `notebooks/04_statistics.ipynb` |
| **Pandas Data Processing** | `src/data/loader.py`, `src/data/cleaner.py` | `notebooks/02_data_cleaning.ipynb` |
| **Data Cleaning & Imputation** | `src/data/cleaner.py` (Median/Mode/Ffill imputation) | `notebooks/02_data_cleaning.ipynb` |
| **Outlier & Duplicate Analysis** | `src/data/validator.py`, `src/data/cleaner.py` (IQR/Z-Score) | `notebooks/02_data_cleaning.ipynb` |
| **Exploratory Data Analysis (EDA)**| `app/pages/06_Industrial_Analytics.py` | `notebooks/03_eda.ipynb` |
| **Descriptive Statistics** | `src/statistics/analysis.py` (`compute_descriptive_stats`) | `notebooks/04_statistics.ipynb` |
| **Probability & Distributions** | `src/statistics/analysis.py` (`calculate_probabilities`) | `notebooks/04_statistics.ipynb` |
| **Correlation & Covariance** | `src/statistics/analysis.py` (`compute_correlation_and_covariance`) | `notebooks/04_statistics.ipynb` |
| **Hypothesis Testing** | `src/statistics/analysis.py` (t-test and Chi-square test) | `notebooks/04_statistics.ipynb` |
| **Linear Algebra & Optimization** | `src/statistics/analysis.py` (Matrix operations, Gradient Descent) | `notebooks/04_statistics.ipynb` |
| **Feature Engineering** | `src/features/engineering.py` (Rolling stats, temporal features) | `notebooks/05_feature_engineering.ipynb` |
| **Supervised Machine Learning** | `src/ml/train.py`, `src/ml/models.py` (Logistic Regression, KNN, SVM, RF, GB, XGBoost) | `notebooks/06_supervised_ml.ipynb` |
| **Multi-Model Comparison** | `app/pages/09_ML_Comparison.py` | `notebooks/06_supervised_ml.ipynb` |
| **Unsupervised Clustering** | `src/ml/models.py` (`ClusteringPipeline` - K-Means, PCA) | `notebooks/07_unsupervised_ml.ipynb` |
| **Anomaly Detection** | `src/anomaly/detector.py` (`IsolationForestDetector`) | `notebooks/07_unsupervised_ml.ipynb` |
| **Neural Networks / Deep Learning**| `src/ml/models.py` | `notebooks/08_neural_network.ipynb` |
| **Natural Language Processing (NLP)**| `src/nlp/` (TF-IDF Classifier, Keyword Extraction, Cosine Similarity) | `notebooks/09_nlp.ipynb` |
| **Computer Vision (CV)** | `src/vision/` (Image Preprocessor, Defect Classifier, Confidence Warning) | `notebooks/10_computer_vision.ipynb` |
| **Streamlit Web Application** | `app/Home.py` and 12 pages in `app/pages/` | N/A |
