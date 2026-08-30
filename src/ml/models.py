import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from src.utils.logger import get_logger

logger = get_logger("MLModels")

# Optional XGBoost import handling
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from sklearn.linear_model import LogisticRegression, SGDClassifier

def get_supervised_models(random_seed: int = 42) -> Dict[str, Any]:
    """Returns dictionary of initialized baseline ML classifier models."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=random_seed, class_weight="balanced"),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Support Vector Machine": SGDClassifier(loss="log_loss", random_state=random_seed, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=10, random_state=random_seed, class_weight="balanced", n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=50, max_depth=5, random_state=random_seed)
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(n_estimators=50, max_depth=5, random_state=random_seed, eval_metric="logloss")

    return models

class ClusteringPipeline:
    """K-Means clustering, Elbow method, Silhouette score analysis, and PCA dimension reduction."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def fit_kmeans(self, X: np.ndarray, n_clusters: int = 4) -> Tuple[KMeans, np.ndarray, float]:
        """Fits K-Means algorithm and calculates silhouette score."""
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(X)
        score = float(silhouette_score(X, labels)) if len(np.unique(labels)) > 1 else 0.0
        return kmeans, labels, score

    def compute_elbow_curve(self, X: np.ndarray, max_k: int = 8) -> Tuple[List[int], List[float]]:
        """Computes K vs Inertia curve for Elbow method selection."""
        k_values = list(range(2, max_k + 1))
        inertias = []
        for k in k_values:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            km.fit(X)
            inertias.append(float(km.inertia_))
        return k_values, inertias

    def apply_pca(self, X: np.ndarray, n_components: int = 3) -> Tuple[np.ndarray, List[float]]:
        """Applies PCA dimensionality reduction for 2D/3D visualization."""
        pca = PCA(n_components=n_components, random_state=self.random_state)
        X_pca = pca.fit_transform(X)
        explained_variance = [float(v) for v in pca.explained_variance_ratio_]
        return X_pca, explained_variance
