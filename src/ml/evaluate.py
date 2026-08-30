import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance
from src.utils.logger import get_logger

logger = get_logger("MLEvaluator")

class ModelEvaluator:
    """Evaluates classification models and provides model explainability metrics."""

    @staticmethod
    def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray, model_name: str = "Model") -> Dict[str, Any]:
        """Calculates classification metrics dynamically without hardcoded values."""
        logger.info(f"Evaluating model: {model_name}...")
        y_pred = model.predict(X_test)
        
        # Probabilities if available
        y_prob = None
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                y_prob = y_prob[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        # ROC-AUC & PR-AUC
        roc_auc = None
        pr_auc = None
        if y_prob is not None and len(np.unique(y_test)) == 2:
            try:
                roc_auc = roc_auc_score(y_test, y_prob)
                pr_auc = average_precision_score(y_test, y_prob)
            except Exception as e:
                logger.warning(f"Could not compute ROC/PR AUC for {model_name}: {e}")

        conf_matrix = confusion_matrix(y_test, y_pred).tolist()

        return {
            "model_name": model_name,
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
            "pr_auc": round(float(pr_auc), 4) if pr_auc is not None else None,
            "confusion_matrix": conf_matrix,
            "classification_report": classification_report(y_test, y_pred, zero_division=0, output_dict=True)
        }

    @staticmethod
    def get_feature_importance(model: Any, feature_names: List[str]) -> pd.DataFrame:
        """Extracts feature importances (for tree models) or linear coefficients."""
        importance = None
        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = model.coef_
            importance = np.abs(coef[0]) if coef.ndim == 2 else np.abs(coef)

        if importance is not None and len(importance) == len(feature_names):
            df_imp = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance
            }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
            return df_imp
        
        return pd.DataFrame(columns=["Feature", "Importance"])

    @staticmethod
    def get_permutation_importance(model: Any, X_test: np.ndarray, y_test: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
        """Calculates model-agnostic Permutation Importance."""
        logger.info("Computing permutation importances...")
        result = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
        df_perm = pd.DataFrame({
            "Feature": feature_names,
            "Importance_Mean": result.importances_mean,
            "Importance_Std": result.importances_std
        }).sort_values(by="Importance_Mean", ascending=False).reset_index(drop=True)
        return df_perm
