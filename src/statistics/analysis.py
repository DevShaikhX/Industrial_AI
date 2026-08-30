import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, Tuple, List
from src.utils.config import SENSOR_THRESHOLDS
from src.utils.logger import get_logger

logger = get_logger("StatisticsAnalysis")

class StatisticalAnalyzer:
    """Comprehensive statistical, mathematical, and hypothesis testing module for IndustrialAI."""

    def __init__(self, thresholds: Dict[str, Dict[str, float]] = SENSOR_THRESHOLDS):
        self.thresholds = thresholds

    def compute_descriptive_stats(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Calculates descriptive statistics: mean, median, mode, variance, std, quartiles, IQR, skewness."""
        logger.info(f"Computing descriptive statistics for {columns}...")
        results = []

        for col in columns:
            if col in df.columns:
                series = df[col].dropna()
                mean_val = series.mean()
                median_val = series.median()
                mode_val = series.mode().iloc[0] if not series.mode().empty else np.nan
                var_val = series.var()
                std_val = series.std()
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr_val = q3 - q1
                skew_val = series.skew()
                min_val = series.min()
                max_val = series.max()

                results.append({
                    "Feature": col,
                    "Mean": round(mean_val, 2),
                    "Median": round(median_val, 2),
                    "Mode": round(mode_val, 2),
                    "Std Dev": round(std_val, 2),
                    "Variance": round(var_val, 2),
                    "Min": round(min_val, 2),
                    "Q1 (25%)": round(q1, 2),
                    "Q3 (75%)": round(q3, 2),
                    "IQR": round(iqr_val, 2),
                    "Max": round(max_val, 2),
                    "Skewness": round(skew_val, 2)
                })

        return pd.DataFrame(results)

    def calculate_probabilities(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculates empirical baseline and conditional probabilities from actual project sensor records."""
        logger.info("Calculating empirical probabilities...")

        total_obs = len(df)
        if total_obs == 0 or "failure" not in df.columns:
            return {}

        p_failure = float((df["failure"] == 1).mean())

        # High vibration condition (vibration > warning threshold or 75th percentile)
        high_vib_thresh = self.thresholds.get("vibration", {}).get("warning", 5.5)
        high_vib_mask = df["vibration"] > high_vib_thresh
        p_high_vib = float(high_vib_mask.mean())

        high_vib_and_fail = ((high_vib_mask) & (df["failure"] == 1)).sum()
        p_fail_given_high_vib = float(high_vib_and_fail / max(1, high_vib_mask.sum()))

        # High temperature condition
        high_temp_thresh = self.thresholds.get("temperature", {}).get("warning", 85.0)
        high_temp_mask = df["temperature"] > high_temp_thresh
        p_high_temp = float(high_temp_mask.mean())

        high_temp_and_fail = ((high_temp_mask) & (df["failure"] == 1)).sum()
        p_fail_given_high_temp = float(high_temp_and_fail / max(1, high_temp_mask.sum()))

        return {
            "P(Failure)": round(p_failure, 4),
            "P(High Vibration)": round(p_high_vib, 4),
            "P(Failure | High Vibration)": round(p_fail_given_high_vib, 4),
            "P(High Temperature)": round(p_high_temp, 4),
            "P(Failure | High Temperature)": round(p_fail_given_high_temp, 4)
        }

    def compute_correlation_and_covariance(self, df: pd.DataFrame, columns: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Calculates covariance and Pearson/Spearman correlation matrices."""
        logger.info("Computing correlation and covariance matrices...")
        sub_df = df[columns].dropna()
        cov_matrix = sub_df.cov()
        corr_matrix = sub_df.corr(method="pearson")
        return cov_matrix, corr_matrix

    def perform_hypothesis_testing(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Performs two statistical hypothesis tests:
        1. Two-sample t-test: Failed vs Non-Failed machines vibration.
        2. Chi-square test: Machine Type vs Failure Type.
        """
        logger.info("Executing hypothesis tests...")
        results = {}

        # Test 1: Independent t-test on Vibration
        if "failure" in df.columns and "vibration" in df.columns:
            failed_vib = df[df["failure"] == 1]["vibration"].dropna()
            normal_vib = df[df["failure"] == 0]["vibration"].dropna()

            t_stat, p_val = stats.ttest_ind(failed_vib, normal_vib, equal_var=False)
            results["t_test_vibration"] = {
                "research_question": "Do machines that fail exhibit significantly higher vibration than normal machines?",
                "H0": "Mean vibration of failed machines is equal to non-failed machines.",
                "H1": "Mean vibration of failed machines is significantly higher than non-failed machines.",
                "test_statistic": float(t_stat),
                "p_value": float(p_val),
                "alpha": 0.05,
                "statistically_significant": bool(p_val < 0.05),
                "conclusion": "Reject H0: Failed machines show significantly higher average vibration." if p_val < 0.05 else "Fail to reject H0."
            }

        # Test 2: Chi-Square Test of Independence
        if "machine_type" in df.columns and "failure_type" in df.columns:
            contingency_table = pd.crosstab(df["machine_type"], df["failure_type"])
            chi2, p_val, dof, _ = stats.chi2_contingency(contingency_table)

            results["chi2_machine_failure"] = {
                "research_question": "Is failure category dependent on machine type?",
                "H0": "Failure type and machine type are independent.",
                "H1": "Failure type depends on machine type.",
                "chi2_statistic": float(chi2),
                "p_value": float(p_val),
                "degrees_of_freedom": int(dof),
                "alpha": 0.05,
                "statistically_significant": bool(p_val < 0.05),
                "conclusion": "Reject H0: Failure types vary significantly across machine types." if p_val < 0.05 else "Fail to reject H0."
            }

        return results

    @staticmethod
    def demonstrate_linear_algebra() -> Dict[str, Any]:
        """Demonstrates fundamental Linear Algebra operations using NumPy."""
        # 1. Vectors
        v1 = np.array([75.5, 4.2, 3.1])   # [temp, vib, press]
        v2 = np.array([0.4, 0.4, 0.2])    # weights

        # Dot product
        dot_product = float(np.dot(v1, v2))

        # 2. Matrices (Feature matrix X and weight matrix W)
        X = np.array([
            [75.0, 3.5, 2.8],
            [92.0, 7.1, 4.5],
            [60.0, 1.2, 2.0]
        ])
        W = np.array([
            [0.05],
            [0.12],
            [0.08]
        ])

        # Matrix Multiplication: Y = X * W
        Y = np.matmul(X, W)

        # Matrix Transpose & Norm
        X_transpose = X.T
        matrix_norm = float(np.linalg.norm(X))

        return {
            "vector_v1": v1.tolist(),
            "vector_v2": v2.tolist(),
            "dot_product": round(dot_product, 4),
            "matrix_X": X.tolist(),
            "matrix_W": W.tolist(),
            "matrix_multiplication_Y": Y.tolist(),
            "matrix_X_transpose": X_transpose.tolist(),
            "frobenius_norm": round(matrix_norm, 4)
        }

    @staticmethod
    def demonstrate_gradient_descent(lr: float = 0.01, iterations: int = 100) -> Dict[str, Any]:
        """Demonstrates Gradient Descent optimization on linear regression cost function."""
        np.random.seed(42)
        # Synthetic single feature (Vibration) -> Target (Failure Risk Score)
        X = np.random.uniform(1.0, 8.0, 200)
        y = 12.0 * X + 5.0 + np.random.normal(0, 2.0, 200)

        # Initialize parameters w (slope) and b (intercept)
        w = 0.0
        b = 0.0
        n = float(len(X))
        cost_history = []

        for i in range(iterations):
            y_pred = w * X + b
            error = y_pred - y
            cost = float(np.mean(error ** 2) / 2.0)
            cost_history.append(cost)

            # Gradients
            dw = (1.0 / n) * np.sum(error * X)
            db = (1.0 / n) * np.sum(error)

            # Parameter Updates
            w = w - lr * dw
            b = b - lr * db

        return {
            "initial_w": 0.0,
            "final_w": round(float(w), 4),
            "initial_b": 0.0,
            "final_b": round(float(b), 4),
            "cost_history": [round(c, 4) for c in cost_history[::10]],
            "final_cost": round(cost_history[-1], 4)
        }
