import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple
from sklearn.model_selection import train_test_split, StratifiedKFold
from src.data.loader import DataLoader
from src.features.engineering import FeatureEngineer
from src.ml.preprocessing import build_preprocessing_pipeline
from src.ml.models import get_supervised_models
from src.ml.evaluate import ModelEvaluator
from src.utils.config import MODELS_DIR, RANDOM_SEED
from src.utils.helpers import save_artifact, save_json
from src.utils.logger import get_logger

logger = get_logger("MLTrain")

class ModelTrainer:
    """Trains, cross-validates, evaluates, and exports Supervised Machine Learning models."""

    def __init__(self, random_seed: int = RANDOM_SEED):
        self.random_seed = random_seed
        self.loader = DataLoader()
        self.engineer = FeatureEngineer()

    def run_training_pipeline(self) -> Dict[str, Any]:
        """Runs complete training, cross-validation, and evaluation workflow without hardcoding winners."""
        logger.info("Starting Supervised Machine Learning training pipeline...")
        
        # Load raw data
        raw_data = self.loader.load_all_raw()
        sensor_df = raw_data["sensor_readings"]
        maint_df = raw_data["maintenance"]
        machines_df = raw_data["machines"]

        # Feature Engineering
        df_feat = self.engineer.create_features(sensor_df, maint_df, machines_df)

        # Target and Feature column definition
        target_col = "failure"
        if target_col not in df_feat.columns:
            raise KeyError(f"Target column '{target_col}' not found in dataset.")

        numeric_features = [
            "temperature", "vibration", "pressure", "power_consumption", "tool_wear",
            "rolling_mean_temperature", "rolling_std_temperature",
            "rolling_mean_vibration", "rolling_std_vibration",
            "days_since_last_maintenance", "historical_downtime"
        ]
        categorical_features = ["machine_type"]

        # Filter available columns
        numeric_features = [c for c in numeric_features if c in df_feat.columns]
        categorical_features = [c for c in categorical_features if c in df_feat.columns]

        X = df_feat[numeric_features + categorical_features]
        y = df_feat[target_col].values

        # Leakage-safe Train / Test Split (Stratified on target)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=self.random_seed, stratify=y
        )

        # Build Preprocessing Pipeline
        preprocessor = build_preprocessing_pipeline(numeric_features, categorical_features)
        X_train_proc = preprocessor.fit_transform(X_train)
        X_test_proc = preprocessor.transform(X_test)

        # Save preprocessor artifact
        ml_model_dir = MODELS_DIR / "ml"
        ml_model_dir.mkdir(parents=True, exist_ok=True)
        save_artifact(preprocessor, ml_model_dir / "preprocessor.pkl")

        # Get Baseline Models
        models = get_supervised_models(random_seed=self.random_seed)
        evaluation_results = []
        trained_model_objects = {}

        for name, model in models.items():
            logger.info(f"Training model: {name}...")
            model.fit(X_train_proc, y_train)

            # Perform 5-Fold Stratified Cross Validation
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_seed)
            cv_scores = []
            for tr_idx, val_idx in skf.split(X_train_proc, y_train):
                X_tr, y_tr = X_train_proc[tr_idx], y_train[tr_idx]
                X_va, y_va = X_train_proc[val_idx], y_train[val_idx]
                m_clone = model.__class__(**model.get_params())
                m_clone.fit(X_tr, y_tr)
                cv_scores.append(m_clone.score(X_va, y_va))

            cv_mean = float(np.mean(cv_scores))
            cv_std = float(np.std(cv_scores))

            # Evaluate test set
            eval_metrics = ModelEvaluator.evaluate_model(model, X_test_proc, y_test, model_name=name)
            eval_metrics["cv_mean"] = round(cv_mean, 4)
            eval_metrics["cv_std"] = round(cv_std, 4)

            evaluation_results.append(eval_metrics)
            trained_model_objects[name] = model

            # Save model artifact
            safe_name = name.lower().replace(" ", "_")
            save_artifact(model, ml_model_dir / f"{safe_name}_model.pkl")

        # Save summary evaluation metrics to JSON
        save_json(evaluation_results, ml_model_dir / "model_comparison_results.json")
        logger.info(f"Training pipeline complete. Trained {len(models)} models.")

        return {
            "comparison": evaluation_results,
            "preprocessor": preprocessor,
            "feature_names": numeric_features + list(preprocessor.named_transformers_["cat"].named_steps["encoder"].get_feature_names_out(categorical_features))
        }

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run_training_pipeline()
