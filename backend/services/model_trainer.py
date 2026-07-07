"""
AdaptiveLLM-DS — Model Trainer Service

Orchestrates the full ML training pipeline:
1. Preprocessing (imputation, encoding, scaling)
2. Model training with Scikit-learn / XGBoost / LightGBM
3. Optuna hyperparameter optimization
4. Cross-validation and evaluation
5. SHAP explainability
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from backend.models.schemas import (
    FeatureImportance,
    TaskType,
    TrainingMetrics,
)

logger = logging.getLogger(__name__)

# ── Model Registry ─────────────────────────────────────────────────────

_MODEL_REGISTRY: dict[str, type] = {
    # Classification
    "RandomForestClassifier": RandomForestClassifier,
    "LogisticRegression": LogisticRegression,
    "GradientBoostingClassifier": GradientBoostingClassifier,
    "AdaBoostClassifier": AdaBoostClassifier,
    "KNeighborsClassifier": KNeighborsClassifier,
    "ExtraTreesClassifier": ExtraTreesClassifier,
    "SVC": SVC,
    # Regression
    "RandomForestRegressor": RandomForestRegressor,
    "Ridge": Ridge,
    "Lasso": Lasso,
    "ElasticNet": ElasticNet,
    "GradientBoostingRegressor": GradientBoostingRegressor,
    "ExtraTreesRegressor": ExtraTreesRegressor,
    "SVR": SVR,
    # Anomaly detection
    "IsolationForest": IsolationForest,
}

# Try to register XGBoost / LightGBM
try:
    from xgboost import XGBClassifier, XGBRegressor

    _MODEL_REGISTRY["XGBClassifier"] = XGBClassifier
    _MODEL_REGISTRY["XGBRegressor"] = XGBRegressor
except ImportError:
    logger.info("XGBoost not installed — XGB models unavailable")

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    _MODEL_REGISTRY["LGBMClassifier"] = LGBMClassifier
    _MODEL_REGISTRY["LGBMRegressor"] = LGBMRegressor
except ImportError:
    logger.info("LightGBM not installed — LGBM models unavailable")


class ModelTrainer:
    """
    Trains an ML model on a dataset with automatic preprocessing,
    optional Optuna HPO, cross-validation, and metrics computation.
    """

    def train(
        self,
        df: pd.DataFrame,
        target_column: str,
        model_name: str,
        task_type: TaskType,
        hyperparameters: dict[str, Any] | None = None,
        use_optuna: bool = True,
        optuna_n_trials: int = 50,
        cv_folds: int = 5,
    ) -> dict[str, Any]:
        """
        Execute the full training pipeline.

        Returns a dict with keys: metrics, feature_importances,
        best_hyperparameters, training_time_seconds, model.
        """
        start = time.perf_counter()

        # ── Validate ───────────────────────────────────────────────
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")

        if model_name not in _MODEL_REGISTRY:
            available = ", ".join(sorted(_MODEL_REGISTRY.keys()))
            raise ValueError(f"Unknown model '{model_name}'. Available: {available}")

        # ── Separate features and target ───────────────────────────
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Encode target if categorical
        label_encoder = None
        if task_type in (TaskType.CLASSIFICATION, TaskType.ANOMALY_DETECTION):
            if y.dtype == object or y.dtype.name == "category":
                label_encoder = LabelEncoder()
                y = pd.Series(label_encoder.fit_transform(y), name=target_column)

        # ── Build preprocessor ─────────────────────────────────────
        numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        # Drop columns that are likely IDs (high cardinality)
        cat_filtered = [
            c for c in categorical_cols if X[c].nunique() < 50
        ]
        drop_cols = [c for c in categorical_cols if c not in cat_filtered]
        if drop_cols:
            logger.info("Dropping high-cardinality columns: %s", drop_cols)
            X = X.drop(columns=drop_cols)
            categorical_cols = cat_filtered

        # Drop datetime columns (not directly usable)
        dt_cols = X.select_dtypes(include=["datetime64"]).columns.tolist()
        if dt_cols:
            X = X.drop(columns=dt_cols)

        transformers = []
        if numeric_cols:
            num_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            transformers.append(("num", num_pipeline, [c for c in numeric_cols if c in X.columns]))

        if categorical_cols:
            cat_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ])
            transformers.append(("cat", cat_pipeline, [c for c in categorical_cols if c in X.columns]))

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        # ── Optuna HPO ─────────────────────────────────────────────
        best_params = hyperparameters or {}
        if use_optuna and not hyperparameters:
            best_params = self._run_optuna(
                X, y, model_name, task_type, preprocessor, optuna_n_trials, cv_folds
            )

        # ── Build and train final model ────────────────────────────
        model_cls = _MODEL_REGISTRY[model_name]
        model = model_cls(**best_params)

        full_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42,
            stratify=y if task_type == TaskType.CLASSIFICATION else None,
        )

        full_pipeline.fit(X_train, y_train)
        y_pred = full_pipeline.predict(X_test)

        # ── Cross-validation ───────────────────────────────────────
        scoring = self._get_scoring(task_type)
        cv_scores = cross_val_score(
            full_pipeline, X, y, cv=cv_folds, scoring=scoring
        )

        # ── Metrics ────────────────────────────────────────────────
        metrics = self._compute_metrics(y_test, y_pred, task_type, cv_scores)

        # ── Feature importances ────────────────────────────────────
        feature_importances = self._extract_feature_importances(
            full_pipeline, X.columns.tolist(), model_name
        )

        elapsed = round(time.perf_counter() - start, 3)
        logger.info("Training complete: model=%s, time=%.3fs", model_name, elapsed)

        return {
            "metrics": metrics,
            "feature_importances": feature_importances,
            "best_hyperparameters": best_params,
            "training_time_seconds": elapsed,
            "model": full_pipeline,
            "label_encoder": label_encoder,
        }

    # ── Optuna HPO ─────────────────────────────────────────────────────

    def _run_optuna(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_name: str,
        task_type: TaskType,
        preprocessor: ColumnTransformer,
        n_trials: int,
        cv_folds: int,
    ) -> dict[str, Any]:
        """Run Optuna Bayesian hyperparameter optimization."""
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            logger.warning("Optuna not installed — skipping HPO")
            return {}

        scoring = self._get_scoring(task_type)

        def objective(trial):
            params = self._suggest_params(trial, model_name)
            model_cls = _MODEL_REGISTRY[model_name]
            model = model_cls(**params)
            pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])

            try:
                scores = cross_val_score(pipe, X, y, cv=cv_folds, scoring=scoring)
                return scores.mean()
            except Exception:
                return float("-inf")

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, timeout=300, show_progress_bar=False)

        logger.info("Optuna best value: %.4f (trial %d)", study.best_value, study.best_trial.number)
        return study.best_params

    @staticmethod
    def _suggest_params(trial, model_name: str) -> dict[str, Any]:
        """Suggest hyperparameters for Optuna based on model type."""
        params: dict[str, Any] = {}

        if model_name in ("RandomForestClassifier", "RandomForestRegressor"):
            params["n_estimators"] = trial.suggest_int("n_estimators", 50, 500)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 30)
            params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 20)
            params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 10)

        elif model_name in ("XGBClassifier", "XGBRegressor"):
            params["n_estimators"] = trial.suggest_int("n_estimators", 50, 500)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 12)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
            params["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
            params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.5, 1.0)
            params["verbosity"] = 0

        elif model_name in ("LGBMClassifier", "LGBMRegressor"):
            params["n_estimators"] = trial.suggest_int("n_estimators", 50, 500)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 15)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
            params["num_leaves"] = trial.suggest_int("num_leaves", 15, 127)
            params["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
            params["verbose"] = -1

        elif model_name in ("GradientBoostingClassifier", "GradientBoostingRegressor"):
            params["n_estimators"] = trial.suggest_int("n_estimators", 50, 300)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 10)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)

        elif model_name == "LogisticRegression":
            params["C"] = trial.suggest_float("C", 0.01, 100.0, log=True)
            params["max_iter"] = 1000
            params["solver"] = "lbfgs"

        elif model_name == "Ridge":
            params["alpha"] = trial.suggest_float("alpha", 0.01, 100.0, log=True)

        elif model_name == "IsolationForest":
            params["n_estimators"] = trial.suggest_int("n_estimators", 50, 300)
            params["contamination"] = trial.suggest_float("contamination", 0.01, 0.2)

        return params

    # ── Metrics ────────────────────────────────────────────────────────

    @staticmethod
    def _compute_metrics(
        y_true: pd.Series | np.ndarray,
        y_pred: np.ndarray,
        task_type: TaskType,
        cv_scores: np.ndarray,
    ) -> TrainingMetrics:
        """Compute metrics appropriate for the task type."""
        metrics = TrainingMetrics(
            cross_val_mean=round(float(cv_scores.mean()), 4),
            cross_val_std=round(float(cv_scores.std()), 4),
        )

        if task_type == TaskType.CLASSIFICATION:
            avg = "binary" if len(set(y_true)) == 2 else "weighted"
            metrics.accuracy = round(float(accuracy_score(y_true, y_pred)), 4)
            metrics.precision = round(float(precision_score(y_true, y_pred, average=avg, zero_division=0)), 4)
            metrics.recall = round(float(recall_score(y_true, y_pred, average=avg, zero_division=0)), 4)
            metrics.f1_score = round(float(f1_score(y_true, y_pred, average=avg, zero_division=0)), 4)

        elif task_type in (TaskType.REGRESSION, TaskType.TIME_SERIES):
            metrics.rmse = round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4)
            metrics.mae = round(float(mean_absolute_error(y_true, y_pred)), 4)
            metrics.r2_score = round(float(r2_score(y_true, y_pred)), 4)
            try:
                metrics.mape = round(float(mean_absolute_percentage_error(y_true, y_pred)), 4)
            except Exception:
                pass

        return metrics

    @staticmethod
    def _get_scoring(task_type: TaskType) -> str:
        """Return the appropriate scoring metric for cross-validation."""
        if task_type == TaskType.CLASSIFICATION:
            return "accuracy"
        elif task_type in (TaskType.REGRESSION, TaskType.TIME_SERIES):
            return "neg_root_mean_squared_error"
        return "accuracy"

    # ── Feature Importances ────────────────────────────────────────────

    @staticmethod
    def _extract_feature_importances(
        pipeline: Pipeline,
        original_columns: list[str],
        model_name: str,
    ) -> list[FeatureImportance]:
        """Extract feature importances from the trained model."""
        try:
            model = pipeline.named_steps["model"]
            preprocessor = pipeline.named_steps["preprocessor"]

            # Get transformed feature names
            try:
                feature_names = preprocessor.get_feature_names_out().tolist()
            except Exception:
                feature_names = original_columns

            # Extract importances
            importances = None
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif hasattr(model, "coef_"):
                importances = np.abs(model.coef_).flatten()

            if importances is None or len(importances) == 0:
                return []

            # Pair and sort
            pairs = list(zip(feature_names[:len(importances)], importances))
            pairs.sort(key=lambda x: abs(x[1]), reverse=True)

            return [
                FeatureImportance(
                    feature_name=name,
                    importance_score=round(float(score), 6),
                )
                for name, score in pairs[:20]  # Top 20
            ]

        except Exception as exc:
            logger.warning("Could not extract feature importances: %s", exc)
            return []
