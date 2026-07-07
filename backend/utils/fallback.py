"""
AdaptiveLLM-DS — Rule-Based Fallback Selector

Deterministic model selection based on dataset metadata heuristics.
Used when the LLM is unavailable or as a fast sanity-check baseline.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.models.schemas import DatasetMetadata, ModelRecommendation, TaskType

logger = logging.getLogger(__name__)


# ── Rule tables ────────────────────────────────────────────────────────

_CLASSIFICATION_RULES: list[dict[str, Any]] = [
    {
        "model_name": "LGBMClassifier",
        "model_family": "ensemble",
        "rationale": "LightGBM handles mixed feature types, missing values, and high-cardinality categoricals natively. Fast training even on large datasets.",
        "pros": ["Handles missing values natively", "Fast training speed", "Good out-of-box accuracy"],
        "cons": ["May overfit on very small datasets"],
        "hyperparameters": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": -1, "num_leaves": 31},
        "conditions": lambda m: m.num_rows > 1000,
    },
    {
        "model_name": "XGBClassifier",
        "model_family": "ensemble",
        "rationale": "XGBoost is a robust gradient-boosting framework with excellent regularization. Strong performance across diverse classification tasks.",
        "pros": ["Strong regularization", "Widely used and well-documented", "Handles imbalanced data well"],
        "cons": ["Slower than LightGBM on very large datasets"],
        "hyperparameters": {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "subsample": 0.8},
        "conditions": lambda m: True,
    },
    {
        "model_name": "RandomForestClassifier",
        "model_family": "ensemble",
        "rationale": "Random Forest is an excellent general-purpose classifier that's resistant to overfitting and requires minimal tuning.",
        "pros": ["Resistant to overfitting", "No feature scaling needed", "Handles non-linear relationships"],
        "cons": ["Slower prediction time", "Large model size"],
        "hyperparameters": {"n_estimators": 200, "max_depth": None, "min_samples_split": 5},
        "conditions": lambda m: True,
    },
    {
        "model_name": "LogisticRegression",
        "model_family": "linear",
        "rationale": "Logistic Regression provides a strong interpretable baseline. Well-suited when features have linear relationships with the target.",
        "pros": ["Highly interpretable", "Fast training", "Probabilistic output"],
        "cons": ["Assumes linear decision boundary", "Sensitive to feature scaling"],
        "hyperparameters": {"C": 1.0, "max_iter": 1000, "solver": "lbfgs"},
        "conditions": lambda m: m.numeric_columns > m.categorical_columns,
    },
]

_REGRESSION_RULES: list[dict[str, Any]] = [
    {
        "model_name": "LGBMRegressor",
        "model_family": "ensemble",
        "rationale": "LightGBM handles regression tasks efficiently with native support for missing values and categorical features.",
        "pros": ["Fast training", "Handles missing values", "Good out-of-box performance"],
        "cons": ["May overfit on small datasets"],
        "hyperparameters": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": -1},
        "conditions": lambda m: m.num_rows > 500,
    },
    {
        "model_name": "XGBRegressor",
        "model_family": "ensemble",
        "rationale": "XGBoost provides strong regression performance with built-in regularization to prevent overfitting.",
        "pros": ["Strong regularization", "Robust to outliers with Huber loss", "Feature importance"],
        "cons": ["Requires more tuning than simpler models"],
        "hyperparameters": {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6},
        "conditions": lambda m: True,
    },
    {
        "model_name": "Ridge",
        "model_family": "linear",
        "rationale": "Ridge regression is a strong linear baseline with L2 regularization. Ideal when features have moderate multicollinearity.",
        "pros": ["Fast and interpretable", "Handles multicollinearity", "Stable predictions"],
        "cons": ["Assumes linear relationships"],
        "hyperparameters": {"alpha": 1.0},
        "conditions": lambda m: True,
    },
    {
        "model_name": "RandomForestRegressor",
        "model_family": "ensemble",
        "rationale": "Random Forest captures non-linear relationships without explicit feature engineering.",
        "pros": ["No feature scaling needed", "Handles non-linearity", "Feature importance"],
        "cons": ["Large model size", "Cannot extrapolate beyond training range"],
        "hyperparameters": {"n_estimators": 200, "max_depth": None},
        "conditions": lambda m: True,
    },
]

_CLUSTERING_RULES: list[dict[str, Any]] = [
    {
        "model_name": "KMeans",
        "model_family": "clustering",
        "rationale": "K-Means is the standard clustering algorithm. Fast, scalable, and works well with spherical clusters.",
        "pros": ["Fast and scalable", "Easy to interpret", "Works well with Silhouette scoring"],
        "cons": ["Requires specifying k", "Assumes spherical clusters"],
        "hyperparameters": {"n_clusters": 5, "n_init": 10, "max_iter": 300},
        "conditions": lambda m: True,
    },
    {
        "model_name": "DBSCAN",
        "model_family": "clustering",
        "rationale": "DBSCAN discovers clusters of arbitrary shape and identifies outliers. Does not require specifying the number of clusters.",
        "pros": ["No need to specify k", "Finds arbitrary cluster shapes", "Identifies outliers"],
        "cons": ["Sensitive to eps parameter", "Struggles with varying density"],
        "hyperparameters": {"eps": 0.5, "min_samples": 5},
        "conditions": lambda m: m.num_rows < 50000,
    },
    {
        "model_name": "AgglomerativeClustering",
        "model_family": "clustering",
        "rationale": "Hierarchical clustering produces a dendrogram, useful for understanding cluster structure at multiple levels.",
        "pros": ["Produces dendrogram", "No initialization sensitivity", "Various linkage options"],
        "cons": ["Not scalable to very large datasets"],
        "hyperparameters": {"n_clusters": 5, "linkage": "ward"},
        "conditions": lambda m: m.num_rows < 20000,
    },
]

_ANOMALY_RULES: list[dict[str, Any]] = [
    {
        "model_name": "IsolationForest",
        "model_family": "ensemble",
        "rationale": "Isolation Forest is the gold standard for unsupervised anomaly detection. It isolates anomalies by random partitioning.",
        "pros": ["Scales well", "No assumptions about data distribution", "Fast"],
        "cons": ["Contamination parameter needs tuning"],
        "hyperparameters": {"n_estimators": 200, "contamination": 0.05, "random_state": 42},
        "conditions": lambda m: True,
    },
    {
        "model_name": "XGBClassifier",
        "model_family": "ensemble",
        "rationale": "For labeled anomaly detection, cost-sensitive XGBoost handles extreme class imbalance via scale_pos_weight.",
        "pros": ["Handles imbalance natively", "Strong accuracy", "Feature importance"],
        "cons": ["Requires labeled data"],
        "hyperparameters": {"n_estimators": 300, "scale_pos_weight": 10, "max_depth": 6},
        "conditions": lambda m: True,
    },
]

_RULES_MAP: dict[str, list[dict[str, Any]]] = {
    TaskType.CLASSIFICATION.value: _CLASSIFICATION_RULES,
    TaskType.REGRESSION.value: _REGRESSION_RULES,
    TaskType.CLUSTERING.value: _CLUSTERING_RULES,
    TaskType.TIME_SERIES.value: _REGRESSION_RULES,  # reuse regression models
    TaskType.ANOMALY_DETECTION.value: _ANOMALY_RULES,
}


def fallback_recommend(
    metadata: DatasetMetadata,
    task_type: str,
    top_k: int = 5,
) -> list[ModelRecommendation]:
    """
    Generate deterministic model recommendations using rule-based heuristics.

    Parameters
    ----------
    metadata : DatasetMetadata
        Structural metadata of the dataset.
    task_type : str
        The ML task type.
    top_k : int
        Maximum number of recommendations.

    Returns
    -------
    list[ModelRecommendation]
        Ranked list of model recommendations.
    """
    rules = _RULES_MAP.get(task_type, _CLASSIFICATION_RULES)
    results: list[ModelRecommendation] = []

    for i, rule in enumerate(rules):
        if len(results) >= top_k:
            break
        # Check conditions
        if rule["conditions"](metadata):
            score = round(max(0.5, 1.0 - i * 0.1), 2)
            results.append(
                ModelRecommendation(
                    rank=len(results) + 1,
                    model_name=rule["model_name"],
                    model_family=rule["model_family"],
                    score=score,
                    rationale=rule["rationale"],
                    pros=rule["pros"],
                    cons=rule["cons"],
                    suggested_hyperparameters=rule["hyperparameters"],
                    estimated_training_time="< 60 seconds" if metadata.num_rows < 50000 else "1-5 minutes",
                )
            )

    logger.info("Fallback selector produced %d recommendations for task=%s", len(results), task_type)
    return results
