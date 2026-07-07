"""
AdaptiveLLM-DS — Explainability Service

Integrates SHAP for feature importance computation and provides
natural-language translations of model explanations.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.models.schemas import FeatureImportance

logger = logging.getLogger(__name__)


class ExplainerService:
    """
    Computes SHAP-based feature explanations and translates them
    into human-readable, business-language insights.
    """

    def explain(
        self,
        model_pipeline: Any,
        X: pd.DataFrame,
        feature_names: list[str] | None = None,
        max_features: int = 15,
    ) -> list[FeatureImportance]:
        """
        Compute SHAP values for the model and return feature importances.

        Falls back to built-in feature importance if SHAP is unavailable.
        """
        try:
            return self._shap_explain(model_pipeline, X, feature_names, max_features)
        except Exception as exc:
            logger.warning("SHAP explanation failed: %s — using model-native importances", exc)
            return self._fallback_explain(model_pipeline, feature_names, max_features)

    def _shap_explain(
        self,
        model_pipeline: Any,
        X: pd.DataFrame,
        feature_names: list[str] | None,
        max_features: int,
    ) -> list[FeatureImportance]:
        """Compute SHAP values using the appropriate explainer."""
        import shap

        model = model_pipeline.named_steps["model"]
        preprocessor = model_pipeline.named_steps["preprocessor"]

        # Transform features
        X_transformed = preprocessor.transform(X)

        # Get feature names
        try:
            names = preprocessor.get_feature_names_out().tolist()
        except Exception:
            names = feature_names or [f"feature_{i}" for i in range(X_transformed.shape[1])]

        # Choose explainer based on model type
        if hasattr(model, "feature_importances_"):
            # Tree-based models → TreeExplainer (fast)
            explainer = shap.TreeExplainer(model)
            # Use a sample for speed
            sample_size = min(200, X_transformed.shape[0])
            if hasattr(X_transformed, "iloc"):
                X_sample = X_transformed.iloc[:sample_size]
            else:
                X_sample = X_transformed[:sample_size]
            shap_values = explainer.shap_values(X_sample)
        else:
            # Linear / other models → KernelExplainer
            sample_size = min(50, X_transformed.shape[0])
            if hasattr(X_transformed, "iloc"):
                X_sample = X_transformed.iloc[:sample_size]
            else:
                X_sample = X_transformed[:sample_size]

            background = shap.sample(X_sample, min(20, len(X_sample)))
            explainer = shap.KernelExplainer(model.predict, background)
            shap_values = explainer.shap_values(X_sample)

        # Handle multi-class SHAP values
        if isinstance(shap_values, list):
            # For multi-class, average across classes
            shap_values = np.abs(np.array(shap_values)).mean(axis=0)

        # Compute mean absolute SHAP values per feature
        mean_shap = np.abs(shap_values).mean(axis=0)

        # Build feature importance list
        pairs = list(zip(names[:len(mean_shap)], mean_shap))
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)

        results = []
        for name, shap_val in pairs[:max_features]:
            explanation = self._generate_explanation(name, float(shap_val))
            results.append(
                FeatureImportance(
                    feature_name=name,
                    importance_score=round(float(shap_val), 6),
                    shap_value=round(float(shap_val), 6),
                    explanation=explanation,
                )
            )

        logger.info("SHAP explanation computed for %d features", len(results))
        return results

    def _fallback_explain(
        self,
        model_pipeline: Any,
        feature_names: list[str] | None,
        max_features: int,
    ) -> list[FeatureImportance]:
        """Fallback: use model's built-in feature_importances_."""
        model = model_pipeline.named_steps["model"]
        preprocessor = model_pipeline.named_steps["preprocessor"]

        try:
            names = preprocessor.get_feature_names_out().tolist()
        except Exception:
            names = feature_names or []

        importances = None
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_).flatten()

        if importances is None:
            return []

        pairs = list(zip(names[:len(importances)], importances))
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)

        return [
            FeatureImportance(
                feature_name=name,
                importance_score=round(float(score), 6),
                explanation=self._generate_explanation(name, float(score)),
            )
            for name, score in pairs[:max_features]
        ]

    @staticmethod
    def _generate_explanation(feature_name: str, importance: float) -> str:
        """Generate a simple natural-language explanation for a feature."""
        # Clean up feature names from preprocessor
        clean_name = feature_name
        for prefix in ("num__", "cat__"):
            if clean_name.startswith(prefix):
                clean_name = clean_name[len(prefix):]

        if importance > 0.1:
            return f"'{clean_name}' is a **strong predictor** — it has a significant impact on the model's decisions."
        elif importance > 0.05:
            return f"'{clean_name}' has a **moderate influence** on predictions."
        elif importance > 0.01:
            return f"'{clean_name}' has a **minor but measurable** effect on the outcome."
        else:
            return f"'{clean_name}' has **minimal impact** on the model's predictions."
