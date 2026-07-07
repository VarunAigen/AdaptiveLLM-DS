"""
AdaptiveLLM-DS — LLM Reasoning Engine Service

Orchestrates the LLM prompt chain: task classification → domain
detection → model ranking. Falls back to rule-based selection if
the LLM is unavailable.

Currently uses a lightweight HuggingFace pipeline for inference.
Swap in any LangChain-compatible LLM by updating llm/config.py.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from backend.models.schemas import (
    DatasetMetadata,
    ExpertiseLevel,
    ModelRecommendation,
    TaskType,
)
from backend.utils.fallback import fallback_recommend
from llm.config import get_llm_config
from llm.prompts.domain_detector import build_domain_detector_prompt
from llm.prompts.model_ranker import build_model_ranker_prompt
from llm.prompts.task_classifier import build_task_classifier_prompt

logger = logging.getLogger(__name__)

# ── Lazy-loaded LLM pipeline ──────────────────────────────────────────
_llm_pipeline = None
_llm_available = None  # None = not checked, True/False = known state


def _get_llm_pipeline():
    """Lazy-load the HuggingFace text-generation pipeline."""
    global _llm_pipeline, _llm_available

    if _llm_available is False:
        return None
    if _llm_pipeline is not None:
        return _llm_pipeline

    config = get_llm_config()

    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

        logger.info("Loading LLM model: %s", config.model_name)
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(config.model_name)

        _llm_pipeline = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=config.max_tokens,
            temperature=config.temperature,
            do_sample=True,
        )
        _llm_available = True
        logger.info("LLM model loaded successfully")
        return _llm_pipeline

    except Exception as exc:
        logger.warning("Failed to load LLM model: %s — using fallback", exc)
        _llm_available = False
        return None


def _call_llm(prompt: str) -> str | None:
    """Send a prompt to the LLM and return the raw text response."""
    pipe = _get_llm_pipeline()
    if pipe is None:
        return None

    try:
        results = pipe(prompt)
        if results and isinstance(results, list):
            return results[0].get("generated_text", "")
    except Exception as exc:
        logger.warning("LLM inference failed: %s", exc)

    return None


def _parse_json_response(text: str) -> Any:
    """Extract and parse JSON from an LLM response (tolerant of markdown fences)."""
    if not text:
        return None

    # Strip markdown code fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = text.rstrip("`")

    # Try to find JSON in the response
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = text.find(start_char)
        end = text.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue

    return None


# ── Public API ─────────────────────────────────────────────────────────


class LLMEngine:
    """
    Orchestrates the LLM reasoning chain for dataset analysis.

    Usage:
        engine = LLMEngine()
        task_type = engine.classify_task(metadata)
        domain = engine.detect_domain(metadata)
        recommendations = engine.recommend_models(metadata, task_type, domain)
    """

    def classify_task(
        self,
        metadata: DatasetMetadata,
        target_column: str | None = None,
    ) -> tuple[TaskType, float, str]:
        """
        Classify the ML task type for a dataset.

        Returns
        -------
        tuple[TaskType, confidence, reasoning]
        """
        prompt = build_task_classifier_prompt(metadata, target_column)
        raw = _call_llm(prompt)
        parsed = _parse_json_response(raw) if raw else None

        if parsed and isinstance(parsed, dict):
            try:
                task = TaskType(parsed.get("task_type", "unknown"))
                confidence = float(parsed.get("confidence", 0.5))
                reasoning = parsed.get("reasoning", "")
                logger.info("LLM classified task as %s (conf=%.2f)", task.value, confidence)
                return task, confidence, reasoning
            except (ValueError, TypeError):
                pass

        # Fallback: heuristic task classification
        return self._heuristic_task_classification(metadata, target_column)

    def detect_domain(self, metadata: DatasetMetadata) -> tuple[str, float]:
        """
        Detect the business domain of a dataset.

        Returns
        -------
        tuple[domain_name, confidence]
        """
        prompt = build_domain_detector_prompt(metadata)
        raw = _call_llm(prompt)
        parsed = _parse_json_response(raw) if raw else None

        if parsed and isinstance(parsed, dict):
            domain = parsed.get("domain", "general")
            confidence = float(parsed.get("confidence", 0.5))
            logger.info("LLM detected domain: %s (conf=%.2f)", domain, confidence)
            return domain, confidence

        return "general", 0.3

    def recommend_models(
        self,
        metadata: DatasetMetadata,
        task_type: str,
        domain: str = "general",
        target_column: str | None = None,
        user_level: ExpertiseLevel = ExpertiseLevel.BEGINNER,
        top_k: int = 5,
    ) -> list[ModelRecommendation]:
        """
        Rank and recommend ML models for the dataset.

        Falls back to rule-based recommendations if LLM fails.
        """
        prompt = build_model_ranker_prompt(
            metadata=metadata,
            task_type=task_type,
            domain=domain,
            target_column=target_column,
            user_level=user_level,
            top_k=top_k,
        )

        raw = _call_llm(prompt)
        parsed = _parse_json_response(raw) if raw else None

        if parsed and isinstance(parsed, list):
            recommendations = []
            for i, item in enumerate(parsed[:top_k]):
                try:
                    rec = ModelRecommendation(
                        rank=i + 1,
                        model_name=item.get("model_name", "Unknown"),
                        model_family=item.get("model_family", "unknown"),
                        score=float(item.get("score", 0.5)),
                        rationale=item.get("rationale", ""),
                        pros=item.get("pros", []),
                        cons=item.get("cons", []),
                        suggested_hyperparameters=item.get("suggested_hyperparameters", {}),
                        estimated_training_time=item.get("estimated_training_time"),
                    )
                    recommendations.append(rec)
                except Exception as exc:
                    logger.warning("Failed to parse recommendation %d: %s", i, exc)

            if recommendations:
                logger.info("LLM produced %d model recommendations", len(recommendations))
                return recommendations

        # Fallback to rule-based
        logger.info("Using rule-based fallback for model recommendations")
        return fallback_recommend(metadata, task_type, top_k)

    # ── Heuristic Task Classification ──────────────────────────────────

    @staticmethod
    def _heuristic_task_classification(
        metadata: DatasetMetadata,
        target_column: str | None = None,
    ) -> tuple[TaskType, float, str]:
        """Rule-based task classification fallback."""

        target = target_column or metadata.suggested_target

        # No target → clustering
        if not target:
            return (
                TaskType.CLUSTERING,
                0.6,
                "No target column identified; defaulting to unsupervised clustering.",
            )

        # Check if datetime columns exist → possible time-series
        if metadata.datetime_columns >= 1:
            # Find target column info
            for col in metadata.columns:
                if col.name == target and col.is_numeric:
                    return (
                        TaskType.TIME_SERIES,
                        0.6,
                        f"Datetime column detected with numeric target '{target}'; suggesting time-series forecasting.",
                    )

        # Find target column info
        for col in metadata.columns:
            if col.name == target:
                # Binary or low-cardinality → classification
                if col.unique_count <= 20 or col.is_categorical:
                    if col.unique_count == 2:
                        return (
                            TaskType.CLASSIFICATION,
                            0.85,
                            f"Target '{target}' has 2 unique values — binary classification.",
                        )
                    return (
                        TaskType.CLASSIFICATION,
                        0.75,
                        f"Target '{target}' has {col.unique_count} categories — multi-class classification.",
                    )

                # Continuous numeric → regression
                if col.is_numeric and col.unique_count > 20:
                    return (
                        TaskType.REGRESSION,
                        0.75,
                        f"Target '{target}' is continuous numeric with {col.unique_count} unique values — regression.",
                    )

        return (
            TaskType.CLASSIFICATION,
            0.5,
            "Could not determine task type with high confidence; defaulting to classification.",
        )
