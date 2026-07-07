"""
AdaptiveLLM-DS — Recommend Router

Triggers the LLM Reasoning Engine to classify the task,
detect the domain, and rank candidate ML models with
natural-language justifications.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from backend.models.schemas import (
    ExpertiseLevel,
    RecommendRequest,
    RecommendResponse,
    TaskType,
)
from backend.routers.upload import get_dataset_store
from backend.services.llm_engine import LLMEngine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/recommend", tags=["Recommend"])

# Shared engine instance
_engine = LLMEngine()


@router.post("/", response_model=RecommendResponse)
async def recommend_models(request: RecommendRequest):
    """
    Get AI-powered model recommendations for a dataset.

    The LLM reasoning engine will:
    1. Classify the ML task type
    2. Detect the business domain
    3. Rank and score candidate models with explanations

    If the LLM is unavailable, a rule-based fallback provides
    deterministic recommendations instantly.
    """
    store = get_dataset_store()

    if request.dataset_id not in store:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{request.dataset_id}' not found. Upload it first via /upload.",
        )

    entry = store[request.dataset_id]
    metadata = entry.get("metadata")

    if metadata is None:
        raise HTTPException(
            status_code=400,
            detail="Dataset has not been analysed yet. POST to /analyze first.",
        )

    # ── Step 1: Task classification ─────────────────────────────────
    if request.task_type:
        task_type = request.task_type
        task_reasoning = f"Task type specified by user: {task_type.value}"
        task_confidence = 1.0
    else:
        task_type, task_confidence, task_reasoning = _engine.classify_task(
            metadata, request.target_column
        )

    # ── Step 2: Domain detection ────────────────────────────────────
    domain, domain_confidence = _engine.detect_domain(metadata)

    # ── Step 3: Model ranking ───────────────────────────────────────
    recommendations = _engine.recommend_models(
        metadata=metadata,
        task_type=task_type.value if isinstance(task_type, TaskType) else task_type,
        domain=domain,
        target_column=request.target_column,
        user_level=request.user_level,
        top_k=request.top_k,
    )

    # ── Build adaptive explanation ──────────────────────────────────
    explanation = _build_explanation(
        task_type=task_type,
        task_reasoning=task_reasoning,
        domain=domain,
        recommendations=recommendations,
        user_level=request.user_level,
    )

    # Store recommendations for downstream training
    store[request.dataset_id]["recommendations"] = recommendations
    store[request.dataset_id]["task_type"] = task_type
    store[request.dataset_id]["domain"] = domain

    logger.info(
        "Recommendations generated: task=%s, domain=%s, models=%d",
        task_type if isinstance(task_type, str) else task_type.value,
        domain,
        len(recommendations),
    )

    return RecommendResponse(
        dataset_id=request.dataset_id,
        detected_task_type=task_type if isinstance(task_type, TaskType) else TaskType(task_type),
        detected_domain=domain,
        recommendations=recommendations,
        explanation=explanation,
    )


def _build_explanation(
    task_type: TaskType | str,
    task_reasoning: str,
    domain: str,
    recommendations: list,
    user_level: ExpertiseLevel,
) -> str:
    """Build a user-level-adapted explanation of the recommendations."""

    task_name = task_type.value if isinstance(task_type, TaskType) else task_type
    top_model = recommendations[0].model_name if recommendations else "N/A"

    if user_level == ExpertiseLevel.BEGINNER:
        return (
            f"Based on your data, this looks like a **{task_name}** problem "
            f"in the **{domain}** domain. "
            f"I recommend starting with **{top_model}** — "
            f"it's the best match for your data's characteristics. "
            f"{task_reasoning}"
        )
    elif user_level == ExpertiseLevel.INTERMEDIATE:
        return (
            f"Task type: **{task_name}** | Domain: **{domain}** | "
            f"Top pick: **{top_model}** (score: {recommendations[0].score:.2f}). "
            f"{task_reasoning}. "
            f"Consider trying the top 2-3 models and comparing cross-validation scores."
        )
    else:  # Expert
        model_summary = ", ".join(
            f"{r.model_name} ({r.score:.2f})" for r in recommendations[:3]
        )
        return (
            f"Detected task={task_name}, domain={domain}. "
            f"Model ranking: [{model_summary}]. "
            f"{task_reasoning}. "
            f"HPO recommended via Optuna with Bayesian TPE sampler. "
            f"Evaluate with stratified k-fold CV (k=5) using appropriate metrics."
        )
