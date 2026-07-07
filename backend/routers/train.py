"""
AdaptiveLLM-DS — Train Router

Handles model training requests: triggers the ModelTrainer service,
returns metrics, feature importances, and generated pipeline code.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from backend.models.schemas import (
    TaskType,
    TrainRequest,
    TrainResponse,
)
from backend.routers.upload import get_dataset_store
from backend.services.model_trainer import ModelTrainer
from backend.services.pipeline_generator import PipelineGenerator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/train", tags=["Train"])

_trainer = ModelTrainer()
_generator = PipelineGenerator()


@router.post("/", response_model=TrainResponse)
async def train_model(request: TrainRequest):
    """
    Train an ML model on a previously uploaded & analysed dataset.

    Supports automatic preprocessing, Optuna HPO, cross-validation,
    and returns comprehensive metrics + generated pipeline code.
    """
    store = get_dataset_store()

    if request.dataset_id not in store:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{request.dataset_id}' not found.",
        )

    entry = store[request.dataset_id]
    df = entry["df"]

    if request.target_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Target column '{request.target_column}' not in dataset. "
            f"Available: {list(df.columns)}",
        )

    logger.info(
        "Starting training: model=%s, task=%s, target=%s, optuna=%s",
        request.model_name,
        request.task_type.value,
        request.target_column,
        request.use_optuna,
    )

    try:
        result = _trainer.train(
            df=df,
            target_column=request.target_column,
            model_name=request.model_name,
            task_type=request.task_type,
            hyperparameters=request.hyperparameters,
            use_optuna=request.use_optuna,
            optuna_n_trials=request.optuna_n_trials,
            cv_folds=request.cross_validation_folds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")

    # Generate pipeline code
    pipeline_code = _generator.generate(
        model_name=request.model_name,
        task_type=request.task_type,
        target_column=request.target_column,
        hyperparameters=result["best_hyperparameters"],
        columns=list(df.columns),
    )

    # Store trained model
    store[request.dataset_id]["trained_model"] = result["model"]

    return TrainResponse(
        dataset_id=request.dataset_id,
        model_name=request.model_name,
        task_type=request.task_type,
        metrics=result["metrics"],
        feature_importances=result["feature_importances"],
        best_hyperparameters=result["best_hyperparameters"],
        training_time_seconds=result["training_time_seconds"],
        pipeline_code=pipeline_code,
        explanation=f"Model '{request.model_name}' trained successfully with "
        f"CV accuracy={result['metrics'].cross_val_mean:.4f} ± {result['metrics'].cross_val_std:.4f}.",
    )
