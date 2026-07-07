"""
AdaptiveLLM-DS — Analyze Router

Triggers the Dataset Analyzer on a previously uploaded dataset and
returns the full structural metadata report.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from backend.models.schemas import AnalyzeRequest, AnalyzeResponse
from backend.routers.upload import get_dataset_store
from backend.services.dataset_analyzer import DatasetAnalyzer

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analyze", tags=["Analyze"])


@router.post("/", response_model=AnalyzeResponse)
async def analyze_dataset(request: AnalyzeRequest):
    """
    Analyse an uploaded dataset.

    Computes structural metadata: column stats, null rates,
    cardinality, correlations, skewness, and heuristic target
    suggestions — all in under 30 seconds for typical datasets.
    """
    store = get_dataset_store()

    if request.dataset_id not in store:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{request.dataset_id}' not found. Upload it first via /upload.",
        )

    entry = store[request.dataset_id]
    df = entry["df"]
    filename = entry["filename"]
    file_size = entry["file_size_bytes"]

    logger.info("Starting analysis for dataset %s", request.dataset_id)

    try:
        metadata = DatasetAnalyzer.analyze(
            df=df,
            filename=filename,
            file_size_bytes=file_size,
            dataset_id=request.dataset_id,
        )
    except Exception as exc:
        logger.exception("Analysis failed for dataset %s", request.dataset_id)
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {exc}",
        )

    # Persist metadata back into the store for downstream use
    store[request.dataset_id]["metadata"] = metadata

    return AnalyzeResponse(
        dataset_id=request.dataset_id,
        metadata=metadata,
    )


@router.get("/{dataset_id}", response_model=AnalyzeResponse)
async def get_analysis(dataset_id: str):
    """Retrieve a previously computed analysis result."""
    store = get_dataset_store()

    if dataset_id not in store:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")

    metadata = store[dataset_id].get("metadata")
    if metadata is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{dataset_id}' has not been analysed yet. POST to /analyze first.",
        )

    return AnalyzeResponse(dataset_id=dataset_id, metadata=metadata)
