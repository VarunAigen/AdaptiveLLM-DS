"""
AdaptiveLLM-DS — Upload Router

Handles dataset file upload (CSV / Excel), validates the file,
loads it into a DataFrame, and stores it in an in-memory registry
for downstream processing.
"""

from __future__ import annotations

import logging
import uuid
from io import BytesIO
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.models.schemas import UploadResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/upload", tags=["Upload"])

# ── In-memory dataset store ────────────────────────────────────────────
# In production this would be backed by Redis / S3 / DB.
# For now we use a simple dict keyed by dataset_id.
_datasets: dict[str, dict[str, Any]] = {}

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_FILE_SIZE_MB = 100


def get_dataset_store() -> dict[str, dict[str, Any]]:
    """Return the in-memory dataset store (shared across routers)."""
    return _datasets


@router.post("/", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload a CSV or Excel dataset.

    The file is validated, parsed into a DataFrame, and stored
    in memory with a unique dataset ID for downstream analysis.
    """
    # ── Validate extension ─────────────────────────────────────────
    filename = file.filename or "unknown"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # ── Read file bytes ────────────────────────────────────────────
    try:
        contents = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read file: {exc}")

    file_size = len(contents)
    if file_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_FILE_SIZE_MB} MB limit.",
        )

    # ── Parse into DataFrame ───────────────────────────────────────
    try:
        if ext == ".csv":
            df = pd.read_csv(BytesIO(contents))
        else:  # .xlsx / .xls
            df = pd.read_excel(BytesIO(contents))
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to parse file as {ext}: {exc}",
        )

    if df.empty:
        raise HTTPException(status_code=422, detail="Uploaded file contains no data.")

    # ── Store ──────────────────────────────────────────────────────
    dataset_id = uuid.uuid4().hex[:16]
    _datasets[dataset_id] = {
        "df": df,
        "filename": filename,
        "file_size_bytes": file_size,
    }

    logger.info(
        "Dataset '%s' uploaded: id=%s  shape=%s",
        filename,
        dataset_id,
        df.shape,
    )

    return UploadResponse(
        dataset_id=dataset_id,
        filename=filename,
        file_size_bytes=file_size,
        num_rows=df.shape[0],
        num_columns=df.shape[1],
    )
