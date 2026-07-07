"""
AdaptiveLLM-DS — Pydantic Schemas

Request/response models for the REST API. All API endpoints
use these schemas for validation and serialization.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Enums ──────────────────────────────────────────────────────────────

class TaskType(str, Enum):
    """Machine-learning task types the system can detect."""
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"
    TIME_SERIES = "time_series"
    ANOMALY_DETECTION = "anomaly_detection"
    UNKNOWN = "unknown"


class ExpertiseLevel(str, Enum):
    """User expertise levels for adaptive communication."""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    EXPERT = "expert"


class DatasetStatus(str, Enum):
    """Processing status of a dataset."""
    UPLOADED = "uploaded"
    ANALYZING = "analyzing"
    ANALYZED = "analyzed"
    RECOMMENDING = "recommending"
    TRAINING = "training"
    COMPLETED = "completed"
    ERROR = "error"


# ── Column-level metadata ─────────────────────────────────────────────

class ColumnInfo(BaseModel):
    """Statistical metadata for a single column."""
    name: str
    dtype: str
    null_count: int = 0
    null_percentage: float = 0.0
    unique_count: int = 0
    cardinality: float = Field(0.0, description="unique_count / total_rows")
    is_numeric: bool = False
    is_categorical: bool = False
    is_datetime: bool = False
    is_text: bool = False

    # Numeric-only stats (None for non-numeric)
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    median: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None

    # Categorical-only stats
    top_categories: Optional[list[str]] = None
    top_frequencies: Optional[list[int]] = None

    # Sample values for LLM context
    sample_values: Optional[list[Any]] = None


# ── Dataset-level metadata ─────────────────────────────────────────────

class DatasetMetadata(BaseModel):
    """Complete structural metadata for an uploaded dataset."""
    dataset_id: str
    filename: str
    file_size_bytes: int = 0
    num_rows: int = 0
    num_columns: int = 0
    columns: list[ColumnInfo] = []

    # Overall quality metrics
    total_null_cells: int = 0
    null_percentage: float = 0.0
    duplicate_rows: int = 0
    duplicate_percentage: float = 0.0

    # Feature type counts
    numeric_columns: int = 0
    categorical_columns: int = 0
    datetime_columns: int = 0
    text_columns: int = 0

    # Correlation data (top pairs)
    top_correlations: Optional[list[dict[str, Any]]] = None

    # Potential target column (heuristic guess)
    suggested_target: Optional[str] = None

    # Processing info
    analysis_time_seconds: float = 0.0
    status: DatasetStatus = DatasetStatus.UPLOADED
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ── API Request Models ─────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    """Request body for /analyze endpoint."""
    dataset_id: str
    target_column: Optional[str] = Field(
        None, description="User-specified target column. If None, the system will suggest one."
    )


class RecommendRequest(BaseModel):
    """Request body for /recommend endpoint."""
    dataset_id: str
    target_column: Optional[str] = None
    task_type: Optional[TaskType] = None
    user_level: ExpertiseLevel = ExpertiseLevel.BEGINNER
    top_k: int = Field(5, ge=1, le=10, description="Number of model recommendations to return.")


class TrainRequest(BaseModel):
    """Request body for /train endpoint."""
    dataset_id: str
    target_column: str
    model_name: str
    task_type: TaskType
    hyperparameters: Optional[dict[str, Any]] = None
    use_optuna: bool = True
    optuna_n_trials: int = Field(50, ge=5, le=200)
    cross_validation_folds: int = Field(5, ge=2, le=10)


# ── API Response Models ────────────────────────────────────────────────

class UploadResponse(BaseModel):
    """Response from /upload endpoint."""
    dataset_id: str
    filename: str
    file_size_bytes: int
    num_rows: int
    num_columns: int
    message: str = "Dataset uploaded successfully."


class AnalyzeResponse(BaseModel):
    """Response from /analyze endpoint."""
    dataset_id: str
    metadata: DatasetMetadata
    message: str = "Analysis complete."


class ModelRecommendation(BaseModel):
    """A single model recommendation from the LLM."""
    rank: int
    model_name: str
    model_family: str
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence score 0-1")
    rationale: str = Field(..., description="Natural language explanation of why this model is recommended")
    pros: list[str] = []
    cons: list[str] = []
    suggested_hyperparameters: dict[str, Any] = {}
    estimated_training_time: Optional[str] = None


class RecommendResponse(BaseModel):
    """Response from /recommend endpoint."""
    dataset_id: str
    detected_task_type: TaskType
    detected_domain: Optional[str] = None
    recommendations: list[ModelRecommendation] = []
    explanation: str = Field("", description="Overall explanation adapted to user expertise level")
    message: str = "Recommendations generated."


class TrainingMetrics(BaseModel):
    """Metrics from model training."""
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    rmse: Optional[float] = None
    mae: Optional[float] = None
    mape: Optional[float] = None
    r2_score: Optional[float] = None
    silhouette_score: Optional[float] = None
    cross_val_mean: Optional[float] = None
    cross_val_std: Optional[float] = None


class FeatureImportance(BaseModel):
    """SHAP-based feature importance for a single feature."""
    feature_name: str
    importance_score: float
    shap_value: Optional[float] = None
    explanation: Optional[str] = Field(
        None, description="Business-language explanation of this feature's impact"
    )


class TrainResponse(BaseModel):
    """Response from /train endpoint."""
    dataset_id: str
    model_name: str
    task_type: TaskType
    metrics: TrainingMetrics
    feature_importances: list[FeatureImportance] = []
    best_hyperparameters: dict[str, Any] = {}
    training_time_seconds: float = 0.0
    pipeline_code: Optional[str] = Field(
        None, description="Generated Python code for the full pipeline"
    )
    explanation: str = ""
    message: str = "Training complete."


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
    status_code: int = 500
