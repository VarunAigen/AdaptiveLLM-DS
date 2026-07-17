"""
AdaptiveLLM-DS — Dataset Analyzer Service

Ingests CSV / Excel files and computes structural metadata:
shape, dtypes, null rates, cardinality, skewness, correlation
matrices, and heuristic target-column suggestions.

Output is a structured DatasetMetadata object consumed by the
LLM Reasoning Engine.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.models.schemas import (
    ColumnInfo,
    DatasetMetadata,
    DatasetStatus,
)

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────

MAX_SAMPLE_VALUES = 5
MAX_TOP_CATEGORIES = 10
MAX_CORRELATION_PAIRS = 20
TEXT_LENGTH_THRESHOLD = 50  # avg char length to classify as free text
HIGH_CARDINALITY_THRESHOLD = 0.95  # ratio above which a column is likely an ID


class DatasetAnalyzer:
    """
    Stateless service that analyses a pandas DataFrame and produces
    a DatasetMetadata JSON-serialisable report.
    """

    # ── Public API ─────────────────────────────────────────────────────

    @staticmethod
    def analyze(
        df: pd.DataFrame,
        filename: str,
        file_size_bytes: int = 0,
        dataset_id: Optional[str] = None,
    ) -> DatasetMetadata:
        """
        Run full analysis pipeline on a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            The loaded dataset.
        filename : str
            Original filename for display purposes.
        file_size_bytes : int
            Size of the uploaded file in bytes.
        dataset_id : str | None
            Optional pre-assigned ID; generated from content hash if None.

        Returns
        -------
        DatasetMetadata
            Structured metadata consumed downstream by the LLM engine.
        """
        start = time.perf_counter()

        if dataset_id is None:
            dataset_id = DatasetAnalyzer._generate_id(df, filename)

        logger.info("Analyzing dataset %s  (%d × %d)", dataset_id, *df.shape)

        # Column-level analysis
        columns: list[ColumnInfo] = []
        for col in df.columns:
            columns.append(DatasetAnalyzer._analyze_column(df, col))

        # Dataset-level quality metrics
        total_null = int(df.isnull().sum().sum())
        total_cells = int(df.shape[0] * df.shape[1])
        null_pct = round(total_null / total_cells * 100, 2) if total_cells else 0.0

        dup_rows = int(df.duplicated().sum())
        dup_pct = round(dup_rows / len(df) * 100, 2) if len(df) else 0.0

        # Feature-type counts
        numeric_cols = sum(1 for c in columns if c.is_numeric)
        cat_cols = sum(1 for c in columns if c.is_categorical)
        dt_cols = sum(1 for c in columns if c.is_datetime)
        txt_cols = sum(1 for c in columns if c.is_text)

        # Correlations (numeric columns only)
        top_corr = DatasetAnalyzer._top_correlations(df, columns)

        # Heuristic target suggestion
        suggested_target = DatasetAnalyzer._suggest_target(df, columns)

        elapsed = round(time.perf_counter() - start, 3)
        logger.info("Analysis complete in %.3fs", elapsed)

        return DatasetMetadata(
            dataset_id=dataset_id,
            filename=filename,
            file_size_bytes=file_size_bytes,
            num_rows=df.shape[0],
            num_columns=df.shape[1],
            columns=columns,
            total_null_cells=total_null,
            null_percentage=null_pct,
            duplicate_rows=dup_rows,
            duplicate_percentage=dup_pct,
            numeric_columns=numeric_cols,
            categorical_columns=cat_cols,
            datetime_columns=dt_cols,
            text_columns=txt_cols,
            top_correlations=top_corr,
            suggested_target=suggested_target,
            analysis_time_seconds=elapsed,
            status=DatasetStatus.ANALYZED,
        )

    # ── Column Analysis ────────────────────────────────────────────────

    @staticmethod
    def _analyze_column(df: pd.DataFrame, col: str) -> ColumnInfo:
        """Compute per-column statistics."""
        series = df[col]
        total = len(series)

        null_count = int(series.isnull().sum())
        null_pct = round(null_count / total * 100, 2) if total else 0.0
        unique_count = int(series.nunique())
        cardinality = round(unique_count / total, 4) if total else 0.0

        # Type detection
        is_numeric = pd.api.types.is_numeric_dtype(series)
        is_datetime = pd.api.types.is_datetime64_any_dtype(series)
        is_text = False
        is_categorical = False

        if not is_numeric and not is_datetime:
            # Check if it's free text (long strings) or categorical
            non_null = series.dropna()
            if len(non_null) > 0 and non_null.dtype == object:
                avg_len = non_null.astype(str).str.len().mean()
                if avg_len > TEXT_LENGTH_THRESHOLD:
                    is_text = True
                else:
                    is_categorical = True
            else:
                is_categorical = True

        # Numeric stats
        mean = std = min_val = max_val = median = skew = kurt = None
        if is_numeric:
            desc = series.describe()
            mean = _safe_float(desc.get("mean"))
            std = _safe_float(desc.get("std"))
            min_val = _safe_float(desc.get("min"))
            max_val = _safe_float(desc.get("max"))
            median = _safe_float(series.median())
            skew = _safe_float(series.skew())
            kurt = _safe_float(series.kurtosis())

        # Categorical stats
        top_cats = None
        top_freqs = None
        if is_categorical and unique_count <= MAX_TOP_CATEGORIES * 5:
            vc = series.value_counts().head(MAX_TOP_CATEGORIES)
            top_cats = [str(v) for v in vc.index.tolist()]
            top_freqs = vc.values.tolist()

        # Sample values
        sample_vals = None
        non_null = series.dropna()
        if len(non_null) > 0:
            sample = non_null.sample(min(MAX_SAMPLE_VALUES, len(non_null)), random_state=42)
            sample_vals = [_make_serialisable(v) for v in sample.tolist()]

        return ColumnInfo(
            name=col,
            dtype=str(series.dtype),
            null_count=null_count,
            null_percentage=null_pct,
            unique_count=unique_count,
            cardinality=cardinality,
            is_numeric=is_numeric,
            is_categorical=is_categorical,
            is_datetime=is_datetime,
            is_text=is_text,
            mean=mean,
            std=std,
            min=min_val,
            max=max_val,
            median=median,
            skewness=skew,
            kurtosis=kurt,
            top_categories=top_cats,
            top_frequencies=top_freqs,
            sample_values=sample_vals,
        )

    # ── Correlation Analysis ───────────────────────────────────────────

    @staticmethod
    def _top_correlations(
        df: pd.DataFrame,
        columns: list[ColumnInfo],
    ) -> list[dict[str, Any]]:
        """Return the top absolute correlations among numeric columns."""
        numeric_cols = [c.name for c in columns if c.is_numeric]
        if len(numeric_cols) < 2:
            return []

        try:
            corr_matrix = df[numeric_cols].corr(method="pearson")
        except Exception:
            return []

        # Flatten and keep upper-triangle only
        pairs: list[dict[str, Any]] = []
        for i, col_a in enumerate(numeric_cols):
            for j, col_b in enumerate(numeric_cols):
                if j <= i:
                    continue
                val = corr_matrix.iloc[i, j]
                if pd.notna(val):
                    pairs.append({
                        "column_a": col_a,
                        "column_b": col_b,
                        "correlation": round(float(val), 4),
                        "abs_correlation": round(abs(float(val)), 4),
                    })

        pairs.sort(key=lambda p: p["abs_correlation"], reverse=True)
        return pairs[:MAX_CORRELATION_PAIRS]

    # ── Target Column Heuristic ────────────────────────────────────────

    @staticmethod
    def _suggest_target(df: pd.DataFrame, columns: list[ColumnInfo]) -> Optional[str]:
        """
        Heuristic guess for the most likely target column.

        Rules (in priority order):
        1. Column named 'target', 'label', 'class', 'y', 'outcome'
        2. Last column if it's binary or low-cardinality categorical
        3. None — let the user decide
        """
        # Exact-match keywords (common target column names)
        exact_keywords = {
            "target", "label", "class", "y", "outcome",
            # Regression targets
            "price", "cost", "revenue", "salary", "amount", "value",
            "score", "rating", "sales", "profit", "loss", "income",
            "wage", "rent", "total", "count",
            # Classification targets
            "survived", "churn", "default", "diagnosis",
            "species", "category", "type", "result", "status",
            "sentiment", "fraud", "spam", "approved", "response",
        }
        # Prefix keywords
        prefix_keywords = {"is_", "has_", "target_", "label_", "predicted_"}

        # Rule 1: exact name match
        for col_info in columns:
            name_lower = col_info.name.lower().strip()
            if name_lower in exact_keywords:
                return col_info.name
            if any(name_lower.startswith(kw) for kw in prefix_keywords):
                return col_info.name

        # Rule 2: last column if binary / low cardinality
        last = columns[-1] if columns else None
        if last and (last.unique_count <= 10 or last.is_categorical):
            if last.cardinality < HIGH_CARDINALITY_THRESHOLD:
                return last.name

        # Rule 3: last numeric column (common convention in ML datasets)
        numeric_cols = [c for c in columns if c.is_numeric]
        if numeric_cols and columns[-1].is_numeric:
            return columns[-1].name

        return None

    # ── Helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _generate_id(df: pd.DataFrame, filename: str) -> str:
        """Create a deterministic ID from file content hash."""
        content = f"{filename}_{df.shape}_{list(df.columns)}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]


# ── Module-level helpers ───────────────────────────────────────────────

def _safe_float(val: Any) -> Optional[float]:
    """Convert a value to float, returning None for NaN / Inf."""
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 6)
    except (TypeError, ValueError):
        return None


def _make_serialisable(val: Any) -> Any:
    """Ensure a value is JSON-serialisable."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return str(val)
    return val
