"""
AdaptiveLLM-DS — Task Classifier Prompt

Generates a structured prompt that asks the LLM to classify
the machine-learning task type from dataset metadata.
"""

from __future__ import annotations

from backend.models.schemas import DatasetMetadata

TASK_CLASSIFIER_TEMPLATE = """You are an expert data scientist. Based on the dataset metadata below, classify the most appropriate machine learning task type.

## Dataset Metadata
- **Filename**: {filename}
- **Rows**: {num_rows:,}
- **Columns**: {num_columns}
- **Numeric columns**: {numeric_columns}
- **Categorical columns**: {categorical_columns}
- **Datetime columns**: {datetime_columns}
- **Suggested target column**: {suggested_target}
- **Target column details**: {target_details}

## Column Summary
{column_summary}

## Instructions
Classify this dataset into exactly ONE of the following task types:
1. **classification** — Predicting a discrete label/category
2. **regression** — Predicting a continuous numeric value
3. **clustering** — Grouping similar data points (no target column)
4. **time_series** — Forecasting future values from temporal data
5. **anomaly_detection** — Identifying rare/unusual observations

Respond with ONLY a JSON object in this exact format:
{{
    "task_type": "<one of: classification, regression, clustering, time_series, anomaly_detection>",
    "confidence": <float between 0 and 1>,
    "reasoning": "<1-2 sentence explanation>"
}}
"""


def build_task_classifier_prompt(metadata: DatasetMetadata, target_column: str | None = None) -> str:
    """Build the task classification prompt from dataset metadata."""

    target = target_column or metadata.suggested_target or "None (auto-detect)"

    # Get target column details
    target_details = "Not specified"
    if target and target != "None (auto-detect)":
        for col in metadata.columns:
            if col.name == target:
                target_details = (
                    f"dtype={col.dtype}, unique_values={col.unique_count}, "
                    f"null_rate={col.null_percentage}%"
                )
                if col.is_numeric:
                    target_details += f", mean={col.mean}, std={col.std}"
                if col.top_categories:
                    target_details += f", categories={col.top_categories[:5]}"
                break

    # Build column summary (truncated for prompt efficiency)
    col_lines = []
    for col in metadata.columns[:30]:  # Limit to 30 columns for token efficiency
        desc = f"- **{col.name}**: {col.dtype}"
        if col.is_numeric:
            desc += f" (numeric, unique={col.unique_count})"
        elif col.is_categorical:
            desc += f" (categorical, unique={col.unique_count})"
        elif col.is_datetime:
            desc += " (datetime)"
        elif col.is_text:
            desc += " (text)"
        if col.null_percentage > 0:
            desc += f" [null: {col.null_percentage}%]"
        col_lines.append(desc)

    column_summary = "\n".join(col_lines)

    return TASK_CLASSIFIER_TEMPLATE.format(
        filename=metadata.filename,
        num_rows=metadata.num_rows,
        num_columns=metadata.num_columns,
        numeric_columns=metadata.numeric_columns,
        categorical_columns=metadata.categorical_columns,
        datetime_columns=metadata.datetime_columns,
        suggested_target=target,
        target_details=target_details,
        column_summary=column_summary,
    )
