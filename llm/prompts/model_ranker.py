"""
AdaptiveLLM-DS — Model Ranker Prompt

Generates a prompt that asks the LLM to rank and score
candidate ML models for a given dataset and task type,
with natural language justifications.
"""

from __future__ import annotations

from backend.models.schemas import DatasetMetadata, ExpertiseLevel, TaskType

MODEL_RANKER_TEMPLATE = """You are an expert machine-learning engineer and data scientist. Based on the dataset metadata, task type, and domain context below, recommend the top {top_k} machine learning models.

## Dataset Metadata
- **Filename**: {filename}
- **Rows**: {num_rows:,}
- **Columns**: {num_columns}
- **Numeric columns**: {numeric_columns}
- **Categorical columns**: {categorical_columns}
- **Null percentage**: {null_percentage}%
- **Duplicate percentage**: {duplicate_percentage}%

## Task & Context
- **Task type**: {task_type}
- **Detected domain**: {domain}
- **Target column**: {target_column}
- **Target details**: {target_details}

## Top Correlations
{correlations}

## User Expertise Level
{user_level}

## Available Models
{available_models}

## Instructions
For each recommended model, provide:
1. A confidence score (0.0 to 1.0) based on how well-suited it is
2. A natural language rationale explaining WHY this model fits
3. Pros and cons specific to THIS dataset
4. Suggested starting hyperparameters

{expertise_instruction}

Respond with ONLY a JSON array:
[
    {{
        "rank": 1,
        "model_name": "<exact model name>",
        "model_family": "<family: tree, linear, ensemble, svm, neural, clustering>",
        "score": <float 0-1>,
        "rationale": "<2-3 sentences explaining why>",
        "pros": ["<pro 1>", "<pro 2>"],
        "cons": ["<con 1>"],
        "suggested_hyperparameters": {{"param": "value"}},
        "estimated_training_time": "<e.g., '< 30 seconds'>"
    }},
    ...
]
"""

# Model catalogs per task type
MODELS_BY_TASK: dict[str, list[str]] = {
    "classification": [
        "RandomForestClassifier",
        "XGBClassifier",
        "LGBMClassifier",
        "LogisticRegression",
        "SVC",
        "GradientBoostingClassifier",
        "AdaBoostClassifier",
        "KNeighborsClassifier",
        "ExtraTreesClassifier",
    ],
    "regression": [
        "RandomForestRegressor",
        "XGBRegressor",
        "LGBMRegressor",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "GradientBoostingRegressor",
        "SVR",
        "ExtraTreesRegressor",
    ],
    "clustering": [
        "KMeans",
        "DBSCAN",
        "AgglomerativeClustering",
        "MeanShift",
        "SpectralClustering",
        "GaussianMixture",
    ],
    "time_series": [
        "Prophet",
        "LGBMRegressor (with lag features)",
        "ARIMA",
        "SARIMAX",
        "ExponentialSmoothing",
        "XGBRegressor (with lag features)",
    ],
    "anomaly_detection": [
        "IsolationForest",
        "XGBClassifier (cost-sensitive)",
        "LocalOutlierFactor",
        "OneClassSVM",
        "EllipticEnvelope",
    ],
}

EXPERTISE_INSTRUCTIONS = {
    ExpertiseLevel.BEGINNER: (
        "Write rationales in simple, non-technical language. "
        "Avoid jargon. Explain concepts as if teaching a complete beginner."
    ),
    ExpertiseLevel.INTERMEDIATE: (
        "Write rationales with moderate technical depth. "
        "Include key metric names and brief code hints."
    ),
    ExpertiseLevel.EXPERT: (
        "Write rationales with full technical depth. "
        "Include mathematical justifications, complexity analysis, and raw config suggestions."
    ),
}


def build_model_ranker_prompt(
    metadata: DatasetMetadata,
    task_type: str,
    domain: str = "general",
    target_column: str | None = None,
    user_level: ExpertiseLevel = ExpertiseLevel.BEGINNER,
    top_k: int = 5,
) -> str:
    """Build the model ranking prompt from metadata and context."""

    target = target_column or metadata.suggested_target or "Not specified"

    # Target details
    target_details = "N/A"
    for col in metadata.columns:
        if col.name == target:
            target_details = f"dtype={col.dtype}, unique={col.unique_count}"
            if col.is_numeric:
                target_details += f", mean={col.mean}, std={col.std}, skew={col.skewness}"
            if col.top_categories:
                target_details += f", classes={col.top_categories[:5]}"
            break

    # Top correlations
    corr_lines = []
    if metadata.top_correlations:
        for pair in metadata.top_correlations[:10]:
            corr_lines.append(
                f"- {pair['column_a']} ↔ {pair['column_b']}: {pair['correlation']}"
            )
    correlations = "\n".join(corr_lines) if corr_lines else "No significant correlations found."

    # Available models for this task
    task_key = task_type if task_type in MODELS_BY_TASK else "classification"
    models = MODELS_BY_TASK[task_key]
    available_models = "\n".join(f"- {m}" for m in models)

    return MODEL_RANKER_TEMPLATE.format(
        top_k=top_k,
        filename=metadata.filename,
        num_rows=metadata.num_rows,
        num_columns=metadata.num_columns,
        numeric_columns=metadata.numeric_columns,
        categorical_columns=metadata.categorical_columns,
        null_percentage=metadata.null_percentage,
        duplicate_percentage=metadata.duplicate_percentage,
        task_type=task_type,
        domain=domain,
        target_column=target,
        target_details=target_details,
        correlations=correlations,
        user_level=user_level.value,
        available_models=available_models,
        expertise_instruction=EXPERTISE_INSTRUCTIONS.get(user_level, ""),
    )
