"""
AdaptiveLLM-DS — Explainer Prompt

Generates a prompt that asks the LLM to translate SHAP feature
importances into business-language explanations.
"""

from __future__ import annotations

from backend.models.schemas import ExpertiseLevel, FeatureImportance

EXPLAINER_TEMPLATE = """You are a data science communicator. Based on the SHAP feature importances below, generate business-language explanations for each feature's impact on the model's predictions.

## Model & Task Context
- **Task**: {task_type}
- **Domain**: {domain}
- **Model**: {model_name}
- **Target Column**: {target_column}

## Feature Importances (sorted by impact)
{feature_list}

## User Expertise Level: {user_level}

## Instructions
For each feature, translate the SHAP importance into a natural-language sentence that a {audience} can understand. Focus on:
1. What the feature represents in business terms
2. How it affects the prediction (direction if possible)
3. Actionable insight (what can be done about it)

{expertise_instruction}

Respond with ONLY a JSON array:
[
    {{
        "feature_name": "<name>",
        "explanation": "<business-language explanation>"
    }},
    ...
]
"""

AUDIENCE_MAP = {
    ExpertiseLevel.BEGINNER: "non-technical business user",
    ExpertiseLevel.INTERMEDIATE: "data-literate analyst",
    ExpertiseLevel.EXPERT: "senior data scientist",
}

EXPERTISE_INST_MAP = {
    ExpertiseLevel.BEGINNER: (
        "Use simple language. Avoid technical terms. "
        "Format like: 'Customers who [feature behavior] are [X]% more/less likely to [outcome].'"
    ),
    ExpertiseLevel.INTERMEDIATE: (
        "Include metric values and moderate technical context. "
        "Reference SHAP values and model behavior."
    ),
    ExpertiseLevel.EXPERT: (
        "Include SHAP values, statistical significance, potential confounders, "
        "and methodological caveats."
    ),
}


def build_explainer_prompt(
    feature_importances: list[FeatureImportance],
    task_type: str,
    domain: str,
    model_name: str,
    target_column: str,
    user_level: ExpertiseLevel = ExpertiseLevel.BEGINNER,
) -> str:
    """Build the SHAP-to-NL explanation prompt."""

    feature_lines = []
    for fi in feature_importances[:15]:
        line = f"- **{fi.feature_name}**: importance={fi.importance_score:.4f}"
        if fi.shap_value is not None:
            line += f", shap_value={fi.shap_value:.4f}"
        feature_lines.append(line)

    feature_list = "\n".join(feature_lines) if feature_lines else "No feature importances available."

    return EXPLAINER_TEMPLATE.format(
        task_type=task_type,
        domain=domain,
        model_name=model_name,
        target_column=target_column,
        feature_list=feature_list,
        user_level=user_level.value,
        audience=AUDIENCE_MAP.get(user_level, "business user"),
        expertise_instruction=EXPERTISE_INST_MAP.get(user_level, ""),
    )
