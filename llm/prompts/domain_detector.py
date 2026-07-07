"""
AdaptiveLLM-DS — Domain Detector Prompt

Generates a prompt that asks the LLM to detect the business
domain of a dataset, enabling domain-aware model selection.
"""

from __future__ import annotations

from backend.models.schemas import DatasetMetadata

DOMAIN_DETECTOR_TEMPLATE = """You are an expert data scientist. Based on the dataset metadata below, identify the most likely business domain this dataset belongs to.

## Dataset Metadata
- **Filename**: {filename}
- **Rows**: {num_rows:,}
- **Columns**: {num_columns}

## Column Names
{column_names}

## Sample Values (first 5 columns)
{sample_values}

## Instructions
Identify the business domain from this list:
1. **healthcare** — Patient data, medical records, clinical trials
2. **finance** — Transactions, credit, banking, insurance
3. **retail** — Sales, inventory, customer behavior, e-commerce
4. **telecom** — Customer churn, network data, usage patterns
5. **manufacturing** — IoT sensors, quality control, supply chain
6. **marketing** — Campaigns, customer segments, ad performance
7. **energy** — Utility consumption, grid data, renewable sources
8. **general** — Cannot determine a specific domain

Respond with ONLY a JSON object:
{{
    "domain": "<one of the domains above>",
    "confidence": <float between 0 and 1>,
    "domain_hints": ["<list of column names or values that indicate this domain>"],
    "special_considerations": "<any domain-specific ML considerations>"
}}
"""


def build_domain_detector_prompt(metadata: DatasetMetadata) -> str:
    """Build the domain detection prompt from dataset metadata."""

    column_names = ", ".join([c.name for c in metadata.columns])

    # Gather sample values from first 5 columns
    sample_lines = []
    for col in metadata.columns[:5]:
        if col.sample_values:
            vals = ", ".join(str(v) for v in col.sample_values[:3])
            sample_lines.append(f"- **{col.name}**: {vals}")
        elif col.top_categories:
            vals = ", ".join(col.top_categories[:3])
            sample_lines.append(f"- **{col.name}**: {vals}")

    sample_values = "\n".join(sample_lines) if sample_lines else "No sample values available."

    return DOMAIN_DETECTOR_TEMPLATE.format(
        filename=metadata.filename,
        num_rows=metadata.num_rows,
        num_columns=metadata.num_columns,
        column_names=column_names,
        sample_values=sample_values,
    )
