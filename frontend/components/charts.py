"""
AdaptiveLLM-DS — Chart Components

Reusable Plotly chart builders for the Streamlit dashboard.
All charts use a consistent dark premium theme.
"""

from __future__ import annotations

from typing import Any

import plotly.express as px
import plotly.graph_objects as go

# ── Theme ──────────────────────────────────────────────────────────────

COLORS = {
    "primary": "#7C3AED",
    "secondary": "#3B82F6",
    "accent": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "bg": "#0F172A",
    "card": "#1E293B",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "gradient": ["#7C3AED", "#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#EC4899"],
}

LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color=COLORS["text"], size=13),
    margin=dict(l=40, r=20, t=50, b=40),
    hoverlabel=dict(bgcolor=COLORS["card"], font_size=13, font_family="Inter"),
)


def _apply_theme(fig: go.Figure) -> go.Figure:
    """Apply the consistent dark theme to a Plotly figure."""
    fig.update_layout(**LAYOUT_DEFAULTS)
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.1)", zerolinecolor="rgba(148,163,184,0.15)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.1)", zerolinecolor="rgba(148,163,184,0.15)")
    return fig


# ── Column Distribution Charts ─────────────────────────────────────────

def null_heatmap(columns: list[dict]) -> go.Figure:
    """Create a horizontal bar chart showing null percentages per column."""
    names = [c["name"] for c in columns if c.get("null_percentage", 0) > 0]
    values = [c["null_percentage"] for c in columns if c.get("null_percentage", 0) > 0]

    if not names:
        fig = go.Figure()
        fig.add_annotation(text="No missing values found! ✨", showarrow=False,
                           font=dict(size=18, color=COLORS["accent"]))
        return _apply_theme(fig)

    colors = [COLORS["accent"] if v < 5 else COLORS["warning"] if v < 25 else COLORS["danger"] for v in values]

    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in values],
        textposition="auto",
        textfont=dict(size=12),
    ))
    fig.update_layout(
        title=dict(text="Missing Values by Column", font=dict(size=16)),
        xaxis_title="Null %",
        yaxis=dict(autorange="reversed"),
        height=max(300, len(names) * 30),
    )
    return _apply_theme(fig)


def dtype_pie(columns: list[dict]) -> go.Figure:
    """Pie chart showing the distribution of column data types."""
    type_counts: dict[str, int] = {}
    for c in columns:
        if c.get("is_numeric"):
            t = "Numeric"
        elif c.get("is_categorical"):
            t = "Categorical"
        elif c.get("is_datetime"):
            t = "Datetime"
        elif c.get("is_text"):
            t = "Text"
        else:
            t = "Other"
        type_counts[t] = type_counts.get(t, 0) + 1

    fig = go.Figure(go.Pie(
        labels=list(type_counts.keys()),
        values=list(type_counts.values()),
        hole=0.45,
        marker=dict(colors=COLORS["gradient"][:len(type_counts)]),
        textinfo="label+percent",
        textfont=dict(size=13),
    ))
    fig.update_layout(
        title=dict(text="Column Type Distribution", font=dict(size=16)),
        showlegend=False,
        height=350,
    )
    return _apply_theme(fig)


def correlation_heatmap(correlations: list[dict]) -> go.Figure:
    """Heatmap of top feature correlations."""
    if not correlations:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient numeric columns for correlation", showarrow=False,
                           font=dict(size=16, color=COLORS["muted"]))
        return _apply_theme(fig)

    # Build labels and matrix
    labels = sorted(set(
        [c["column_a"] for c in correlations] + [c["column_b"] for c in correlations]
    ))
    n = len(labels)
    matrix = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    idx = {lab: i for i, lab in enumerate(labels)}

    for c in correlations:
        i, j = idx[c["column_a"]], idx[c["column_b"]]
        matrix[i][j] = c["correlation"]
        matrix[j][i] = c["correlation"]

    fig = go.Figure(go.Heatmap(
        z=matrix, x=labels, y=labels,
        colorscale=[[0, "#3B82F6"], [0.5, "#0F172A"], [1, "#EF4444"]],
        zmid=0, zmin=-1, zmax=1,
        text=[[f"{matrix[i][j]:.2f}" for j in range(n)] for i in range(n)],
        texttemplate="%{text}",
        textfont=dict(size=11),
    ))
    fig.update_layout(
        title=dict(text="Feature Correlation Matrix", font=dict(size=16)),
        height=max(400, n * 40),
    )
    return _apply_theme(fig)


# ── Model Recommendation Charts ────────────────────────────────────────

def recommendation_scores(recommendations: list[dict]) -> go.Figure:
    """Horizontal bar chart of model recommendation scores."""
    names = [r["model_name"] for r in recommendations]
    scores = [r["score"] for r in recommendations]
    ranks = [r["rank"] for r in recommendations]

    colors = [COLORS["primary"] if i == 0 else COLORS["secondary"] if i == 1
              else COLORS["gradient"][min(i, len(COLORS["gradient"]) - 1)] for i in range(len(names))]

    fig = go.Figure(go.Bar(
        x=scores, y=[f"#{r} {n}" for r, n in zip(ranks, names)],
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(width=0),
        ),
        text=[f"{s:.0%}" for s in scores],
        textposition="auto",
        textfont=dict(size=14, color="white"),
    ))
    fig.update_layout(
        title=dict(text="Model Confidence Scores", font=dict(size=16)),
        xaxis=dict(range=[0, 1], tickformat=".0%", title="Score"),
        yaxis=dict(autorange="reversed"),
        height=max(250, len(names) * 60),
    )
    return _apply_theme(fig)


# ── Training Metrics Charts ───────────────────────────────────────────

def metrics_radar(metrics: dict) -> go.Figure:
    """Radar chart for classification metrics."""
    labels = []
    values = []
    for key in ["accuracy", "precision", "recall", "f1_score"]:
        if metrics.get(key) is not None:
            labels.append(key.replace("_", " ").title())
            values.append(metrics[key])

    if not labels:
        # Regression metrics — use bar chart instead
        return metrics_bar(metrics)

    # Close the polygon
    labels.append(labels[0])
    values.append(values[0])

    fig = go.Figure(go.Scatterpolar(
        r=values, theta=labels, fill="toself",
        fillcolor="rgba(124,58,237,0.2)",
        line=dict(color=COLORS["primary"], width=2),
        marker=dict(size=8, color=COLORS["primary"]),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(148,163,184,0.15)"),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.15)"),
        ),
        title=dict(text="Classification Performance", font=dict(size=16)),
        showlegend=False,
        height=400,
    )
    return _apply_theme(fig)


def metrics_bar(metrics: dict) -> go.Figure:
    """Bar chart for regression/general metrics."""
    labels = []
    values = []
    for key, label in [("rmse", "RMSE"), ("mae", "MAE"), ("r2_score", "R²"),
                        ("mape", "MAPE"), ("cross_val_mean", "CV Mean")]:
        if metrics.get(key) is not None:
            labels.append(label)
            values.append(metrics[key])

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker=dict(
            color=COLORS["gradient"][:len(labels)],
            line=dict(width=0),
        ),
        text=[f"{v:.4f}" for v in values],
        textposition="outside",
        textfont=dict(size=13),
    ))
    fig.update_layout(
        title=dict(text="Model Performance Metrics", font=dict(size=16)),
        yaxis_title="Value",
        height=400,
    )
    return _apply_theme(fig)


def feature_importance_chart(importances: list[dict], top_n: int = 15) -> go.Figure:
    """Horizontal bar chart of feature importances."""
    top = importances[:top_n]
    names = [fi["feature_name"] for fi in reversed(top)]
    scores = [fi["importance_score"] for fi in reversed(top)]

    fig = go.Figure(go.Bar(
        x=scores, y=names, orientation="h",
        marker=dict(
            color=scores,
            colorscale=[[0, COLORS["secondary"]], [1, COLORS["primary"]]],
            line=dict(width=0),
        ),
        text=[f"{s:.4f}" for s in scores],
        textposition="auto",
        textfont=dict(size=11),
    ))
    fig.update_layout(
        title=dict(text=f"Top {min(top_n, len(top))} Feature Importances", font=dict(size=16)),
        xaxis_title="Importance Score",
        height=max(350, len(top) * 28),
    )
    return _apply_theme(fig)


def cv_distribution(cv_mean: float, cv_std: float) -> go.Figure:
    """Gauge chart for cross-validation score."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=cv_mean,
        delta=dict(reference=0.5, increasing=dict(color=COLORS["accent"])),
        number=dict(font=dict(size=36), suffix=f" ± {cv_std:.4f}"),
        gauge=dict(
            axis=dict(range=[0, 1], tickfont=dict(size=12)),
            bar=dict(color=COLORS["primary"]),
            bgcolor=COLORS["card"],
            steps=[
                dict(range=[0, 0.5], color="rgba(239,68,68,0.15)"),
                dict(range=[0.5, 0.75], color="rgba(245,158,11,0.15)"),
                dict(range=[0.75, 1], color="rgba(16,185,129,0.15)"),
            ],
            threshold=dict(
                line=dict(color=COLORS["accent"], width=3),
                thickness=0.8, value=cv_mean,
            ),
        ),
        title=dict(text="Cross-Validation Score", font=dict(size=16)),
    ))
    fig.update_layout(height=300)
    return _apply_theme(fig)
