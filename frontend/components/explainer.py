"""
AdaptiveLLM-DS — Explainer UI Components

Streamlit components for rendering SHAP explanations
and feature importance insights in a user-friendly format.
"""

from __future__ import annotations

import streamlit as st


def render_feature_card(feature: dict, rank: int) -> None:
    """Render a single feature importance card with explanation."""
    score = feature.get("importance_score", 0)
    name = feature.get("feature_name", "Unknown")
    explanation = feature.get("explanation", "")

    # Color based on importance
    if score > 0.1:
        color = "#7C3AED"
        icon = "🔥"
        label = "High Impact"
    elif score > 0.05:
        color = "#3B82F6"
        icon = "📊"
        label = "Moderate Impact"
    elif score > 0.01:
        color = "#10B981"
        icon = "📈"
        label = "Low Impact"
    else:
        color = "#94A3B8"
        icon = "➖"
        label = "Minimal"

    # Clean feature name
    clean_name = name
    for prefix in ("num__", "cat__"):
        if clean_name.startswith(prefix):
            clean_name = clean_name[len(prefix):]

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
            border-left: 4px solid {color};
            border-radius: 8px;
            padding: 16px 20px;
            margin-bottom: 12px;
        ">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <span style="font-size:16px; font-weight:600; color:#E2E8F0;">
                    {icon} #{rank} {clean_name}
                </span>
                <span style="
                    background: {color}22;
                    color: {color};
                    padding: 4px 12px;
                    border-radius: 20px;
                    font-size: 12px;
                    font-weight: 600;
                ">{label} — {score:.4f}</span>
            </div>
            <p style="color:#94A3B8; font-size:14px; margin:0; line-height:1.5;">
                {explanation}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_card(rec: dict) -> None:
    """Render a model recommendation card with pros/cons."""
    score = rec.get("score", 0)
    name = rec.get("model_name", "Unknown")
    rank = rec.get("rank", 0)
    rationale = rec.get("rationale", "")
    pros = rec.get("pros", [])
    cons = rec.get("cons", [])
    family = rec.get("model_family", "")
    est_time = rec.get("estimated_training_time", "")

    # Rank-based styling
    if rank == 1:
        border = "linear-gradient(135deg, #7C3AED, #3B82F6)"
        badge = "🥇 Best Match"
        badge_bg = "#7C3AED"
    elif rank == 2:
        border = "linear-gradient(135deg, #3B82F6, #10B981)"
        badge = "🥈 Strong Pick"
        badge_bg = "#3B82F6"
    elif rank == 3:
        border = "linear-gradient(135deg, #10B981, #F59E0B)"
        badge = "🥉 Good Option"
        badge_bg = "#10B981"
    else:
        border = "linear-gradient(135deg, #475569, #64748B)"
        badge = f"#{rank}"
        badge_bg = "#475569"

    pros_html = "".join(f'<li style="color:#10B981;">✓ {p}</li>' for p in pros)
    cons_html = "".join(f'<li style="color:#F59E0B;">⚠ {c}</li>' for c in cons)

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
            border: 1px solid rgba(124,58,237,0.2);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 16px;
            position: relative;
            overflow: hidden;
        ">
            <div style="
                position: absolute; top: 0; left: 0; right: 0; height: 3px;
                background: {border};
            "></div>
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <div>
                    <span style="font-size:20px; font-weight:700; color:#E2E8F0;">
                        {name}
                    </span>
                    <span style="
                        margin-left: 10px;
                        color: #94A3B8;
                        font-size: 13px;
                    ">{family}</span>
                </div>
                <span style="
                    background: {badge_bg};
                    color: white;
                    padding: 6px 14px;
                    border-radius: 20px;
                    font-size: 13px;
                    font-weight: 600;
                ">{badge} — {score:.0%}</span>
            </div>
            <p style="color:#CBD5E1; font-size:14px; line-height:1.6; margin-bottom:16px;">
                {rationale}
            </p>
            <div style="display:flex; gap:24px;">
                <div style="flex:1;">
                    <p style="color:#10B981; font-weight:600; font-size:13px; margin-bottom:6px;">PROS</p>
                    <ul style="list-style:none; padding:0; margin:0; font-size:13px;">
                        {pros_html}
                    </ul>
                </div>
                <div style="flex:1;">
                    <p style="color:#F59E0B; font-weight:600; font-size:13px; margin-bottom:6px;">CONS</p>
                    <ul style="list-style:none; padding:0; margin:0; font-size:13px;">
                        {cons_html}
                    </ul>
                </div>
            </div>
            {"<p style='color:#64748B; font-size:12px; margin-top:12px;'>⏱️ Est. training: " + est_time + "</p>" if est_time else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, delta: str = "", icon: str = "📊") -> str:
    """Return HTML for a single metric card (for use in columns)."""
    delta_html = ""
    if delta:
        color = "#10B981" if not delta.startswith("-") else "#EF4444"
        delta_html = f'<span style="color:{color}; font-size:13px;">{delta}</span>'

    return f"""
    <div style="
        background: linear-gradient(135deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
        border: 1px solid rgba(124,58,237,0.15);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    ">
        <p style="font-size:28px; margin:0;">{icon}</p>
        <p style="color:#94A3B8; font-size:12px; margin:4px 0; text-transform:uppercase; letter-spacing:1px;">{label}</p>
        <p style="color:#E2E8F0; font-size:24px; font-weight:700; margin:4px 0;">{value}</p>
        {delta_html}
    </div>
    """
