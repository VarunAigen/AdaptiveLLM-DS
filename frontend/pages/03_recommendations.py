"""
AdaptiveLLM-DS — Page 03: Model Recommendations

Displays AI-powered model recommendations with scored
rankings, pros/cons, and adaptive explanations based
on user expertise level.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st
import requests

st.set_page_config(page_title="Recommendations | AdaptiveLLM-DS", page_icon="🧠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.rec-hero h1 {
    font-size: 2rem;
    background: linear-gradient(135deg, #7C3AED, #EC4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.context-badge {
    display: inline-block;
    background: rgba(124,58,237,0.15);
    color: #A78BFA;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 600;
    margin-right: 8px;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.markdown("""
<div class="rec-hero">
    <h1>🧠 Model Recommendations</h1>
    <p style="color:#94A3B8;">AI-powered model selection with scored justifications — the "why" alongside the "what"</p>
</div>
""", unsafe_allow_html=True)

# ── Check prerequisites ───────────────────────────────────────────────
if "metadata" not in st.session_state:
    st.warning("⚠️ No analysis found. Go to the **Analysis** page first.")
    st.stop()

metadata = st.session_state["metadata"]
dataset_id = st.session_state.get("dataset_id", "local")

# ── Settings Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Recommendation Settings")

    user_level = st.selectbox(
        "Expertise Level",
        ["beginner", "intermediate", "expert"],
        index=0,
        help="Adjusts explanation depth. Beginner = plain language, Expert = full technical specs.",
    )

    target_col = st.selectbox(
        "Target Column",
        options=["(Auto-detect)"] + [c["name"] for c in metadata["columns"]],
        index=0,
    )
    if target_col == "(Auto-detect)":
        target_col = st.session_state.get("target_column", metadata.get("suggested_target"))

    top_k = st.slider("Number of recommendations", 3, 10, 5)

    st.divider()
    st.markdown("### 📊 Dataset Context")
    st.markdown(f"**Rows:** {metadata['num_rows']:,}")
    st.markdown(f"**Columns:** {metadata['num_columns']}")
    st.markdown(f"**Target:** `{target_col or 'Auto-detect'}`")

# ── Get Recommendations ───────────────────────────────────────────────
if st.button("🚀 Get AI Recommendations", type="primary", use_container_width=True):

    with st.spinner("🧠 LLM reasoning engine analyzing your dataset..."):
        recommendations = None

        # Try backend
        try:
            resp = requests.post(
                f"{BACKEND_URL}/api/v1/recommend/",
                json={
                    "dataset_id": dataset_id,
                    "target_column": target_col,
                    "user_level": user_level,
                    "top_k": top_k,
                },
                timeout=10,
            )
            if resp.status_code == 200:
                result = resp.json()
                recommendations = result.get("recommendations", [])
                st.session_state["rec_result"] = result
        except Exception:
            pass

        # Fallback: use rule-based engine directly (no LLM download needed)
        if recommendations is None:
            from backend.models.schemas import DatasetMetadata, ExpertiseLevel, TaskType
            from backend.utils.fallback import fallback_recommend

            meta_obj = DatasetMetadata(**metadata)

            # Determine task type from target column
            if target_col and target_col in [c["name"] for c in metadata["columns"]]:
                col_info = next(c for c in metadata["columns"] if c["name"] == target_col)
                if col_info.get("is_numeric") and col_info.get("unique_count", 0) > 10:
                    task_type_val = "regression"
                elif col_info.get("unique_count", 0) == 2:
                    task_type_val = "binary_classification"
                elif col_info.get("unique_count", 0) <= 10:
                    task_type_val = "classification"
                else:
                    task_type_val = "regression"
            else:
                # No target → unsupervised
                task_type_val = "clustering"

            # Get rule-based recommendations (instant, no model download)
            recs = fallback_recommend(
                task_type=TaskType(task_type_val),
                metadata=meta_obj,
                top_k=top_k,
            )

            reasoning = (
                f"Based on dataset analysis: {metadata['num_rows']:,} rows × "
                f"{metadata['num_columns']} columns with "
                f"{metadata['numeric_columns']} numeric features. "
                f"Task type detected as **{task_type_val.replace('_', ' ')}** "
                f"for target column `{target_col or 'auto'}`."
            )

            result = {
                "detected_task_type": task_type_val,
                "detected_domain": "general",
                "recommendations": [r.model_dump() for r in recs],
                "explanation": reasoning,
            }
            recommendations = result["recommendations"]
            st.session_state["rec_result"] = result

        st.session_state["recommendations"] = recommendations

# ── Display Results ───────────────────────────────────────────────────
if "rec_result" in st.session_state:
    result = st.session_state["rec_result"]
    recommendations = st.session_state.get("recommendations", [])

    st.divider()

    # Context badges
    task = result.get("detected_task_type", "unknown")
    domain = result.get("detected_domain", "general")

    st.markdown(f"""
    <div style="margin-bottom:16px;">
        <span class="context-badge">📋 Task: {task.replace('_', ' ').title()}</span>
        <span class="context-badge">🏢 Domain: {domain.title()}</span>
        <span class="context-badge">🎓 Level: {user_level.title()}</span>
        <span class="context-badge">🎯 Target: {target_col or 'Auto'}</span>
    </div>
    """, unsafe_allow_html=True)

    # Explanation
    explanation = result.get("explanation", "")
    if explanation:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, rgba(124,58,237,0.1), rgba(59,130,246,0.1));
            border: 1px solid rgba(124,58,237,0.2);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 24px;
            line-height: 1.6;
            color: #CBD5E1;
            font-size: 15px;
        ">
            🧠 {explanation}
        </div>
        """, unsafe_allow_html=True)

    # Score chart + Cards
    col_chart, col_cards = st.columns([1, 2])

    with col_chart:
        from frontend.components.charts import recommendation_scores
        fig = recommendation_scores(recommendations)
        st.plotly_chart(fig, use_container_width=True)

    with col_cards:
        st.markdown("### 🏆 Top Recommendations")

    # Model Cards (full width)
    from frontend.components.explainer import render_model_card
    for rec in recommendations:
        render_model_card(rec)

    # ── Select for Training ────────────────────────────────────────
    st.divider()
    st.markdown("### ⚡ Select a Model to Train")

    model_names = [r["model_name"] for r in recommendations]
    selected_model = st.selectbox(
        "Choose a model to train:",
        model_names,
        index=0,
        help="The top-ranked model is pre-selected. You can choose any from the list.",
    )

    st.session_state["selected_model"] = selected_model
    st.session_state["task_type"] = task

    # Find the hyperparameters for the selected model
    for rec in recommendations:
        if rec["model_name"] == selected_model:
            st.session_state["suggested_hyperparameters"] = rec.get("suggested_hyperparameters", {})
            break

    st.info(f"👉 Model **`{selected_model}`** selected. Go to the **Results** page to train it!")

elif "recommendations" not in st.session_state:
    st.markdown("""
    <div style="text-align:center; padding:3rem 0; color:#64748B;">
        <p style="font-size:4rem; margin:0;">🧠</p>
        <p style="font-size:1.2rem;">Click the button above to get AI-powered model recommendations</p>
        <p style="font-size:0.9rem;">The LLM will analyze your data and rank the best ML models with explanations</p>
    </div>
    """, unsafe_allow_html=True)
