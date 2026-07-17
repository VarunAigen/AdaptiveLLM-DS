"""
AdaptiveLLM-DS — Page 02: Dataset Analysis

Displays comprehensive EDA results with interactive
Plotly charts: null heatmap, dtype distribution,
correlation matrix, and column-level statistics.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Analysis | AdaptiveLLM-DS", page_icon="🔍", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.analysis-hero h1 {
    font-size: 2rem;
    background: linear-gradient(135deg, #3B82F6, #10B981);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.insight-box {
    background: linear-gradient(135deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
    border: 1px solid rgba(59,130,246,0.2);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 12px;
}
.insight-box .title { color: #3B82F6; font-weight: 600; font-size: 14px; }
.insight-box .body { color: #CBD5E1; font-size: 14px; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.markdown("""
<div class="analysis-hero">
    <h1>🔍 Dataset Analysis</h1>
    <p style="color:#94A3B8;">Automated EDA with structural metadata — computed in under 30 seconds</p>
</div>
""", unsafe_allow_html=True)

# ── Check for data ────────────────────────────────────────────────────
if "uploaded_df" not in st.session_state:
    st.warning("⚠️ No dataset uploaded. Go to the **Upload** page first.")
    st.stop()

df = st.session_state["uploaded_df"]
dataset_id = st.session_state.get("dataset_id", "local")

# ── Run Analysis ──────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_local_analysis(_df):
    """Run the Dataset Analyzer locally."""
    from backend.services.dataset_analyzer import DatasetAnalyzer
    metadata = DatasetAnalyzer.analyze(
        _df,
        filename=st.session_state.get("uploaded_filename", "dataset.csv"),
        dataset_id=dataset_id,
    )
    return metadata.model_dump()

with st.spinner("🔄 Analyzing dataset..."):
    # Try backend first
    metadata = None
    if dataset_id != "local":
        try:
            resp = requests.post(
                f"{BACKEND_URL}/api/v1/analyze/",
                json={"dataset_id": dataset_id},
                timeout=30,
            )
            if resp.status_code == 200:
                metadata = resp.json().get("metadata")
        except Exception:
            pass

    # Fallback to local analysis
    if metadata is None:
        metadata = run_local_analysis(df)

st.session_state["metadata"] = metadata
st.success(f"✅ Analysis complete in **{metadata.get('analysis_time_seconds', 0):.3f}s**")

# ── Overview Cards ────────────────────────────────────────────────────
st.markdown("### 📊 Dataset Summary")
c1, c2, c3, c4, c5, c6 = st.columns(6)

cards = [
    ("Rows", f"{metadata['num_rows']:,}", "📋"),
    ("Columns", str(metadata['num_columns']), "📐"),
    ("Numeric", str(metadata['numeric_columns']), "🔢"),
    ("Categorical", str(metadata['categorical_columns']), "🏷️"),
    ("Null %", f"{metadata['null_percentage']}%", "⚠️"),
    ("Duplicates", f"{metadata['duplicate_percentage']}%", "♻️"),
]
for col, (label, value, icon) in zip([c1, c2, c3, c4, c5, c6], cards):
    with col:
        st.metric(f"{icon} {label}", value)

st.divider()

# ── Charts ─────────────────────────────────────────────────────────────
from frontend.components.charts import null_heatmap, dtype_pie, correlation_heatmap

tab1, tab2, tab3, tab4 = st.tabs(["🔴 Missing Values", "📊 Column Types", "🔗 Correlations", "📋 Column Details"])

with tab1:
    fig = null_heatmap(metadata["columns"])
    st.plotly_chart(fig, use_container_width=True)

    # Insights
    high_null = [c for c in metadata["columns"] if c.get("null_percentage", 0) > 20]
    if high_null:
        st.markdown(f"""
        <div class="insight-box">
            <div class="title">⚠️ High Missing Rate Detected</div>
            <div class="body">
                {len(high_null)} column(s) have >20% missing values:
                <strong>{', '.join(c['name'] for c in high_null[:5])}</strong>.
                Consider imputation strategies or dropping these columns.
            </div>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    col_l, col_r = st.columns([1, 1])
    with col_l:
        fig = dtype_pie(metadata["columns"])
        st.plotly_chart(fig, use_container_width=True)
    with col_r:
        st.markdown("### Column Type Breakdown")
        type_data = {
            "🔢 Numeric": metadata["numeric_columns"],
            "🏷️ Categorical": metadata["categorical_columns"],
            "📅 Datetime": metadata["datetime_columns"],
            "📝 Text": metadata["text_columns"],
        }
        for label, count in type_data.items():
            pct = round(count / metadata["num_columns"] * 100) if metadata["num_columns"] else 0
            st.markdown(f"**{label}**: {count} columns ({pct}%)")
            st.progress(pct / 100)

with tab3:
    fig = correlation_heatmap(metadata.get("top_correlations", []))
    st.plotly_chart(fig, use_container_width=True)

    top_corr = metadata.get("top_correlations", [])
    if top_corr:
        st.markdown(f"""
        <div class="insight-box">
            <div class="title">🔗 Strongest Correlation</div>
            <div class="body">
                <strong>{top_corr[0]['column_a']}</strong> ↔ <strong>{top_corr[0]['column_b']}</strong>:
                correlation = {top_corr[0]['correlation']:.4f}
            </div>
        </div>
        """, unsafe_allow_html=True)

with tab4:
    col_details = []
    for col in metadata["columns"]:
        row = {
            "Column": col["name"],
            "Type": col["dtype"],
            "Nulls": f"{col['null_percentage']}%",
            "Unique": col["unique_count"],
            "Cardinality": f"{col['cardinality']:.4f}",
        }
        if col.get("is_numeric"):
            row["Mean"] = col.get("mean", "—")
            row["Std"] = col.get("std", "—")
            row["Skew"] = col.get("skewness", "—")
        else:
            row["Mean"] = "—"
            row["Std"] = "—"
            row["Skew"] = "—"
        col_details.append(row)

    st.dataframe(pd.DataFrame(col_details), use_container_width=True, hide_index=True, height=400)

# ── Suggested Target ──────────────────────────────────────────────────
st.divider()
suggested = metadata.get("suggested_target")

st.markdown("### 🎯 Target Column")
if suggested:
    st.info(f"🤖 The system suggests **`{suggested}`** as the target column based on naming patterns and data characteristics.")
else:
    st.warning("⚠️ Could not auto-detect a target column. You'll need to specify one on the Recommendations page.")

target = st.selectbox(
    "Select or confirm the target column:",
    options=["(Auto-detect)"] + [c["name"] for c in metadata["columns"]],
    index=0 if not suggested else [c["name"] for c in metadata["columns"]].index(suggested) + 1
    if suggested and suggested in [c["name"] for c in metadata["columns"]] else 0,
)

if target != "(Auto-detect)":
    st.session_state["target_column"] = target
elif suggested:
    st.session_state["target_column"] = suggested

st.markdown("---")
st.info("👉 Continue to the **Recommendations** page to get AI-powered model suggestions.")
