"""
AdaptiveLLM-DS — Page 01: Upload Dataset

Drag-and-drop file upload for CSV/Excel datasets with
live preview and validation feedback.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Upload | AdaptiveLLM-DS", page_icon="📤", layout="wide")

# ── Custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.upload-hero {
    text-align: center;
    padding: 2rem 0 1rem;
}
.upload-hero h1 {
    font-size: 2.2rem;
    background: linear-gradient(135deg, #7C3AED, #3B82F6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.upload-hero p { color: #94A3B8; font-size: 1.05rem; }
.stat-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
    border: 1px solid rgba(124,58,237,0.15);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
}
.stat-card .value { font-size: 1.8rem; font-weight: 700; color: #E2E8F0; }
.stat-card .label { font-size: 0.75rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 1px; }
.preview-header { color: #7C3AED; font-size: 1.2rem; font-weight: 600; margin-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ── Header ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="upload-hero">
    <h1>📤 Upload Your Dataset</h1>
    <p>Upload a CSV or Excel file to begin your AI-powered analysis</p>
</div>
""", unsafe_allow_html=True)

# ── Upload Area ────────────────────────────────────────────────────────
col_left, col_right = st.columns([2, 1])

with col_left:
    uploaded_file = st.file_uploader(
        "Choose a dataset file",
        type=["csv", "xlsx", "xls"],
        help="Maximum file size: 100 MB. Supported formats: CSV, Excel (.xlsx, .xls)",
    )

with col_right:
    st.markdown("### 📋 Supported Formats")
    st.markdown("""
    - **CSV** — Comma-separated values
    - **XLSX** — Excel workbook
    - **XLS** — Legacy Excel format
    """)
    st.markdown("### ⚡ Quick Tips")
    st.markdown("""
    - Ensure your data has **column headers**
    - Remove any **metadata rows** at the top
    - The system auto-detects the **target column**
    """)

# ── Process Upload ─────────────────────────────────────────────────────
if uploaded_file is not None:
    st.divider()

    # Read locally for preview
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"❌ Failed to read file: {e}")
        st.stop()

    # ── Stats Row ──────────────────────────────────────────────────
    st.markdown('<p class="preview-header">📊 Dataset Overview</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="stat-card">
            <div class="value">{df.shape[0]:,}</div>
            <div class="label">Rows</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="stat-card">
            <div class="value">{df.shape[1]}</div>
            <div class="label">Columns</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        null_pct = round(df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100, 1) if df.size else 0
        st.markdown(f"""<div class="stat-card">
            <div class="value">{null_pct}%</div>
            <div class="label">Missing Values</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        dup_pct = round(df.duplicated().sum() / len(df) * 100, 1) if len(df) else 0
        st.markdown(f"""<div class="stat-card">
            <div class="value">{dup_pct}%</div>
            <div class="label">Duplicates</div>
        </div>""", unsafe_allow_html=True)

    # ── Data Preview ───────────────────────────────────────────────
    st.markdown('<p class="preview-header">🔍 Data Preview (first 10 rows)</p>', unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True, height=350)

    # ── Column Info ────────────────────────────────────────────────
    with st.expander("📋 Column Details", expanded=False):
        col_info = pd.DataFrame({
            "Column": df.columns,
            "Type": [str(dt) for dt in df.dtypes],
            "Non-Null": [int(df[c].notna().sum()) for c in df.columns],
            "Null %": [round(df[c].isnull().sum() / len(df) * 100, 1) for c in df.columns],
            "Unique": [df[c].nunique() for c in df.columns],
        })
        st.dataframe(col_info, use_container_width=True, hide_index=True)

    # ── Store in session & Send to Backend ─────────────────────────
    st.session_state["uploaded_df"] = df
    st.session_state["uploaded_filename"] = uploaded_file.name
    st.session_state["uploaded_file_bytes"] = uploaded_file.getvalue()

    st.divider()

    # Try backend upload
    col_a, col_b = st.columns([1, 2])
    with col_a:
        if st.button("🚀 Send to Backend for Analysis", type="primary", use_container_width=True):
            with st.spinner("Uploading to backend..."):
                try:
                    uploaded_file.seek(0)
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
                    resp = requests.post(f"{BACKEND_URL}/api/v1/upload/", files=files, timeout=30)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state["dataset_id"] = data["dataset_id"]
                        st.success(f"✅ Dataset uploaded! ID: `{data['dataset_id']}`")
                        st.info("👉 Navigate to the **Analysis** page to continue.")
                    else:
                        st.error(f"Backend error: {resp.text}")
                except requests.ConnectionError:
                    # Fallback: work in local-only mode
                    import hashlib
                    fake_id = hashlib.sha256(uploaded_file.name.encode()).hexdigest()[:16]
                    st.session_state["dataset_id"] = fake_id
                    st.warning("⚠️ Backend not running. Using **local-only mode**.")
                    st.info("👉 Navigate to the **Analysis** page to continue with local analysis.")
                except Exception as e:
                    st.error(f"Error: {e}")

    with col_b:
        if "dataset_id" in st.session_state:
            st.markdown(f"""
            <div style="background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.3);
                 border-radius:8px; padding:14px; margin-top:6px;">
                <span style="color:#10B981; font-weight:600;">✅ Dataset Ready</span>
                <span style="color:#94A3B8; margin-left:10px;">ID: {st.session_state['dataset_id']}</span>
            </div>
            """, unsafe_allow_html=True)
else:
    # Empty state
    st.markdown("""
    <div style="text-align:center; padding:4rem 0; color:#64748B;">
        <p style="font-size:4rem; margin:0;">📁</p>
        <p style="font-size:1.2rem;">Drag and drop a file above or click to browse</p>
        <p style="font-size:0.9rem;">Your data stays private — all processing happens locally</p>
    </div>
    """, unsafe_allow_html=True)
