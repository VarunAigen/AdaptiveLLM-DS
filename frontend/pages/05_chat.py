"""
AdaptiveLLM-DS — Page 05: Chat Interface

Conversational interface for interacting with the LLM
data science advisor. Ask questions about your data,
models, or request custom analysis.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st

st.set_page_config(page_title="Chat | AdaptiveLLM-DS", page_icon="💬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.chat-hero h1 {
    font-size: 2rem;
    background: linear-gradient(135deg, #EC4899, #F59E0B);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.assistant-msg {
    background: linear-gradient(135deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
    border: 1px solid rgba(124,58,237,0.15);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    color: #CBD5E1;
    line-height: 1.6;
}
.user-msg {
    background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(59,130,246,0.15));
    border: 1px solid rgba(124,58,237,0.2);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    color: #E2E8F0;
    line-height: 1.6;
    text-align: right;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="chat-hero">
    <h1>💬 AI Data Science Advisor</h1>
    <p style="color:#94A3B8;">Ask questions about your data, models, or request custom analysis</p>
</div>
""", unsafe_allow_html=True)

# ── Initialize chat history ───────────────────────────────────────────
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = [
        {
            "role": "assistant",
            "content": (
                "👋 Hello! I'm your AI Data Science Advisor. I can help you with:\n\n"
                "- **Understanding your data** — Ask about column distributions, correlations, or outliers\n"
                "- **Model selection** — Why a specific model was recommended\n"
                "- **Results interpretation** — What your metrics and feature importances mean\n"
                "- **Best practices** — Data preprocessing, feature engineering tips\n\n"
                "Upload a dataset on the **Upload** page to get started, or ask me anything!"
            ),
        }
    ]

# ── Context sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 Current Context")

    if "uploaded_filename" in st.session_state:
        st.markdown(f"**Dataset:** `{st.session_state['uploaded_filename']}`")
    else:
        st.markdown("**Dataset:** None uploaded")

    if "metadata" in st.session_state:
        m = st.session_state["metadata"]
        st.markdown(f"**Shape:** {m['num_rows']:,} × {m['num_columns']}")
        st.markdown(f"**Target:** `{st.session_state.get('target_column', 'Not set')}`")
    
    if "rec_result" in st.session_state:
        r = st.session_state["rec_result"]
        st.markdown(f"**Task:** {r.get('detected_task_type', 'N/A')}")
        st.markdown(f"**Domain:** {r.get('detected_domain', 'N/A')}")

    if "train_result" in st.session_state:
        t = st.session_state["train_result"]
        st.markdown(f"**Trained Model:** `{t.get('model_name', 'N/A')}`")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state["chat_messages"] = [st.session_state["chat_messages"][0]]
        st.rerun()

    st.markdown("### 💡 Quick Questions")
    quick_questions = [
        "What does my data look like?",
        "Why was this model recommended?",
        "Explain the feature importances",
        "How can I improve accuracy?",
        "What preprocessing was applied?",
    ]
    for q in quick_questions:
        if st.button(q, key=f"quick_{q}", use_container_width=True):
            st.session_state["chat_messages"].append({"role": "user", "content": q})
            st.session_state["_pending_question"] = q
            st.rerun()


# ── Build context for responses ───────────────────────────────────────
def build_context() -> str:
    """Build context string from session state for the advisor."""
    ctx_parts = []

    if "metadata" in st.session_state:
        m = st.session_state["metadata"]
        ctx_parts.append(
            f"Dataset: {m.get('filename', 'unknown')} with {m['num_rows']:,} rows "
            f"and {m['num_columns']} columns. "
            f"Numeric: {m['numeric_columns']}, Categorical: {m['categorical_columns']}. "
            f"Null rate: {m['null_percentage']}%. "
            f"Suggested target: {m.get('suggested_target', 'N/A')}."
        )

    if "rec_result" in st.session_state:
        r = st.session_state["rec_result"]
        recs = r.get("recommendations", [])
        model_list = ", ".join(f"{rec['model_name']} ({rec['score']:.0%})" for rec in recs[:3])
        ctx_parts.append(
            f"Task type: {r.get('detected_task_type', 'N/A')}. "
            f"Domain: {r.get('detected_domain', 'N/A')}. "
            f"Top models: {model_list}."
        )

    if "train_result" in st.session_state:
        t = st.session_state["train_result"]
        metrics = t.get("metrics", {})
        metric_str = ", ".join(f"{k}={v}" for k, v in metrics.items() if v is not None)
        ctx_parts.append(
            f"Trained model: {t.get('model_name', 'N/A')}. "
            f"Metrics: {metric_str}. "
            f"Training time: {t.get('training_time_seconds', 0):.1f}s."
        )

    return " | ".join(ctx_parts) if ctx_parts else "No data uploaded yet."


def generate_response(user_msg: str) -> str:
    """Generate a contextual response based on available data."""
    ctx = build_context()
    msg_lower = user_msg.lower()

    # Data questions
    if any(w in msg_lower for w in ["data", "dataset", "look like", "describe", "shape"]):
        if "metadata" in st.session_state:
            m = st.session_state["metadata"]
            cols_info = []
            for c in m["columns"][:8]:
                info = f"  - **{c['name']}** ({c['dtype']})"
                if c.get("null_percentage", 0) > 0:
                    info += f" — {c['null_percentage']}% missing"
                cols_info.append(info)

            return (
                f"📊 Your dataset **{m.get('filename', '')}** has:\n\n"
                f"- **{m['num_rows']:,}** rows × **{m['num_columns']}** columns\n"
                f"- **{m['numeric_columns']}** numeric, **{m['categorical_columns']}** categorical columns\n"
                f"- **{m['null_percentage']}%** overall missing values\n"
                f"- **{m['duplicate_percentage']}%** duplicate rows\n\n"
                f"**Columns:**\n" + "\n".join(cols_info) +
                (f"\n\n🎯 Suggested target column: **`{m.get('suggested_target')}`**" if m.get("suggested_target") else "")
            )
        return "📁 No dataset uploaded yet. Head to the **Upload** page to get started!"

    # Model recommendation questions
    if any(w in msg_lower for w in ["recommend", "model", "why", "chosen", "selected"]):
        if "rec_result" in st.session_state:
            r = st.session_state["rec_result"]
            recs = r.get("recommendations", [])
            if recs:
                top = recs[0]
                return (
                    f"🧠 The top recommended model is **{top['model_name']}** "
                    f"(confidence: {top['score']:.0%}).\n\n"
                    f"**Why:** {top.get('rationale', 'N/A')}\n\n"
                    f"**Task type:** {r.get('detected_task_type', 'N/A').replace('_', ' ').title()}\n"
                    f"**Domain:** {r.get('detected_domain', 'general').title()}\n\n"
                    f"**Pros:** " + ", ".join(top.get("pros", [])) + "\n"
                    f"**Cons:** " + ", ".join(top.get("cons", []))
                )
        return "🧠 No recommendations generated yet. Go to the **Recommendations** page first!"

    # Feature importance questions
    if any(w in msg_lower for w in ["feature", "importance", "shap", "explain"]):
        if "train_result" in st.session_state:
            t = st.session_state["train_result"]
            fi = t.get("feature_importances", [])
            if fi:
                lines = []
                for f in fi[:5]:
                    lines.append(f"  - **{f['feature_name']}**: {f['importance_score']:.4f}")
                    if f.get("explanation"):
                        lines.append(f"    _{f['explanation']}_")
                return "📈 **Top Feature Importances:**\n\n" + "\n".join(lines)
        return "📈 No training results yet. Train a model on the **Results** page first!"

    # Accuracy improvement
    if any(w in msg_lower for w in ["improve", "accuracy", "better", "performance"]):
        return (
            "🚀 Here are some ways to improve your model's performance:\n\n"
            "1. **Feature Engineering** — Create interaction features, polynomial features, or domain-specific transformations\n"
            "2. **Handle Class Imbalance** — Use SMOTE, class weights, or cost-sensitive learning\n"
            "3. **Increase Optuna Trials** — More HPO iterations can find better hyperparameters\n"
            "4. **Try Ensemble Methods** — Combine predictions from multiple models\n"
            "5. **Clean the Data** — Remove outliers, handle missing values more carefully\n"
            "6. **Collect More Data** — If possible, more training samples usually help\n"
            "7. **Feature Selection** — Remove low-importance features to reduce noise"
        )

    # Preprocessing questions
    if any(w in msg_lower for w in ["preprocess", "preprocessing", "pipeline", "clean"]):
        return (
            "⚙️ The AdaptiveLLM-DS pipeline applies these preprocessing steps automatically:\n\n"
            "1. **Numeric columns**: Median imputation → Standard scaling\n"
            "2. **Categorical columns**: Most-frequent imputation → One-hot encoding\n"
            "3. **High-cardinality columns** (>50 unique): Dropped automatically\n"
            "4. **Datetime columns**: Dropped (time-series features would need custom engineering)\n"
            "5. **Target encoding**: LabelEncoder for categorical targets\n\n"
            "All preprocessing is embedded in a Scikit-learn Pipeline for reproducibility."
        )

    # Default response
    return (
        f"🤖 Thanks for your question! Here's what I know about your current session:\n\n"
        f"**Context:** {ctx}\n\n"
        f"I can help with:\n"
        f"- 📊 **Data understanding** — describe, distributions, quality\n"
        f"- 🧠 **Model selection** — why models were recommended\n"
        f"- 📈 **Results** — metrics, features, improvements\n"
        f"- ⚙️ **Pipeline** — preprocessing, code generation\n\n"
        f"Try asking a more specific question!"
    )


# ── Chat Display ──────────────────────────────────────────────────────
for msg in st.session_state["chat_messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Handle pending quick question ─────────────────────────────────────
if "_pending_question" in st.session_state:
    question = st.session_state.pop("_pending_question")
    response = generate_response(question)
    st.session_state["chat_messages"].append({"role": "assistant", "content": response})
    st.rerun()

# ── Chat Input ────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask me anything about your data or models..."):
    st.session_state["chat_messages"].append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    response = generate_response(prompt)
    st.session_state["chat_messages"].append({"role": "assistant", "content": response})

    with st.chat_message("assistant"):
        st.markdown(response)
