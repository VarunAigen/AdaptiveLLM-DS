"""
AdaptiveLLM-DS — Page 04: Training Results

Trains the selected model with Optuna HPO, displays
metrics (radar/bar charts), feature importances,
generated pipeline code, and SHAP explanations.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Results | AdaptiveLLM-DS", page_icon="📈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.results-hero h1 {
    font-size: 2rem;
    background: linear-gradient(135deg, #10B981, #3B82F6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
</style>
""", unsafe_allow_html=True)

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.markdown("""
<div class="results-hero">
    <h1>📈 Training Results</h1>
    <p style="color:#94A3B8;">Model training with Optuna HPO, cross-validation, and SHAP explainability</p>
</div>
""", unsafe_allow_html=True)

# ── Check prerequisites ───────────────────────────────────────────────
if "uploaded_df" not in st.session_state:
    st.warning("⚠️ No dataset uploaded. Start from the **Upload** page.")
    st.stop()

if "selected_model" not in st.session_state:
    st.warning("⚠️ No model selected. Go to the **Recommendations** page first.")
    st.stop()

df = st.session_state["uploaded_df"]
model_name = st.session_state["selected_model"]
task_type = st.session_state.get("task_type", "classification")
target_col = st.session_state.get("target_column", None)
dataset_id = st.session_state.get("dataset_id", "local")

# ── Training Configuration ────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Training Configuration")
    st.markdown(f"**Model:** `{model_name}`")
    st.markdown(f"**Task:** `{task_type}`")

    if target_col is None:
        target_col = st.selectbox("Target Column", options=list(df.columns))
        st.session_state["target_column"] = target_col
    else:
        st.markdown(f"**Target:** `{target_col}`")

    use_optuna = st.checkbox("Use Optuna HPO", value=True, help="Bayesian hyperparameter optimization")
    n_trials = st.slider("Optuna trials", 10, 100, 30, help="More trials = better params but slower") if use_optuna else 0
    cv_folds = st.slider("Cross-validation folds", 2, 10, 5)

# ── Train ─────────────────────────────────────────────────────────────
if st.button("🚀 Start Training", type="primary", use_container_width=True):

    progress = st.progress(0, text="Initializing training pipeline...")

    with st.spinner(f"🔄 Training **{model_name}** with {'Optuna HPO' if use_optuna else 'default params'}..."):
        train_result = None

        progress.progress(10, text="Preprocessing data...")

        # Try backend
        try:
            resp = requests.post(
                f"{BACKEND_URL}/api/v1/train/",
                json={
                    "dataset_id": dataset_id,
                    "target_column": target_col,
                    "model_name": model_name,
                    "task_type": task_type,
                    "use_optuna": use_optuna,
                    "optuna_n_trials": n_trials,
                    "cross_validation_folds": cv_folds,
                },
                timeout=300,
            )
            if resp.status_code == 200:
                train_result = resp.json()
        except Exception:
            pass

        progress.progress(30, text="Training model...")

        # Fallback: local training
        if train_result is None:
            from backend.models.schemas import TaskType
            from backend.services.model_trainer import ModelTrainer
            from backend.services.pipeline_generator import PipelineGenerator

            trainer = ModelTrainer()
            generator = PipelineGenerator()

            progress.progress(50, text="Running Optuna HPO..." if use_optuna else "Training model...")

            try:
                result = trainer.train(
                    df=df,
                    target_column=target_col,
                    model_name=model_name,
                    task_type=TaskType(task_type),
                    use_optuna=use_optuna,
                    optuna_n_trials=n_trials,
                    cv_folds=cv_folds,
                )

                progress.progress(80, text="Generating pipeline code...")

                pipeline_code = generator.generate(
                    model_name=model_name,
                    task_type=TaskType(task_type),
                    target_column=target_col,
                    hyperparameters=result["best_hyperparameters"],
                    columns=list(df.columns),
                )

                train_result = {
                    "model_name": model_name,
                    "task_type": task_type,
                    "metrics": result["metrics"].model_dump(),
                    "feature_importances": [fi.model_dump() for fi in result["feature_importances"]],
                    "best_hyperparameters": result["best_hyperparameters"],
                    "training_time_seconds": result["training_time_seconds"],
                    "pipeline_code": pipeline_code,
                }
            except Exception as e:
                st.error(f"❌ Training failed: {e}")
                st.stop()

        progress.progress(100, text="✅ Training complete!")
        st.session_state["train_result"] = train_result

# ── Display Results ───────────────────────────────────────────────────
if "train_result" in st.session_state:
    result = st.session_state["train_result"]
    metrics = result["metrics"]
    importances = result.get("feature_importances", [])

    st.divider()
    st.markdown(f"### ✅ Training Complete — `{result['model_name']}`")

    # ── Metric Cards ──────────────────────────────────────────────
    from frontend.components.explainer import render_metric_card

    metric_cols = st.columns(4)

    # Build metric cards based on task type
    card_data = []
    if metrics.get("accuracy") is not None:
        card_data.append(("Accuracy", f"{metrics['accuracy']:.4f}", "🎯"))
    if metrics.get("f1_score") is not None:
        card_data.append(("F1 Score", f"{metrics['f1_score']:.4f}", "⚡"))
    if metrics.get("rmse") is not None:
        card_data.append(("RMSE", f"{metrics['rmse']:.4f}", "📉"))
    if metrics.get("r2_score") is not None:
        card_data.append(("R² Score", f"{metrics['r2_score']:.4f}", "📊"))
    if metrics.get("mae") is not None:
        card_data.append(("MAE", f"{metrics['mae']:.4f}", "📏"))
    if metrics.get("precision") is not None:
        card_data.append(("Precision", f"{metrics['precision']:.4f}", "🔍"))
    if metrics.get("recall") is not None:
        card_data.append(("Recall", f"{metrics['recall']:.4f}", "🔎"))

    card_data.append(("CV Score", f"{metrics.get('cross_val_mean', 0):.4f} ± {metrics.get('cross_val_std', 0):.4f}", "📊"))
    card_data.append(("Train Time", f"{result.get('training_time_seconds', 0):.1f}s", "⏱️"))

    for i, (label, value, icon) in enumerate(card_data[:4]):
        with metric_cols[i]:
            st.markdown(render_metric_card(label, value, icon=icon), unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────
    st.divider()
    from frontend.components.charts import metrics_radar, feature_importance_chart, cv_distribution

    tab_metrics, tab_features, tab_params, tab_code = st.tabs(
        ["📊 Metrics", "📈 Feature Importance", "⚙️ Best Params", "💻 Pipeline Code"]
    )

    with tab_metrics:
        col_l, col_r = st.columns([1, 1])
        with col_l:
            fig = metrics_radar(metrics)
            st.plotly_chart(fig, use_container_width=True)
        with col_r:
            cv_mean = metrics.get("cross_val_mean", 0)
            cv_std = metrics.get("cross_val_std", 0)
            fig = cv_distribution(cv_mean, cv_std)
            st.plotly_chart(fig, use_container_width=True)

    with tab_features:
        if importances:
            fig = feature_importance_chart(importances)
            st.plotly_chart(fig, use_container_width=True)

            # Feature explanations
            st.markdown("### 💡 Feature Insights")
            from frontend.components.explainer import render_feature_card
            for i, fi in enumerate(importances[:10]):
                render_feature_card(fi, i + 1)
        else:
            st.info("Feature importances not available for this model type.")

    with tab_params:
        params = result.get("best_hyperparameters", {})
        if params:
            st.markdown("### ⚙️ Optimized Hyperparameters")
            params_df = pd.DataFrame(
                [{"Parameter": k, "Value": str(v)} for k, v in params.items()]
            )
            st.dataframe(params_df, use_container_width=True, hide_index=True)

            if use_optuna:
                st.success(f"🎯 Found by Optuna Bayesian optimization ({n_trials} trials)")
        else:
            st.info("Using default hyperparameters.")

    with tab_code:
        code = result.get("pipeline_code", "# No code generated")
        st.markdown("### 💻 Generated Pipeline Code")
        st.markdown("This is a complete, runnable Python script for your trained pipeline:")
        st.code(code, language="python")

        st.download_button(
            "📥 Download Pipeline (.py)",
            data=code,
            file_name=f"pipeline_{model_name.lower()}.py",
            mime="text/plain",
            use_container_width=True,
        )

else:
    st.markdown("""
    <div style="text-align:center; padding:3rem 0; color:#64748B;">
        <p style="font-size:4rem; margin:0;">⚡</p>
        <p style="font-size:1.2rem;">Click "Start Training" to train your selected model</p>
        <p style="font-size:0.9rem;">Includes Optuna HPO, cross-validation, and SHAP explainability</p>
    </div>
    """, unsafe_allow_html=True)
