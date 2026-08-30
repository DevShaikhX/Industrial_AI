import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
from src.utils.config import MODELS_DIR
from src.utils.helpers import load_json
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar
from app.components.charts import create_confusion_matrix_chart

st.set_page_config(page_title="ML Leaderboard — IndustrialAI", page_icon="🏆", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">🏆 Dynamic ML Model Leaderboard</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Dynamic ranking and comparative evaluation across supervised machine learning classification metrics.</p>
    </div>
    """,
    unsafe_allow_html=True
)

results_file = MODELS_DIR / "ml" / "model_comparison_results.json"

try:
    if results_file.exists():
        results_data = load_json(results_file)
        df_comp = pd.DataFrame(results_data)

        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        metric_choice = st.selectbox(
            "Sort Leaderboard By Metric:",
            ["recall", "precision", "f1_score", "accuracy", "roc_auc", "pr_auc", "cv_mean"],
            index=0
        )

        df_sorted = df_comp.sort_values(by=metric_choice, ascending=False).reset_index(drop=True)
        top_model = df_sorted.iloc[0]["model_name"]
        
        st.markdown(f'<div style="background:rgba(139,92,246,0.15); border:1px solid rgba(139,92,246,0.3); padding:12px; border-radius:8px; color:#a78bfa; font-weight:700; margin-bottom:15px;">🥇 Highest Performing Model ({metric_choice.upper()}): {top_model} ({df_sorted.iloc[0][metric_choice]})</div>', unsafe_allow_html=True)

        display_cols = ["model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "cv_mean", "cv_std"]
        display_cols = [c for c in display_cols if c in df_sorted.columns]
        st.dataframe(df_sorted[display_cols], use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown("### 📊 Confusion Matrix Visualizer")
        selected_model_name = st.selectbox("Select Model", df_sorted["model_name"].tolist())
        sel_row = df_sorted[df_sorted["model_name"] == selected_model_name].iloc[0]
        
        if "confusion_matrix" in sel_row and sel_row["confusion_matrix"]:
            fig_cm = create_confusion_matrix_chart(sel_row["confusion_matrix"], labels=["Normal", "Failure"])
            fig_cm.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_cm, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.warning("No saved model evaluation results found.")

except Exception as e:
    st.error(f"Error loading model comparison dashboard: {e}")
