import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import plotly.express as px
from src.data.loader import DataLoader
from src.statistics.analysis import StatisticalAnalyzer
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar
from app.components.charts import create_correlation_heatmap

st.set_page_config(page_title="Statistics & Math — IndustrialAI", page_icon="📐", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">📐 Applied Statistics & Mathematical Foundations</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Descriptive metrics, empirical probabilities, hypothesis testing, linear algebra, and gradient descent optimization.</p>
    </div>
    """,
    unsafe_allow_html=True
)

analyzer = StatisticalAnalyzer()
loader = DataLoader()

try:
    sensor_df = loader.load_raw_csv("sensor_readings.csv")
    machines_df = loader.load_raw_csv("machines.csv")

    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Descriptive Stats", "🎲 Probabilities", "🔄 Correlation & Covariance", "🧪 Hypothesis Tests", "🧮 Math & Optimization"])

    with tab1:
        st.markdown("### Descriptive Statistics Summary")
        sensor_cols = ["temperature", "vibration", "pressure", "voltage", "current", "rpm", "power_consumption"]
        df_desc = analyzer.compute_descriptive_stats(sensor_df, sensor_cols)
        st.dataframe(df_desc, use_container_width=True)

    with tab2:
        st.markdown("### Empirical & Conditional Probabilities")
        probs = analyzer.calculate_probabilities(sensor_df)
        for k, v in probs.items():
            st.markdown(f"- **{k}:** `<span style='color:#60a5fa; font-weight:700;'>{v:.4f} ({v*100:.2f}%)</span>`", unsafe_allow_html=True)

    with tab3:
        st.markdown("### Correlation & Covariance Matrices")
        sensor_cols = ["temperature", "vibration", "pressure", "power_consumption"]
        cov_m, corr_m = analyzer.compute_correlation_and_covariance(sensor_df, sensor_cols)
        fig_corr = create_correlation_heatmap(corr_m)
        fig_corr.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_corr, use_container_width=True)

    with tab4:
        st.markdown("### Hypothesis Testing Results")
        df_merged = pd.merge(sensor_df, machines_df[["machine_id", "machine_type"]], on="machine_id", how="left")
        test_res = analyzer.perform_hypothesis_testing(df_merged)

        for test_name, t_info in test_res.items():
            with st.expander(f"Test: {t_info['research_question']}"):
                st.write(f"**H0:** {t_info['H0']}")
                st.write(f"**H1:** {t_info['H1']}")
                st.write(f"**P-Value:** `{t_info['p_value']:.6f}`")
                st.info(f"**Conclusion:** {t_info['conclusion']}")

    with tab5:
        st.markdown("### NumPy Linear Algebra Operations")
        linalg_res = analyzer.demonstrate_linear_algebra()
        st.json(linalg_res)

        st.markdown("---")
        st.markdown("### Gradient Descent Cost Reduction Curve")
        gd_res = analyzer.demonstrate_gradient_descent(lr=0.01, iterations=100)
        fig_gd = px.line(y=gd_res["cost_history"], labels={"x": "Iteration (x10)", "y": "MSE Cost"}, template="plotly_dark")
        fig_gd.update_traces(line=dict(color="#8b5cf6", width=2.5))
        fig_gd.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300)
        st.plotly_chart(fig_gd, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error executing statistical module: {e}")
