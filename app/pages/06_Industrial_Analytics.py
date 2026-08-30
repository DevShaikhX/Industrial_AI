import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import plotly.express as px
from src.data.loader import DataLoader
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="Industrial Analytics — IndustrialAI", page_icon="📊", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">📊 Plant Industrial Analytics</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Plant-level utilization metrics, failure distributions, cost breakdowns, and multi-sensor correlations.</p>
    </div>
    """,
    unsafe_allow_html=True
)

loader = DataLoader()
try:
    data_dict = loader.load_all_raw()
    sensor_df = data_dict["sensor_readings"]
    failures_df = data_dict["failures"]
    maint_df = data_dict["maintenance"]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown("### Failure Category Distribution")
        if not failures_df.empty:
            fail_fig = px.pie(failures_df, names="failure_type", hole=0.4, template="plotly_dark")
            fail_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320)
            st.plotly_chart(fail_fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown("### Maintenance Cost by Machine Type")
        if not maint_df.empty and "machine_id" in maint_df.columns:
            maint_m = pd.merge(maint_df, data_dict["machines"][["machine_id", "machine_type"]], on="machine_id", how="left")
            cost_df = maint_m.groupby("machine_type")["cost"].sum().reset_index()
            cost_fig = px.bar(cost_df, x="machine_type", y="cost", template="plotly_dark", color_discrete_sequence=["#8b5cf6"])
            cost_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320)
            st.plotly_chart(cost_fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    st.markdown("### Multi-Sensor Scatter Correlation (Vibration vs Temperature)")
    scatter_fig = px.scatter(
        sensor_df.sample(min(2000, len(sensor_df)), random_state=42),
        x="vibration",
        y="temperature",
        color="failure",
        template="plotly_dark",
        color_continuous_scale=["#3b82f6", "#ef4444"],
        hover_data=["machine_id"]
    )
    scatter_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=400)
    st.plotly_chart(scatter_fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error loading analytics: {e}")
