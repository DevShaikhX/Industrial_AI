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

st.set_page_config(page_title="Sensor Telemetry — IndustrialAI", page_icon="📈", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">📈 Real-Time Sensor Telemetry Monitoring</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Interactive time-series telemetry charts and operational parameter tracking for individual assets.</p>
    </div>
    """,
    unsafe_allow_html=True
)

loader = DataLoader()
try:
    sensor_df = loader.load_raw_csv("sensor_readings.csv")
    sensor_df["timestamp"] = pd.to_datetime(sensor_df["timestamp"])

    machines = sorted(list(sensor_df["machine_id"].unique()))
    
    col_sel1, col_sel2 = st.columns([1, 2])
    with col_sel1:
        selected_machine = st.selectbox("Select Machine Asset ID", machines)
    with col_sel2:
        sensor_choice = st.selectbox("Select Sensor Metric", ["temperature", "vibration", "pressure", "power_consumption", "voltage", "current", "rpm", "tool_wear"])

    m_sensor_df = sensor_df[sensor_df["machine_id"] == selected_machine].sort_values(by="timestamp")

    # Sensor telemetry metrics grid
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Avg Temperature</div><div class="telemetry-val">{m_sensor_df["temperature"].mean():.1f} <span class="telemetry-unit">°C</span></div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Avg Vibration</div><div class="telemetry-val">{m_sensor_df["vibration"].mean():.2f} <span class="telemetry-unit">mm/s</span></div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Avg Pressure</div><div class="telemetry-val">{m_sensor_df["pressure"].mean():.2f} <span class="telemetry-unit">bar</span></div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Avg Power</div><div class="telemetry-val">{m_sensor_df["power_consumption"].mean():.1f} <span class="telemetry-unit">kW</span></div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    
    fig = px.line(
        m_sensor_df,
        x="timestamp",
        y=sensor_choice,
        title=f"Machine {selected_machine} — {sensor_choice.replace('_', ' ').title()} Telemetry Trend",
        template="plotly_dark"
    )
    fig.update_traces(line=dict(color="#8b5cf6", width=2.5))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error loading telemetry data: {e}")
