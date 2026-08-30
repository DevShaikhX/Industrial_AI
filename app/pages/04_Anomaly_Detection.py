import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
from src.data.loader import DataLoader
from src.services.anomaly_service import AnomalyService
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="Anomaly Detection — IndustrialAI", page_icon="🚨", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">🚨 Isolation Forest Anomaly Detection</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Detect unexpected multi-dimensional sensor anomalies and pinpoint affected sensor parameters.</p>
    </div>
    """,
    unsafe_allow_html=True
)

anomaly_svc = AnomalyService()
loader = DataLoader()

try:
    sensor_df = loader.load_raw_csv("sensor_readings.csv")
    
    with st.spinner("Executing Isolation Forest Model..."):
        anom_df = anomaly_svc.detect_anomalies(sensor_df)
        summary = anomaly_svc.get_anomaly_summary(anom_df)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Total Anomalies</div><div class="telemetry-val" style="color:#f87171;">{summary["total_anomalies"]}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Anomaly Rate</div><div class="telemetry-val">{summary["anomaly_rate_pct"]}%</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Abnormal Machine Count</div><div class="telemetry-val">{len(summary["top_abnormal_machines"])}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    st.markdown("### 🚨 Detected Sensor Anomalies Log")
    anomalies_only = anom_df[anom_df["anomaly_status"] == "Anomaly"]
    st.dataframe(
        anomalies_only[["machine_id", "timestamp", "temperature", "vibration", "pressure", "anomaly_score", "affected_sensor"]],
        use_container_width=True,
        height=450
    )
    st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error executing anomaly detection: {e}")
