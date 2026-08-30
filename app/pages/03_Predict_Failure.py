import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import numpy as np
import pandas as pd
from src.data.loader import DataLoader
from src.services.prediction_service import MaintenanceDecisionEngine
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="Predict Failure — IndustrialAI", page_icon="⚡", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">⚡ Predictive Risk & Health Analysis</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Interactive on-demand failure risk estimation, health score calculation, and maintenance decision support.</p>
    </div>
    """,
    unsafe_allow_html=True
)

engine = MaintenanceDecisionEngine()

st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
st.markdown("### 🎛️ Asset Parameter Controls")

col1, col2, col3 = st.columns(3)
with col1:
    temp = st.slider("Temperature (°C)", 20.0, 150.0, 72.0)
    vib = st.slider("Vibration RMS (mm/s)", 0.1, 15.0, 2.5)
    press = st.slider("Pressure (bar)", 1.0, 10.0, 3.2)
with col2:
    volt = st.slider("Supply Voltage (V)", 180.0, 260.0, 220.0)
    curr = st.slider("Current Draw (A)", 2.0, 40.0, 14.0)
    power = st.slider("Power Consumption (kW)", 5.0, 100.0, 35.0)
with col3:
    tool_wear = st.slider("Tool Wear Index", 0.0, 250.0, 45.0)
    op_hours = st.number_input("Cumulative Operating Hours", 100.0, 50000.0, 2500.0)
    days_maint = st.number_input("Days Since Last Maintenance", 0.0, 365.0, 20.0)

# Risk & Health evaluation logic
temp_risk = max(0.0, (temp - 75.0) / 45.0)
vib_risk = max(0.0, (vib - 4.5) / 5.0)
wear_risk = max(0.0, (tool_wear - 150.0) / 100.0)

failure_prob = min(0.99, max(0.02, 0.03 + 0.40 * temp_risk + 0.35 * vib_risk + 0.20 * wear_risk))

predicted_type = "No Failure"
if failure_prob > 0.40:
    if temp > 90.0:
        predicted_type = "Overheating"
    elif vib > 6.0:
        predicted_type = "Mechanical Failure"
    elif tool_wear > 175.0:
        predicted_type = "Tool Wear"
    else:
        predicted_type = "Other"

if st.button("🚀 Calculate Failure Risk & Asset Health", type="primary"):
    res = engine.evaluate_machine_health(
        failure_prob=failure_prob,
        predicted_failure_type=predicted_type,
        temp_val=temp,
        vib_val=vib,
        operating_hours=op_hours,
        days_since_maint=days_maint
    )

    st.markdown("---")
    st.markdown("### 📊 Asset Health & Decision Support Results")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Health Score</div><div class="telemetry-val">{res["health_score"]} <span class="telemetry-unit">/100</span></div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Failure Probability</div><div class="telemetry-val">{res["failure_probability_pct"]}</div></div>', unsafe_allow_html=True)
    with c3:
        badge_cls = "badge-critical" if res["risk_level"] == "Critical" else ("badge-high" if res["risk_level"] == "High" else "badge-low")
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Risk Level</div><div style="margin-top:4px;"><span class="{badge_cls}">{res["risk_level"]}</span></div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Priority</div><div class="telemetry-val" style="font-size:18px;">{res["maintenance_priority"]}</div></div>', unsafe_allow_html=True)

    st.markdown(f"<br>**Predicted Failure Mode:** `{res['predicted_failure_type']}`", unsafe_allow_html=True)
    
    st.markdown("### 💡 Recommended Actions:")
    for act in res["recommended_actions"]:
        st.markdown(f"- {act}")

st.markdown('</div>', unsafe_allow_html=True)
