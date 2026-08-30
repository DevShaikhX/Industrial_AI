import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
from src.data.loader import DataLoader
from src.services.maintenance_service import MaintenanceService
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="Maintenance History — IndustrialAI", page_icon="🔧", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">🔧 Maintenance History & Log Analytics</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Historical maintenance events, downtime tracking, component replacements, and technician notes.</p>
    </div>
    """,
    unsafe_allow_html=True
)

loader = DataLoader()
try:
    maint_df = loader.load_raw_csv("maintenance.csv")
    kpis = MaintenanceService.compute_maintenance_kpis(maint_df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Total Events</div><div class="telemetry-val">{kpis["total_events"]}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Cumulative Downtime</div><div class="telemetry-val">{kpis["total_downtime"]} <span class="telemetry-unit">hrs</span></div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Total Maintenance Cost</div><div class="telemetry-val">${kpis["total_cost"]:,.2f}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="telemetry-tile"><div class="telemetry-label">Avg Event Cost</div><div class="telemetry-val">${kpis["average_cost"]:,.2f}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    m_type_filter = st.multiselect("Filter by Maintenance Type", options=list(maint_df["maintenance_type"].unique()), default=list(maint_df["maintenance_type"].unique()))
    filtered_maint = maint_df[maint_df["maintenance_type"].isin(m_type_filter)]

    st.dataframe(filtered_maint, use_container_width=True, height=450)
    st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error loading maintenance history: {e}")
