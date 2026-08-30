import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import streamlit as st
import pandas as pd
from src.data.loader import DataLoader
from src.services.prediction_service import MaintenanceDecisionEngine
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="Reports & Export — IndustrialAI", page_icon="📄", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">📄 Plant Health Reports & Data Export</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Generate, review, and export plant health summaries and asset risk reports in CSV and JSON formats.</p>
    </div>
    """,
    unsafe_allow_html=True
)

loader = DataLoader()
engine = MaintenanceDecisionEngine()

try:
    data_dict = loader.load_all_raw()
    machines_df = data_dict["machines"]
    sensor_df = data_dict["sensor_readings"]

    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    st.markdown("### 🏭 Plant Fleet Health Summary Report")
    
    report_rows = []
    for idx, row in machines_df.iterrows():
        m_id = row["machine_id"]
        m_sens = sensor_df[sensor_df["machine_id"] == m_id]
        
        last_temp = float(m_sens["temperature"].iloc[-1]) if not m_sens.empty else 60.0
        last_vib = float(m_sens["vibration"].iloc[-1]) if not m_sens.empty else 2.0
        fail_prob = 0.85 if last_temp > 90.0 or last_vib > 6.0 else 0.08

        res = engine.evaluate_machine_health(
            failure_prob=fail_prob,
            temp_val=last_temp,
            vib_val=last_vib,
            operating_hours=float(row["operating_hours"])
        )

        report_rows.append({
            "Machine ID": m_id,
            "Type": row["machine_type"],
            "Status": row["status"],
            "Health Score": res["health_score"],
            "Failure Probability": res["failure_probability_pct"],
            "Risk Level": res["risk_level"],
            "Priority": res["maintenance_priority"]
        })

    report_df = pd.DataFrame(report_rows)
    st.dataframe(report_df, use_container_width=True, height=450)

    st.markdown("---")
    st.markdown("### 📥 Enterprise Data Export")
    col_csv, col_json = st.columns(2)
    with col_csv:
        csv_data = report_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="💾 Download Plant Report (CSV)",
            data=csv_data,
            file_name="industrialai_plant_report.csv",
            mime="text/csv"
        )
    with col_json:
        json_data = report_df.to_json(orient="records", indent=4).encode("utf-8")
        st.download_button(
            label="💾 Download Plant Report (JSON)",
            data=json_data,
            file_name="industrialai_plant_report.json",
            mime="application/json"
        )
    st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error generating plant reports: {e}")
