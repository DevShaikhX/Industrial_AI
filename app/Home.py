import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.data.loader import DataLoader
from src.services.analytics_service import AnalyticsService
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar

st.set_page_config(
    page_title="Predictive Maintenance — IndustrialAI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

inject_custom_css()
render_sidebar()

# 1. Top Header & Control Bar
header_col1, header_col2 = st.columns([3, 2])
with header_col1:
    st.markdown(
        """
        <div style="margin-bottom: 5px;">
            <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">Predictive Maintenance</h1>
            <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">AI models analyze sensor data to predict failures 48–72 hours in advance.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
with header_col2:
    st.markdown(
        """
        <div style="display: flex; gap: 10px; justify-content: flex-end; align-items: center; height: 100%;">
            <span style="background:#161f33; border:1px solid #232f48; padding:8px 14px; border-radius:8px; font-size:12px; color:#cbd5e1; font-weight:600;">Asset Scope: All Assets</span>
            <span style="background:#161f33; border:1px solid #232f48; padding:8px 14px; border-radius:8px; font-size:12px; color:#cbd5e1; font-weight:600;">📅 Last 24 Hours</span>
            <span style="background:#7c3aed; color:#ffffff; padding:8px 16px; border-radius:8px; font-size:12px; font-weight:700; cursor:pointer;">+ Schedule Work Order</span>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# 2. Critical Alert Banner
st.markdown(
    """
    <div class="alert-banner-critical">
        <div style="display: flex; align-items: center; gap: 10px;">
            <span style="font-size: 16px;">⚠️</span>
            <span><strong>1 Critical Alert</strong> &nbsp;|&nbsp; Machine M-014 &nbsp;➔&nbsp; Spindle bearing failure predicted in ~58 hours</span>
        </div>
        <span style="color: #f87171; text-decoration: underline; cursor: pointer; font-size: 13px;">View Details ➔</span>
    </div>
    """,
    unsafe_allow_html=True
)

# 3. Main Split View: Critical Asset Spotlight & Vibration Trend Chart
col_left, col_right = st.columns([5, 6])

with col_left:
    st.markdown(
        """
        <div class="dark-panel">
            <div class="dark-panel-header">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span class="dark-panel-title">M-014 • CNC Spindle Assembly</span>
                    <span class="badge-critical">CRITICAL</span>
                </div>
            </div>
            
            <div style="display: flex; gap: 20px; align-items: center; margin-bottom: 20px;">
                <div style="flex: 1; background: #0d121f; border-radius: 10px; padding: 15px; border: 1px solid #1e293b; text-align: center;">
                    <div style="font-size: 11px; color: #94a3b8; font-weight: 600; text-transform: uppercase;">Failure Prediction</div>
                    <div style="font-size: 26px; font-weight: 800; color: #f87171; margin: 4px 0;">~58 hrs</div>
                    <div style="font-size: 11px; color: #64748b;">Remaining Until Failure</div>
                </div>
                
                <div style="flex: 1; background: #0d121f; border-radius: 10px; padding: 15px; border: 1px solid #1e293b; text-align: center;">
                    <div style="font-size: 11px; color: #94a3b8; font-weight: 600; text-transform: uppercase;">Risk Level</div>
                    <div style="font-size: 20px; font-weight: 800; color: #fbbf24; margin: 6px 0;">HIGH</div>
                    <div style="height: 6px; background: linear-gradient(90deg, #10b981 0%, #fbbf24 60%, #ef4444 100%); border-radius: 3px;"></div>
                </div>
            </div>

            <!-- Telemetry Mini Tiles Grid -->
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;">
                <div class="telemetry-tile">
                    <div class="telemetry-label">Vibration RMS</div>
                    <div class="telemetry-val">3.8 <span class="telemetry-unit">mm/s</span></div>
                    <div class="telemetry-delta-up">↑ 18% vs base</div>
                </div>
                <div class="telemetry-tile">
                    <div class="telemetry-label">Bearing Temp</div>
                    <div class="telemetry-val">82 <span class="telemetry-unit">°C</span></div>
                    <div class="telemetry-delta-up">↑ 14% vs base</div>
                </div>
                <div class="telemetry-tile">
                    <div class="telemetry-label">Current Draw</div>
                    <div class="telemetry-val">14.2 <span class="telemetry-unit">A</span></div>
                    <div class="telemetry-delta-up">↑ 9% vs base</div>
                </div>
                <div class="telemetry-tile" style="text-align: center;">
                    <div class="health-circle-container">
                        <div class="health-circle-inner">
                            <div class="health-score-val">28</div>
                            <div class="health-score-denom">/100</div>
                        </div>
                    </div>
                    <div style="font-size: 10px; color: #f87171; font-weight: 700; margin-top: 4px;">Degrading</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col_right:
    # Vibration Trend Plotly Chart with Prediction Window
    st.markdown('<div class="dark-panel"><div class="dark-panel-title">Vibration Trend (RMS) & 72h Prediction Window</div>', unsafe_allow_html=True)
    
    # Generate realistic historical + predicted time series
    time_past = pd.date_range(end=pd.Timestamp.now(), periods=18, freq="h")
    time_future = pd.date_range(start=pd.Timestamp.now(), periods=12, freq="h")

    y_past = np.sin(np.linspace(0, 3, 18)) * 0.8 + 2.0 + np.random.normal(0, 0.15, 18)
    y_future = np.linspace(y_past[-1], 4.8, 12) + np.random.normal(0, 0.1, 12)

    fig = go.Figure()
    
    # Historical Trace (Purple)
    fig.add_trace(go.Scatter(
        x=time_past, y=y_past, mode="lines", name="RMS (mm/s)",
        line=dict(color="#8b5cf6", width=3)
    ))
    
    # Forecast Trace (Red Dotted)
    fig.add_trace(go.Scatter(
        x=time_future, y=y_future, mode="lines+markers", name="Prediction Window",
        line=dict(color="#ef4444", width=3, dash="dot")
    ))
    
    # Threshold Line
    fig.add_trace(go.Scatter(
        x=list(time_past) + list(time_future), y=[4.5]*30, mode="lines", name="Critical Threshold",
        line=dict(color="#f59e0b", width=1.5, dash="dash")
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=220,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, width='stretch')

    # Model Metadata Bar
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; background: #0d121f; padding: 10px 15px; border-radius: 8px; border: 1px solid #1e293b; font-size: 11px; color: #94a3b8;">
            <div>🧠 <strong>Model:</strong> Random Forest v2.4</div>
            <div>🎯 <strong>Confidence:</strong> <span style="color:#10b981; font-weight:700;">94%</span></div>
            <div>📊 <strong>Data Quality:</strong> <span style="color:#10b981; font-weight:700;">98%</span></div>
            <div>🕒 <strong>Last Updated:</strong> Just Now</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

# 4. Bottom Split: Top Risk Assets & Root Cause Analysis
b_left, b_right = st.columns([5, 6])

with b_left:
    st.markdown(
        """
        <div class="dark-panel">
            <div class="dark-panel-header">
                <span class="dark-panel-title">Top Risk Machine Assets</span>
                <span style="font-size: 12px; color: #8b5cf6; font-weight: 600; cursor: pointer;">View All Assets ➔</span>
            </div>
        """,
        unsafe_allow_html=True
    )

    loader = DataLoader()
    try:
        raw_machines = loader.load_raw_csv("machines.csv")
        # Build risk asset list
        risk_data = [
            {"Asset": "M-014", "Component": "Spindle Bearing", "Risk": "CRITICAL", "Failure In": "~58 hrs", "Status": "Attention Needed"},
            {"Asset": "M-008", "Component": "Welder Motor", "Risk": "HIGH", "Failure In": "~65 hrs", "Status": "Under Review"},
            {"Asset": "M-022", "Component": "Main Hydraulic Drive", "Risk": "MEDIUM", "Failure In": "~72 hrs", "Status": "Active"},
            {"Asset": "M-035", "Component": "Gearbox Seals", "Risk": "LOW", "Failure In": "~120 hrs", "Status": "Active"},
            {"Asset": "M-041", "Component": "Coolant Pump", "Risk": "LOW", "Failure In": "~168 hrs", "Status": "Active"}
        ]
        df_risk = pd.DataFrame(risk_data)
        st.dataframe(df_risk, width='stretch', height=220)

    except Exception as e:
        st.error(f"Error loading risk assets: {e}")

    st.markdown("</div>", unsafe_allow_html=True)

with b_right:
    st.markdown(
        """
        <div class="dark-panel">
            <div class="dark-panel-header">
                <span class="dark-panel-title">What's Driving the Risk? (Root Cause Analysis)</span>
            </div>
            
            <div style="display: flex; gap: 20px; align-items: center; margin-bottom: 20px;">
                <div style="flex: 1;">
                    <div style="font-size: 12px; color: #94a3b8; font-weight: 600; margin-bottom: 8px;">Bearing Wear — 68%</div>
                    <div style="height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-bottom: 12px;">
                        <div style="width: 68%; height: 100%; background: #8b5cf6;"></div>
                    </div>
                    <div style="font-size: 12px; color: #94a3b8; font-weight: 600; margin-bottom: 8px;">Thermal Degradation — 18%</div>
                    <div style="height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-bottom: 12px;">
                        <div style="width: 18%; height: 100%; background: #3b82f6;"></div>
                    </div>
                    <div style="font-size: 12px; color: #94a3b8; font-weight: 600; margin-bottom: 8px;">Shaft Misalignment — 8%</div>
                    <div style="height: 8px; background: #1e293b; border-radius: 4px; overflow: hidden;">
                        <div style="width: 8%; height: 100%; background: #f59e0b;"></div>
                    </div>
                </div>
            </div>

            <!-- Recommended Action Banner -->
            <div class="action-card">
                <div class="action-icon">🔧</div>
                <div style="flex: 1;">
                    <div style="font-size: 13px; font-weight: 700; color: #f8fafc;">Recommended Action</div>
                    <div style="font-size: 12px; color: #94a3b8; margin-top: 2px;">
                        Replace spindle bearing during next planned maintenance window. Inspect cooling lines.
                    </div>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 11px; color: #94a3b8;">Est. Cost Avoidance</div>
                    <div style="font-size: 18px; font-weight: 800; color: #10b981;">$18,400</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# 5. Bottom Feature Capability Cards Bar
st.markdown(
    """
    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-top: 10px;">
        <div style="background: #111827; border: 1px solid #1f293d; padding: 15px; border-radius: 10px; display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 24px;">🎯</span>
            <div>
                <div style="font-size: 13px; font-weight: 700; color: #f8fafc;">Predict Failures</div>
                <div style="font-size: 11px; color: #64748b;">48–72 hrs in advance</div>
            </div>
        </div>
        <div style="background: #111827; border: 1px solid #1f293d; padding: 15px; border-radius: 10px; display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 24px;">🗄️</span>
            <div>
                <div style="font-size: 13px; font-weight: 700; color: #f8fafc;">Multi-Source Data</div>
                <div style="font-size: 11px; color: #64748b;">Sensors, SQLite, Logs</div>
            </div>
        </div>
        <div style="background: #111827; border: 1px solid #1f293d; padding: 15px; border-radius: 10px; display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 24px;">🧠</span>
            <div>
                <div style="font-size: 13px; font-weight: 700; color: #f8fafc;">AI/ML Models</div>
                <div style="font-size: 11px; color: #64748b;">RF, XGBoost, Isolation Forest</div>
            </div>
        </div>
        <div style="background: #111827; border: 1px solid #1f293d; padding: 15px; border-radius: 10px; display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 24px;">📅</span>
            <div>
                <div style="font-size: 13px; font-weight: 700; color: #f8fafc;">Actionable Insights</div>
                <div style="font-size: 11px; color: #64748b;">Plan. Schedule. Prevent.</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)