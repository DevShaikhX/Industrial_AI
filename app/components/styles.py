import streamlit as st

def inject_custom_css():
    """Injects Sentinex-style Ultra Dark Cyberpunk Industrial Dashboard CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: #090d16 !important;
            color: #f1f5f9 !important;
        }

        /* Streamlit App Background Override */
        .stApp {
            background-color: #090d16 !important;
        }

        /* Main Container */
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #0d121f !important;
            border-right: 1px solid #1e293b !important;
        }
        section[data-testid="stSidebar"] * {
            color: #cbd5e1 !important;
        }

        /* Header Alert Banner */
        .alert-banner-critical {
            background: rgba(239, 68, 68, 0.1);
            border: 1px solid rgba(239, 68, 68, 0.4);
            border-radius: 10px;
            padding: 12px 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 20px;
            color: #f87171;
            font-weight: 600;
            font-size: 14px;
        }

        /* Dark Panel Card */
        .dark-panel {
            background: #111827;
            border: 1px solid #1f293d;
            border-radius: 14px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        }

        .dark-panel-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
        }

        .dark-panel-title {
            font-size: 16px;
            font-weight: 700;
            color: #f8fafc;
            letter-spacing: -0.3px;
        }

        /* Metric Tile with Sparkline Effect */
        .telemetry-tile {
            background: #161f33;
            border: 1px solid #232f48;
            border-radius: 10px;
            padding: 16px;
        }
        .telemetry-label {
            font-size: 12px;
            font-weight: 600;
            color: #94a3b8;
            margin-bottom: 4px;
        }
        .telemetry-val {
            font-size: 24px;
            font-weight: 800;
            color: #ffffff;
        }
        .telemetry-unit {
            font-size: 13px;
            font-weight: 500;
            color: #64748b;
        }
        .telemetry-delta-up {
            font-size: 11px;
            font-weight: 600;
            color: #f87171;
            margin-top: 4px;
        }

        /* Health Gauge Score Circle */
        .health-circle-container {
            position: relative;
            width: 90px;
            height: 90px;
            border-radius: 50%;
            background: conic-gradient(#ef4444 0% 28%, #1e293b 28% 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto;
        }
        .health-circle-inner {
            width: 74px;
            height: 74px;
            border-radius: 50%;
            background: #111827;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
        }
        .health-score-val {
            font-size: 22px;
            font-weight: 800;
            color: #ffffff;
            line-height: 1;
        }
        .health-score-denom {
            font-size: 10px;
            color: #64748b;
        }

        /* Status Badge Pills */
        .badge-critical {
            background: rgba(239, 68, 68, 0.2);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.4);
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.5px;
        }
        .badge-high {
            background: rgba(245, 158, 11, 0.2);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.4);
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 700;
        }
        .badge-medium {
            background: rgba(245, 158, 11, 0.15);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.3);
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 700;
        }
        .badge-low {
            background: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.3);
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 700;
        }

        /* Recommended Action Card */
        .action-card {
            background: #171e2e;
            border: 1px solid #26334d;
            border-radius: 10px;
            padding: 16px;
            display: flex;
            align-items: center;
            gap: 15px;
        }
        .action-icon {
            background: rgba(139, 92, 246, 0.2);
            border: 1px solid rgba(139, 92, 246, 0.4);
            color: #a78bfa;
            width: 44px;
            height: 44px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
        }

        /* Table Overrides */
        div[data-testid="stDataFrame"] {
            background-color: #111827 !important;
            border-radius: 10px;
            border: 1px solid #1f293d !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
