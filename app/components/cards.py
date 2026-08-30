import streamlit as st

def render_kpi_card(title: str, value: str, delta: str = None, help_text: str = None, card_type: str = "normal"):
    """Renders a styled glassmorphic KPI metric card."""
    accent_class_map = {
        "normal": "accent-blue",
        "success": "accent-emerald",
        "warning": "accent-amber",
        "danger": "accent-rose"
    }
    accent_class = accent_class_map.get(card_type, "accent-blue")

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-card-accent {accent_class}"></div>
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
            {f'<div class="metric-sub">{delta}</div>' if delta else ''}
        </div>
        """,
        unsafe_allow_html=True
    )
