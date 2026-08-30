import streamlit as st

def render_sidebar():
    """Renders custom sidebar branding and safety disclaimers."""
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align: center; padding: 10px 0 20px 0;">
                <h2 style="font-family: 'Outfit', sans-serif; font-weight: 800; color: #60a5fa; margin: 0; font-size: 26px;">
                    ⚙️ IndustrialAI
                </h2>
                <p style="font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px;">
                    Predictive Maintenance & Intelligence
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div style="background: rgba(255,255,255,0.05); padding: 12px; border-radius: 8px; margin-bottom: 20px; border: 1px solid rgba(255,255,255,0.1);">
                <div style="font-size: 11px; color: #94a3b8; font-weight: 600; text-transform: uppercase;">System Health</div>
                <div style="display: flex; align-items: center; margin-top: 6px;">
                    <span style="height: 10px; width: 10px; background-color: #10b981; border-radius: 50%; display: inline-block; margin-right: 8px;"></span>
                    <span style="font-size: 13px; font-weight: 700; color: #10b981;">ALL SYSTEMS OPERATIONAL</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("---")

        st.markdown("### 🛡️ Decision-Support Notice")
        st.caption(
            "This system is an **educational predictive maintenance platform**. "
            "All health scores, failure probabilities, and maintenance recommendations "
            "provide decision support and do not replace qualified engineering oversight."
        )

        st.markdown("---")
        st.markdown(
            """
            <div style="font-size: 11px; color: #64748b; text-align: center;">
                IndustrialAI Platform v1.0.0<br>
                Enterprise Intelligence Edition
            </div>
            """,
            unsafe_allow_html=True
        )
