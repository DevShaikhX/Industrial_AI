import streamlit as st
import pandas as pd

def render_styled_dataframe(df: pd.DataFrame, height: int = 350):
    """Renders interactive Streamlit dataframe table."""
    st.dataframe(df, use_container_width=True, height=height)
