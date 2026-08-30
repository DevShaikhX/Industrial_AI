import streamlit as st
import pandas as pd
from typing import Tuple, List

def render_machine_filter(df: pd.DataFrame) -> str:
    """Renders machine selection dropdown filter."""
    if "machine_id" not in df.columns:
        return None
    machines = ["All Machines"] + sorted(list(df["machine_id"].unique()))
    selected = st.selectbox("Select Machine", machines)
    return None if selected == "All Machines" else selected
