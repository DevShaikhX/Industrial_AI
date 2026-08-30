import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
from src.data.loader import DataLoader
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="Machine Inventory — IndustrialAI", page_icon="🖥️", layout="wide")
inject_custom_css()
render_sidebar()

# Page Header
st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">🖥️ Fleet Machine Inventory</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">Search, filter, and monitor operating status across the industrial equipment fleet.</p>
    </div>
    """,
    unsafe_allow_html=True
)

loader = DataLoader()
try:
    machines_df = loader.load_raw_csv("machines.csv")

    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    col_search, col_filter = st.columns([2, 2])
    with col_search:
        search_query = st.text_input("🔍 Search Machine ID, Type, or Manufacturer", "")
    with col_filter:
        status_filter = st.multiselect("Filter by Operational Status", options=list(machines_df["status"].unique()), default=list(machines_df["status"].unique()))

    filtered_df = machines_df[machines_df["status"].isin(status_filter)]
    if search_query:
        filtered_df = filtered_df[
            filtered_df["machine_id"].str.contains(search_query, case=False) |
            filtered_df["machine_type"].str.contains(search_query, case=False) |
            filtered_df["manufacturer"].str.contains(search_query, case=False)
        ]

    st.markdown(f"### Showing **{len(filtered_df)}** of **{len(machines_df)}** Machines")
    st.dataframe(filtered_df, use_container_width=True, height=480)
    st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error loading machine overview data: {e}")
