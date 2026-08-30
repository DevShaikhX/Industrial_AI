import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import plotly.express as px
from src.data.loader import DataLoader
from src.features.engineering import FeatureEngineer
from src.ml.models import ClusteringPipeline
from app.components.styles import inject_custom_css
from app.components.sidebar import render_sidebar
from app.components.charts import create_pca_scatter_chart

st.set_page_config(page_title="Machine Clustering — IndustrialAI", page_icon="🧩", layout="wide")
inject_custom_css()
render_sidebar()

st.markdown(
    """
    <div style="margin-bottom: 20px;">
        <h1 style="font-size: 26px; font-weight: 800; color: #f8fafc; margin: 0;">🧩 Unsupervised Machine Behavior Clustering</h1>
        <p style="font-size: 13px; color: #94a3b8; margin: 2px 0 0 0;">K-Means cluster analysis, Silhouette validation, Elbow optimization, and 2D/3D PCA visualization.</p>
    </div>
    """,
    unsafe_allow_html=True
)

pipeline = ClusteringPipeline()
loader = DataLoader()
engineer = FeatureEngineer()

try:
    sensor_df = loader.load_raw_csv("sensor_readings.csv")
    df_feat = engineer.create_features(sensor_df)

    cluster_cols = ["temperature", "vibration", "pressure", "power_consumption", "days_since_last_maintenance"]
    sub_df = df_feat[cluster_cols].fillna(0.0)

    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    col_k, col_pca = st.columns([1, 2])
    with col_k:
        k_val = st.slider("Select Number of Clusters (K)", 2, 8, 4)
        kmeans, labels, sil_score = pipeline.fit_kmeans(sub_df.values, n_clusters=k_val)
        st.markdown(f'<div class="telemetry-tile" style="margin-top:15px;"><div class="telemetry-label">Silhouette Score</div><div class="telemetry-val">{sil_score:.3f}</div></div>', unsafe_allow_html=True)

    with col_pca:
        is_3d = st.checkbox("Enable 3D PCA Scatter Plot", value=False)
        X_pca, exp_var = pipeline.apply_pca(sub_df.values, n_components=3 if is_3d else 2)
        fig_pca = create_pca_scatter_chart(X_pca, labels, is_3d=is_3d)
        fig_pca.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_pca, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    st.markdown("### 📈 Elbow Method Optimization Curve")
    k_vals, inertias = pipeline.compute_elbow_curve(sub_df.values, max_k=8)
    fig_elbow = px.line(x=k_vals, y=inertias, markers=True, labels={"x": "K (Clusters)", "y": "Inertia"}, template="plotly_dark")
    fig_elbow.update_traces(line=dict(color="#8b5cf6", width=2.5))
    fig_elbow.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320)
    st.plotly_chart(fig_elbow, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error executing clustering module: {e}")
