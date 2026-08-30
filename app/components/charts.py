import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def create_sensor_timeseries_chart(df: pd.DataFrame, sensor_col: str, title: str = "Sensor Trend") -> go.Figure:
    """Generates an interactive Plotly sensor time-series chart."""
    fig = px.line(
        df,
        x="timestamp",
        y=sensor_col,
        color="machine_id" if "machine_id" in df.columns and df["machine_id"].nunique() <= 5 else None,
        title=title,
        template="plotly_white",
        markers=True
    )
    fig.update_layout(height=400, hovermode="x unified")
    return fig

def create_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Generates an interactive Plotly correlation heatmap."""
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Sensor Correlation Heatmap"
    )
    fig.update_layout(height=450)
    return fig

def create_confusion_matrix_chart(cm_data: list, labels: list = ["Normal", "Failure"]) -> go.Figure:
    """Generates confusion matrix heatmap chart."""
    fig = px.imshow(
        cm_data,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Confusion Matrix"
    )
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", height=350)
    return fig

def create_pca_scatter_chart(X_pca: list, labels: list, is_3d: bool = False) -> go.Figure:
    """Generates 2D or 3D PCA cluster scatter plot."""
    df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"] if not is_3d else ["PC1", "PC2", "PC3"])
    df_pca["Cluster"] = [f"Cluster {l}" for l in labels]

    if is_3d and X_pca.shape[1] >= 3:
        fig = px.scatter_3d(df_pca, x="PC1", y="PC2", z="PC3", color="Cluster", title="3D PCA Machine Clusters")
    else:
        fig = px.scatter(df_pca, x="PC1", y="PC2", color="Cluster", title="2D PCA Machine Clusters")

    fig.update_layout(height=500)
    return fig
