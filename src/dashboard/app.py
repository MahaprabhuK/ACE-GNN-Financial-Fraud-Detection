import streamlit as st
import pandas as pd
from pathlib import Path

# Project root
project_root = Path(__file__).resolve().parents[2]

# File paths
metrics_file = project_root / "results" / "metrics" / "evaluation_metrics.csv"
figures_dir = project_root / "results" / "figures"

# Page configuration
st.set_page_config(
    page_title="ACE-GNN Dashboard",
    layout="wide"
)

st.title("💰 ACE-GNN Financial Fraud Detection Dashboard")

# Load metrics
metrics = pd.read_csv(metrics_file)

st.header("📊 Model Evaluation Metrics")

metric_dict = dict(zip(metrics["Metric"], metrics["Value"]))

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", metric_dict.get("Accuracy", "N/A"))
col2.metric("Precision", metric_dict.get("Precision", "N/A"))
col3.metric("Recall", metric_dict.get("Recall", "N/A"))

col4, col5 = st.columns(2)

col4.metric("F1 Score", metric_dict.get("F1 Score", "N/A"))
col5.metric("ROC-AUC", metric_dict.get("ROC-AUC", "N/A"))

col1, col2 = st.columns(2)

with col1:
    st.subheader("Confusion Matrix")
    st.image(figures_dir / "confusion_matrix.png")

with col2:
    st.subheader("ROC Curve")
    st.image(figures_dir / "roc_curve.png")

st.subheader("Precision–Recall Curve")
st.image(figures_dir / "precision_recall_curve.png")

st.header("📈 Precision–Recall Curve")
st.image(figures_dir / "precision_recall_curve.png")