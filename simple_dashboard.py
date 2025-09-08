"""
Simple Streamlit Dashboard for ChurnGuard AI
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import matplotlib.pyplot as plt

# Set page config
st.set_page_config(
    page_title="ChurnGuard AI Dashboard",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 ChurnGuard AI - Model Performance Dashboard")

# Load reports
@st.cache_data
def load_reports():
    """Load all report files"""
    reports = {}
    report_dir = Path("dags/reports")
    
    try:
        # Load evaluation metrics
        with open(report_dir / "evaluation_metrics.json", 'r') as f:
            reports['evaluation'] = json.load(f)
        
        # Load training report
        with open(report_dir / "training_report.json", 'r') as f:
            reports['training'] = json.load(f)
        
        # Load monitoring summary
        with open(report_dir / "monitoring_summary.json", 'r') as f:
            reports['monitoring'] = json.load(f)
        
        # Load alerts
        with open(report_dir / "alerts.json", 'r') as f:
            reports['alerts'] = json.load(f)
        
        # Load predictions
        reports['predictions'] = pd.read_csv(report_dir / "predictions.csv")
        
    except Exception as e:
        st.error(f"Error loading reports: {e}")
        return None
    
    return reports

# Load data
reports = load_reports()

if reports is None:
    st.error("❌ Could not load reports. Please ensure the pipeline has been run.")
    st.stop()

# Key Metrics
st.subheader("📊 Key Performance Metrics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Accuracy",
        value=f"{reports['evaluation']['accuracy']:.1%}",
        delta=None
    )

with col2:
    st.metric(
        label="Precision",
        value=f"{reports['evaluation']['precision']:.1%}",
        delta=None
    )

with col3:
    st.metric(
        label="Recall",
        value=f"{reports['evaluation']['recall']:.1%}",
        delta=None
    )

with col4:
    st.metric(
        label="F1-Score",
        value=f"{reports['evaluation']['f1_score']:.1%}",
        delta=None
    )

# Model Information
st.subheader("🤖 Model Information")

best_model = reports['training']['training_metadata']['best_model']
best_cv_score = reports['training']['training_metadata']['best_cv_score']

st.info(f"**Best Model:** {best_model}")
st.info(f"**CV Score:** {best_cv_score:.4f}")

# Model Comparison
st.subheader("📈 Model Performance Comparison")

models = list(reports['training']['model_scores'].keys())
cv_scores = [reports['training']['model_scores'][model]['cv_mean'] for model in models]
auc_scores = [reports['training']['model_scores'][model]['auc_score'] for model in models]

comparison_df = pd.DataFrame({
    'Model': models,
    'CV Score': cv_scores,
    'AUC Score': auc_scores
})

st.dataframe(comparison_df, use_container_width=True)

# Monitoring Alerts
st.subheader("🚨 Monitoring Alerts")

if reports['alerts']:
    for alert in reports['alerts']:
        if alert['severity'] == 'high':
            st.error(f"🔴 {alert['message']}")
        elif alert['severity'] == 'medium':
            st.warning(f"🟡 {alert['message']}")
        else:
            st.info(f"🔵 {alert['message']}")
else:
    st.success("✅ No active alerts")

# Data Drift Analysis
st.subheader("📊 Data Drift Analysis")

if 'drift_details' in reports['monitoring']['data_drift']:
    drift_data = reports['monitoring']['data_drift']['drift_details']
    
    drift_df = pd.DataFrame([
        {
            'Feature': feature,
            'P-Value': details['p_value'],
            'Drift Detected': details['drift_detected'],
            'Severity': details['drift_severity']
        }
        for feature, details in drift_data.items()
    ])
    
    # Filter features with drift
    drifted_features = drift_df[drift_df['Drift Detected'] == True]
    
    if not drifted_features.empty:
        st.warning(f"⚠️ {len(drifted_features)} features show data drift")
        st.dataframe(drifted_features, use_container_width=True)
    else:
        st.success("✅ No data drift detected")

# Prediction Distribution
st.subheader("📈 Prediction Distribution")

if not reports['predictions'].empty:
    pred_proba = reports['predictions']['prediction_probability']
    # Use matplotlib to avoid Streamlit blank page due to unsupported st.histogram
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pred_proba.dropna().values, bins=20, color="#4C78A8", edgecolor="#2F3E4E")
    ax.set_xlabel("Prediction Probability")
    ax.set_ylabel("Count")
    ax.set_title("Prediction Probability Distribution")
    st.pyplot(fig, clear_figure=True)
    
    # Statistics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Mean Probability", f"{pred_proba.mean():.3f}")
    with col2:
        st.metric("Std Probability", f"{pred_proba.std():.3f}")
    with col3:
        st.metric("Min Probability", f"{pred_proba.min():.3f}")

# Sidebar
st.sidebar.title("📋 Quick Actions")

if st.sidebar.button("🔄 Refresh Data"):
    st.rerun()

if st.sidebar.button("📊 View Raw Data"):
    st.subheader("Raw Evaluation Data")
    st.json(reports['evaluation'])

if st.sidebar.button("📈 View Training Data"):
    st.subheader("Raw Training Data")
    st.json(reports['training'])

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**ChurnGuard AI** - MLOps Pipeline Dashboard")
st.sidebar.markdown("Version 1.0.0")

st.success("✅ Dashboard loaded successfully!")
