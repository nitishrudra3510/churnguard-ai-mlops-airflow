"""
Working ChurnGuard AI Dashboard
Simple, reliable Streamlit dashboard
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="ChurnGuard AI Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Main title
st.title("🎯 ChurnGuard AI - Model Performance Dashboard")
st.markdown("---")

# Load data function
@st.cache_data
def load_data():
    """Load all dashboard data"""
    try:
        # Load evaluation metrics
        with open("dags/reports/evaluation_metrics.json", 'r') as f:
            eval_data = json.load(f)
        
        # Load training report
        with open("dags/reports/training_report.json", 'r') as f:
            train_data = json.load(f)
        
        # Load monitoring summary
        with open("dags/reports/monitoring_summary.json", 'r') as f:
            monitor_data = json.load(f)
        
        # Load alerts
        with open("dags/reports/alerts.json", 'r') as f:
            alerts_data = json.load(f)
        
        # Load predictions
        predictions_df = pd.read_csv("dags/reports/predictions.csv")
        
        return {
            'evaluation': eval_data,
            'training': train_data,
            'monitoring': monitor_data,
            'alerts': alerts_data,
            'predictions': predictions_df
        }
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Load data
data = load_data()

if data is None:
    st.error("❌ Could not load dashboard data. Please run the ML pipeline first.")
    st.stop()

# Success message
st.success("✅ Dashboard data loaded successfully!")

# Key Metrics Section
st.subheader("📊 Key Performance Metrics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Accuracy",
        value=f"{data['evaluation']['accuracy']:.1%}",
        help="Overall prediction accuracy"
    )

with col2:
    st.metric(
        label="Precision",
        value=f"{data['evaluation']['precision']:.1%}",
        help="True positive rate"
    )

with col3:
    st.metric(
        label="Recall",
        value=f"{data['evaluation']['recall']:.1%}",
        help="Sensitivity"
    )

with col4:
    st.metric(
        label="F1-Score",
        value=f"{data['evaluation']['f1_score']:.1%}",
        help="Harmonic mean of precision and recall"
    )

st.markdown("---")

# Model Information
st.subheader("🤖 Model Information")

col1, col2 = st.columns(2)

with col1:
    best_model = data['training']['training_metadata']['best_model']
    st.info(f"**Best Model:** {best_model}")

with col2:
    best_cv_score = data['training']['training_metadata']['best_cv_score']
    st.info(f"**CV Score:** {best_cv_score:.4f}")

st.markdown("---")

# Model Comparison
st.subheader("📈 Model Performance Comparison")

models = list(data['training']['model_scores'].keys())
cv_scores = [data['training']['model_scores'][model]['cv_mean'] for model in models]
auc_scores = [data['training']['model_scores'][model]['auc_score'] for model in models]

comparison_df = pd.DataFrame({
    'Model': models,
    'CV Score': cv_scores,
    'AUC Score': auc_scores
})

st.dataframe(comparison_df, use_container_width=True)

# Confusion Matrix
st.subheader("🎯 Confusion Matrix")

cm = data['evaluation']['confusion_matrix']
cm_df = pd.DataFrame(
    cm, 
    columns=['Predicted No', 'Predicted Yes'], 
    index=['Actual No', 'Actual Yes']
)

st.dataframe(cm_df, use_container_width=True)

# Monitoring Alerts
st.subheader("🚨 Monitoring Alerts")

if data['alerts']:
    for alert in data['alerts']:
        if alert['severity'] == 'high':
            st.error(f"🔴 **HIGH:** {alert['message']}")
        elif alert['severity'] == 'medium':
            st.warning(f"🟡 **MEDIUM:** {alert['message']}")
        else:
            st.info(f"🔵 **LOW:** {alert['message']}")
else:
    st.success("✅ No active alerts")

# Data Drift Analysis
st.subheader("📊 Data Drift Analysis")

if 'drift_details' in data['monitoring']['data_drift']:
    drift_data = data['monitoring']['data_drift']['drift_details']
    
    drift_df = pd.DataFrame([
        {
            'Feature': feature,
            'P-Value': f"{details['p_value']:.4f}",
            'Drift Detected': details['drift_detected'],
            'Severity': details['drift_severity']
        }
        for feature, details in drift_data.items()
    ])
    
    # Show drifted features
    drifted_features = drift_df[drift_df['Drift Detected'] == True]
    
    if not drifted_features.empty:
        st.warning(f"⚠️ **{len(drifted_features)} features show data drift**")
        st.dataframe(drifted_features, use_container_width=True)
    else:
        st.success("✅ **No data drift detected**")
        
    # Show all drift results
    with st.expander("View All Drift Results"):
        st.dataframe(drift_df, use_container_width=True)

# Prediction Distribution
st.subheader("📈 Prediction Distribution")

if not data['predictions'].empty:
    # Support both 'prediction_probability' (older) and 'probability' (current)
    proba_col = 'prediction_probability'
    if proba_col not in data['predictions'].columns:
        proba_col = 'probability'
    pred_proba = data['predictions'][proba_col]
    
    # Create histogram using matplotlib (Streamlit has no st.histogram)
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
st.sidebar.title("📋 Dashboard Controls")

st.sidebar.markdown("### Quick Actions")
if st.sidebar.button("🔄 Refresh Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("### View Raw Data")
if st.sidebar.button("📊 Evaluation Metrics"):
    st.subheader("Raw Evaluation Metrics")
    st.json(data['evaluation'])

if st.sidebar.button("📈 Training Report"):
    st.subheader("Raw Training Report")
    st.json(data['training'])

if st.sidebar.button("📋 Monitoring Summary"):
    st.subheader("Raw Monitoring Summary")
    st.json(data['monitoring'])

st.sidebar.markdown("### System Information")
st.sidebar.info("**ChurnGuard AI**")
st.sidebar.info("**Version:** 1.0.0")
st.sidebar.info("**Status:** ✅ Running")

st.sidebar.markdown("### Access Points")
st.sidebar.markdown("- **API:** http://localhost:8000")
st.sidebar.markdown("- **API Docs:** http://localhost:8000/docs")
st.sidebar.markdown("- **Health Check:** http://localhost:8000/health")

# Footer
st.markdown("---")
st.markdown("**ChurnGuard AI MLOps Pipeline Dashboard** | Built with Streamlit | Version 1.0.0")
