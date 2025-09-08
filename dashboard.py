
"""
Model Performance Dashboard
A simple web dashboard to visualize model performance and monitoring results
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import logging
import matplotlib.pyplot as plt

# Try to import plotly, but handle if it's not available
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    st.warning("Plotly not available. Some charts will be simplified.")

# Set page config early to avoid runtime issues
st.set_page_config(page_title="ChurnGuard AI Dashboard", page_icon="🎯", layout="wide")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
        logger.error(f"Error loading reports: {e}")
        return None
    
    return reports

def create_metrics_dashboard(reports):
    """Create metrics dashboard"""
    st.title("🎯 ChurnGuard AI - Model Performance Dashboard")
    
    # Key Metrics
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
    
    # Model Performance Chart
    st.subheader("📊 Model Performance Comparison")
    
    models = list(reports['training']['model_scores'].keys())
    cv_scores = [reports['training']['model_scores'][model]['cv_mean'] for model in models]
    auc_scores = [reports['training']['model_scores'][model]['auc_score'] for model in models]
    
    if PLOTLY_AVAILABLE:
        fig = go.Figure()
        fig.add_trace(go.Bar(name='CV Score', x=models, y=cv_scores))
        fig.add_trace(go.Bar(name='AUC Score', x=models, y=auc_scores))
        
        fig.update_layout(
            title="Model Performance Comparison",
            xaxis_title="Models",
            yaxis_title="Score",
            barmode='group'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Fallback to simple table
        comparison_df = pd.DataFrame({
            'Model': models,
            'CV Score': cv_scores,
            'AUC Score': auc_scores
        })
        st.dataframe(comparison_df, use_container_width=True)
    
    # Confusion Matrix
    st.subheader("🎯 Confusion Matrix")
    
    cm = reports['evaluation']['confusion_matrix']
    
    if PLOTLY_AVAILABLE:
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            title="Confusion Matrix",
            labels=dict(x="Predicted", y="Actual")
        )
        st.plotly_chart(fig_cm, use_container_width=True)
    else:
        # Fallback to simple display
        cm_df = pd.DataFrame(cm, columns=['Predicted No', 'Predicted Yes'], index=['Actual No', 'Actual Yes'])
        st.dataframe(cm_df, use_container_width=True)
    
    # Prediction Distribution
    st.subheader("📈 Prediction Distribution")
    
    if 'predictions' in reports and not reports['predictions'].empty:
        # Support both column names
        proba_col = 'prediction_probability'
        if proba_col not in reports['predictions'].columns:
            proba_col = 'probability'
        pred_proba = reports['predictions'][proba_col]
        
        if PLOTLY_AVAILABLE:
            fig_dist = px.histogram(
                pred_proba,
                nbins=20,
                title="Prediction Probability Distribution",
                labels={'x': 'Prediction Probability', 'y': 'Count'}
            )
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            # Fallback to matplotlib histogram to avoid Streamlit API errors
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(pred_proba.dropna().values, bins=20, color="#4C78A8", edgecolor="#2F3E4E")
            ax.set_xlabel("Prediction Probability")
            ax.set_ylabel("Count")
            ax.set_title("Prediction Probability Distribution")
            st.pyplot(fig, clear_figure=True)
    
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
            st.dataframe(drifted_features)
        else:
            st.success("✅ No data drift detected")
    
    # Model Information
    st.subheader("🤖 Model Information")
    
    best_model = reports['training']['training_metadata']['best_model']
    best_cv_score = reports['training']['training_metadata']['best_cv_score']
    
    st.info(f"**Best Model:** {best_model}")
    st.info(f"**CV Score:** {best_cv_score:.4f}")
    
    # Feature Importance (if available)
    st.subheader("🔍 Feature Importance")
    st.info("Feature importance analysis would be displayed here if available")

def main():
    """Main dashboard function"""
    st.set_page_config(
        page_title="ChurnGuard AI Dashboard",
        page_icon="🎯",
        layout="wide"
    )
    
    # Load reports
    reports = load_reports()
    
    if reports is None:
        st.error("❌ Could not load reports. Please ensure the pipeline has been run.")
        return
    
    # Create dashboard
    create_metrics_dashboard(reports)
    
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

if __name__ == "__main__":
    main()
