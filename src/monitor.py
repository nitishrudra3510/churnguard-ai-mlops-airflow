"""
Model Monitoring Script for Telco Customer Churn Prediction
"""

import pandas as pd
import numpy as np
import joblib
import json
import logging
from pathlib import Path
from scipy import stats
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_model_and_data():
    """Load model and test data for monitoring"""
    logger.info("Loading model and data for monitoring...")
    
    # Load model
    model_path = "dags/models/model.pkl"
    model = joblib.load(model_path)
    
    # Load test data
    test_path = "dags/data/processed/test.csv"
    df = pd.read_csv(test_path)
    X_test = df.drop('target', axis=1)
    y_test = df['target']
    
    # Remove tenure_bin column as it's already processed by the preprocessor
    if 'tenure_bin' in X_test.columns:
        X_test = X_test.drop('tenure_bin', axis=1)
    
    # Remove rows with NaN target values
    valid_mask = ~y_test.isnull()
    X_test = X_test[valid_mask]
    y_test = y_test[valid_mask]
    
    logger.info(f"Model and data loaded. Test data shape: {X_test.shape}")
    
    return model, X_test, y_test

def check_model_accuracy(model, X_test, y_test, threshold=0.80):
    """Check if model accuracy is above threshold"""
    logger.info(f"Checking model accuracy (threshold: {threshold})...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    logger.info(f"Current model accuracy: {accuracy:.4f}")
    
    # Check if accuracy is below threshold
    if accuracy < threshold:
        logger.warning(f"Model accuracy {accuracy:.4f} is below threshold {threshold}")
        return False, accuracy
    else:
        logger.info(f"Model accuracy {accuracy:.4f} is above threshold {threshold}")
        return True, accuracy

def detect_data_drift(X_test, reference_data_path=None):
    """Detect data drift using Kolmogorov-Smirnov test"""
    logger.info("Detecting data drift...")
    
    # Load reference data (training data)
    if reference_data_path is None:
        reference_data_path = "dags/data/processed/train.csv"
    
    ref_df = pd.read_csv(reference_data_path)
    X_ref = ref_df.drop('target', axis=1)
    
    drift_results = {}
    
    # Get numeric columns
    numeric_cols = X_test.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        if col in X_ref.columns:
            # Perform KS test
            ks_statistic, p_value = stats.ks_2samp(X_ref[col], X_test[col])
            
            drift_results[col] = {
                'ks_statistic': float(ks_statistic),
                'p_value': float(p_value),
                'drift_detected': bool(p_value < 0.05),  # Significant drift if p < 0.05
                'drift_severity': 'high' if p_value < 0.01 else 'medium' if p_value < 0.05 else 'low'
            }
            
            if p_value < 0.05:
                logger.warning(f"Drift detected in {col}: p-value={p_value:.6f}")
            else:
                logger.info(f"No significant drift in {col}: p-value={p_value:.6f}")
    
    return drift_results

def check_prediction_distribution(model, X_test):
    """Check prediction distribution for anomalies"""
    logger.info("Checking prediction distribution...")
    
    # Get prediction probabilities
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate distribution statistics
    prob_stats = {
        'mean_probability': float(np.mean(y_pred_proba)),
        'std_probability': float(np.std(y_pred_proba)),
        'min_probability': float(np.min(y_pred_proba)),
        'max_probability': float(np.max(y_pred_proba)),
        'median_probability': float(np.median(y_pred_proba)),
        'q25_probability': float(np.percentile(y_pred_proba, 25)),
        'q75_probability': float(np.percentile(y_pred_proba, 75))
    }
    
    # Check for anomalies
    anomalies = []
    
    # Check if mean probability is too high or too low
    if prob_stats['mean_probability'] > 0.8:
        anomalies.append("Mean prediction probability is very high (>0.8)")
    elif prob_stats['mean_probability'] < 0.2:
        anomalies.append("Mean prediction probability is very low (<0.2)")
    
    # Check if standard deviation is too low (predictions too similar)
    if prob_stats['std_probability'] < 0.1:
        anomalies.append("Low variance in predictions (std < 0.1)")
    
    logger.info(f"Prediction distribution stats: {prob_stats}")
    if anomalies:
        logger.warning(f"Prediction anomalies detected: {anomalies}")
    else:
        logger.info("No prediction anomalies detected")
    
    return prob_stats, anomalies

def generate_alerts(accuracy_ok, accuracy, drift_results, prob_anomalies):
    """Generate alerts based on monitoring results"""
    logger.info("Generating alerts...")
    
    alerts = []
    
    # Accuracy alert
    if not accuracy_ok:
        alerts.append({
            "type": "accuracy_degradation",
            "severity": "high",
            "message": f"Model accuracy {accuracy:.4f} is below threshold 0.80",
            "timestamp": pd.Timestamp.now().isoformat()
        })
    
    # Data drift alerts
    for col, drift_info in drift_results.items():
        if drift_info['drift_detected']:
            alerts.append({
                "type": "data_drift",
                "severity": drift_info['drift_severity'],
                "message": f"Data drift detected in {col} (p-value: {drift_info['p_value']:.6f})",
                "feature": col,
                "timestamp": pd.Timestamp.now().isoformat()
            })
    
    # Prediction distribution alerts
    for anomaly in prob_anomalies:
        alerts.append({
            "type": "prediction_anomaly",
            "severity": "medium",
            "message": anomaly,
            "timestamp": pd.Timestamp.now().isoformat()
        })
    
    return alerts

def save_alerts(alerts, output_path):
    """Save alerts to JSON file"""
    logger.info(f"Saving alerts to {output_path}")
    
    # Create output directory
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save alerts
    with open(output_path, 'w') as f:
        json.dump(alerts, f, indent=2)
    
    logger.info(f"Alerts saved to {output_path}")

def generate_monitoring_summary(accuracy_ok, accuracy, drift_results, prob_stats, prob_anomalies, alerts, output_path):
    """Generate comprehensive monitoring summary"""
    logger.info("Generating monitoring summary...")
    
    summary = {
        "monitoring_timestamp": pd.Timestamp.now().isoformat(),
        "model_performance": {
            "accuracy": float(accuracy),
            "accuracy_above_threshold": bool(accuracy_ok),
            "threshold": 0.80
        },
        "data_drift": {
            "features_checked": len(drift_results),
            "drift_detected_count": sum(1 for d in drift_results.values() if d['drift_detected']),
            "drift_details": drift_results
        },
        "prediction_distribution": {
            "statistics": prob_stats,
            "anomalies_detected": len(prob_anomalies),
            "anomalies": prob_anomalies
        },
        "alerts": {
            "total_alerts": len(alerts),
            "high_severity": len([a for a in alerts if a['severity'] == 'high']),
            "medium_severity": len([a for a in alerts if a['severity'] == 'medium']),
            "low_severity": len([a for a in alerts if a['severity'] == 'low']),
            "alert_details": alerts
        },
        "recommendations": []
    }
    
    # Add recommendations based on findings
    if not accuracy_ok:
        summary["recommendations"].append("Consider retraining the model due to accuracy degradation")
    
    if any(d['drift_detected'] for d in drift_results.values()):
        summary["recommendations"].append("Investigate data drift and consider model retraining")
    
    if prob_anomalies:
        summary["recommendations"].append("Review prediction distribution anomalies")
    
    if not summary["recommendations"]:
        summary["recommendations"].append("Model is performing well, continue monitoring")
    
    # Save summary
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Monitoring summary saved to {output_path}")

def main():
    """Main monitoring function"""
    logger.info("Starting model monitoring...")
    
    # Load model and data
    model, X_test, y_test = load_model_and_data()
    
    # Check model accuracy
    accuracy_ok, accuracy = check_model_accuracy(model, X_test, y_test)
    
    # Detect data drift
    drift_results = detect_data_drift(X_test)
    
    # Check prediction distribution
    prob_stats, prob_anomalies = check_prediction_distribution(model, X_test)
    
    # Generate alerts
    alerts = generate_alerts(accuracy_ok, accuracy, drift_results, prob_anomalies)
    
    # Create output directory
    output_dir = Path("dags/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save alerts
    alerts_path = f"{output_dir}/alerts.json"
    save_alerts(alerts, alerts_path)
    
    # Generate monitoring summary
    summary_path = f"{output_dir}/monitoring_summary.json"
    generate_monitoring_summary(accuracy_ok, accuracy, drift_results, prob_stats, prob_anomalies, alerts, summary_path)
    
    logger.info("Model monitoring completed successfully!")
    
    return {
        'accuracy_ok': accuracy_ok,
        'accuracy': accuracy,
        'drift_results': drift_results,
        'alerts': alerts
    }

if __name__ == "__main__":
    monitoring_results = main()
