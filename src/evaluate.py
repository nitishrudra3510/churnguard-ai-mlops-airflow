"""
Model Evaluation Script for Telco Customer Churn Prediction
"""

import pandas as pd
import numpy as np
import joblib
import json
import logging
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_test_data():
    """Load test data"""
    test_path = "dags/data/processed/test.csv"
    logger.info(f"Loading test data from {test_path}")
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
    
    logger.info(f"Test data shape: {X_test.shape}")
    logger.info(f"Test target distribution: {y_test.value_counts().to_dict()}")
    
    return X_test, y_test

def load_model():
    """Load trained model"""
    model_path = "dags/models/model.pkl"
    logger.info(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate model on test set"""
    logger.info("Evaluating model on test set...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Classification report
    class_report = classification_report(y_test, y_pred, output_dict=True)
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'auc_score': float(auc),
        'confusion_matrix': cm.tolist(),
        'classification_report': class_report
    }
    
    logger.info(f"Test Accuracy: {accuracy:.4f}")
    logger.info(f"Test Precision: {precision:.4f}")
    logger.info(f"Test Recall: {recall:.4f}")
    logger.info(f"Test F1-Score: {f1:.4f}")
    logger.info(f"Test AUC: {auc:.4f}")
    
    return metrics, y_pred, y_pred_proba

def save_metrics(metrics, output_path):
    """Save evaluation metrics to JSON"""
    logger.info(f"Saving metrics to {output_path}")
    
    # Create output directory
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info("Metrics saved successfully")

def plot_confusion_matrix(y_test, y_pred, output_path):
    """Plot and save confusion matrix"""
    logger.info("Creating confusion matrix plot...")
    
    # Create confusion matrix plot
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Churn', 'Churn'], 
                yticklabels=['No Churn', 'Churn'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Confusion matrix plot saved to {output_path}")

def plot_roc_curve(y_test, y_pred_proba, output_path):
    """Plot and save ROC curve"""
    logger.info("Creating ROC curve plot...")
    
    from sklearn.metrics import roc_curve
    
    # Calculate ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    # Create ROC curve plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"ROC curve plot saved to {output_path}")

def save_predictions(X_test, y_test, y_pred, y_pred_proba, output_path):
    """Save predictions to CSV"""
    logger.info("Saving predictions...")
    
    # Create predictions dataframe
    predictions_df = X_test.copy()
    predictions_df['actual'] = y_test
    predictions_df['predicted'] = y_pred
    predictions_df['probability'] = y_pred_proba
    
    # Save to CSV
    predictions_df.to_csv(output_path, index=False)
    logger.info(f"Predictions saved to {output_path}")

def generate_evaluation_report(metrics, output_path):
    """Generate comprehensive evaluation report"""
    logger.info("Generating evaluation report...")
    
    report = {
        "evaluation_summary": {
            "timestamp": pd.Timestamp.now().isoformat(),
            "test_accuracy": metrics['accuracy'],
            "test_precision": metrics['precision'],
            "test_recall": metrics['recall'],
            "test_f1_score": metrics['f1_score'],
            "test_auc_score": metrics['auc_score']
        },
        "model_performance": {
            "accuracy": metrics['accuracy'],
            "precision": metrics['precision'],
            "recall": metrics['recall'],
            "f1_score": metrics['f1_score'],
            "auc_score": metrics['auc_score']
        },
        "confusion_matrix": {
            "true_negatives": int(metrics['confusion_matrix'][0][0]),
            "false_positives": int(metrics['confusion_matrix'][0][1]),
            "false_negatives": int(metrics['confusion_matrix'][1][0]),
            "true_positives": int(metrics['confusion_matrix'][1][1])
        },
        "classification_report": metrics['classification_report']
    }
    
    # Save report
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Evaluation report saved to {output_path}")

def main():
    """Main evaluation function"""
    logger.info("Starting model evaluation...")
    
    # Load test data and model
    X_test, y_test = load_test_data()
    model = load_model()
    
    # Evaluate model
    metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test)
    
    # Create output directory
    output_dir = Path("dags/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    metrics_path = f"{output_dir}/evaluation_metrics.json"
    save_metrics(metrics, metrics_path)
    
    # Create plots
    cm_path = f"{output_dir}/confusion_matrix.png"
    plot_confusion_matrix(y_test, y_pred, cm_path)
    
    roc_path = f"{output_dir}/roc_curve.png"
    plot_roc_curve(y_test, y_pred_proba, roc_path)
    
    # Save predictions
    predictions_path = f"{output_dir}/predictions.csv"
    save_predictions(X_test, y_test, y_pred, y_pred_proba, predictions_path)
    
    # Generate evaluation report
    report_path = f"{output_dir}/evaluation_report.json"
    generate_evaluation_report(metrics, report_path)
    
    logger.info("Model evaluation completed successfully!")
    
    return metrics

if __name__ == "__main__":
    metrics = main()
