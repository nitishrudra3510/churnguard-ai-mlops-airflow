"""
Model Retraining Script for Telco Customer Churn Prediction
"""

import pandas as pd
import numpy as np
import joblib
import json
import logging
from pathlib import Path
from datetime import datetime
import shutil
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_latest_data():
    """Load the latest processed data for retraining"""
    logger.info("Loading latest processed data for retraining...")
    
    # Load processed data
    processed_path = "dags/data/processed/processed.csv"
    df = pd.read_csv(processed_path)
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    logger.info(f"Loaded data shape: {X.shape}")
    logger.info(f"Target distribution: {y.value_counts().to_dict()}")
    
    return X, y

def create_retrain_models():
    """Create model configurations for retraining"""
    logger.info("Creating model configurations for retraining...")
    
    models = {
        'logistic_regression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {
                'model__C': [0.1, 1, 10, 100],
                'model__penalty': ['l1', 'l2'],
                'model__solver': ['liblinear', 'saga']
            }
        },
        'random_forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'model__n_estimators': [100, 200, 300],
                'model__max_depth': [10, 20, 30, None],
                'model__min_samples_split': [2, 5, 10],
                'model__min_samples_leaf': [1, 2, 4]
            }
        },
        'xgboost': {
            'model': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
            'params': {
                'model__n_estimators': [100, 200, 300],
                'model__max_depth': [3, 6, 9],
                'model__learning_rate': [0.01, 0.1, 0.2],
                'model__subsample': [0.8, 0.9, 1.0]
            }
        }
    }
    
    return models

def create_smote_pipeline(model):
    """Create pipeline with SMOTE for handling class imbalance"""
    logger.info("Creating SMOTE pipeline...")
    
    pipeline = ImbPipeline([
        ('smote', SMOTE(random_state=42)),
        ('model', model)
    ])
    
    return pipeline

def retrain_models(X, y):
    """Retrain models with latest data"""
    logger.info("Starting model retraining...")
    
    models = create_retrain_models()
    results = {}
    
    for name, config in models.items():
        logger.info(f"Retraining {name}...")
        
        # Create pipeline with SMOTE
        pipeline = create_smote_pipeline(config['model'])
        
        # Randomized search for hyperparameter tuning
        random_search = RandomizedSearchCV(
            pipeline,
            config['params'],
            n_iter=15,  # Reduced iterations for faster retraining
            cv=3,       # 3-fold CV for faster retraining
            scoring='roc_auc',
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        
        # Fit the model
        random_search.fit(X, y)
        
        # Store results
        results[name] = {
            'model': random_search.best_estimator_,
            'best_params': random_search.best_params_,
            'best_score': random_search.best_score_
        }
        
        logger.info(f"{name} - Best CV Score: {random_search.best_score_:.4f}")
        logger.info(f"{name} - Best Params: {random_search.best_params_}")
    
    return results

def select_best_retrained_model(results, X, y):
    """Select the best retrained model"""
    logger.info("Selecting best retrained model...")
    
    best_model_name = max(results.keys(), 
                         key=lambda x: results[x]['best_score'])
    
    best_model = results[best_model_name]['model']
    best_score = results[best_model_name]['best_score']
    
    # Evaluate on full dataset
    y_pred = best_model.predict(X)
    y_pred_proba = best_model.predict_proba(X)[:, 1]
    
    accuracy = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_pred_proba)
    
    logger.info(f"Best retrained model: {best_model_name}")
    logger.info(f"CV Score: {best_score:.4f}")
    logger.info(f"Full Dataset Accuracy: {accuracy:.4f}")
    logger.info(f"Full Dataset AUC: {auc:.4f}")
    
    return best_model_name, best_model, best_score, accuracy, auc

def save_timestamped_model(model, model_name, timestamp):
    """Save model with timestamp"""
    logger.info(f"Saving timestamped model: {model_name}")
    
    # Create timestamped filename
    timestamp_str = timestamp.strftime("%Y%m%d_%H%M")
    timestamped_path = f"dags/models/model_{timestamp_str}.pkl"
    
    # Create models directory
    Path(timestamped_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save model
    joblib.dump(model, timestamped_path)
    logger.info(f"Timestamped model saved to {timestamped_path}")
    
    return timestamped_path

def update_model_symlink(timestamped_path):
    """Update symlink to point to latest model"""
    logger.info("Updating model symlink...")
    
    model_path = "dags/models/model.pkl"
    deployed_path = "dags/models/deployed/model.pkl"
    
    # Create deployed directory
    Path(deployed_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Copy model to deployed location
    shutil.copy2(timestamped_path, model_path)
    shutil.copy2(timestamped_path, deployed_path)
    
    logger.info(f"Model symlink updated. Latest model: {model_path}")

def save_retrain_log(model_name, best_score, accuracy, auc, timestamp, timestamped_path):
    """Save retraining log"""
    logger.info("Saving retraining log...")
    
    log_entry = {
        "retrain_timestamp": timestamp.isoformat(),
        "model_name": model_name,
        "cv_score": float(best_score),
        "full_dataset_accuracy": float(accuracy),
        "full_dataset_auc": float(auc),
        "model_path": timestamped_path,
        "status": "success"
    }
    
    # Load existing log or create new
    log_path = "dags/reports/retrain_log.json"
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    
    try:
        with open(log_path, 'r') as f:
            log_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        log_data = {"retrain_history": []}
    
    # Add new entry
    log_data["retrain_history"].append(log_entry)
    
    # Keep only last 10 entries
    log_data["retrain_history"] = log_data["retrain_history"][-10:]
    
    # Save updated log
    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)
    
    logger.info(f"Retraining log saved to {log_path}")

def compare_with_previous_model(new_accuracy, new_auc):
    """Compare new model with previous model"""
    logger.info("Comparing with previous model...")
    
    try:
        # Load previous model
        previous_model_path = "dags/models/model.pkl"
        previous_model = joblib.load(previous_model_path)
        
        # Load test data for comparison
        test_path = "dags/data/processed/test.csv"
        test_df = pd.read_csv(test_path)
        X_test = test_df.drop('target', axis=1)
        y_test = test_df['target']
        
        # Evaluate previous model
        prev_y_pred = previous_model.predict(X_test)
        prev_y_pred_proba = previous_model.predict_proba(X_test)[:, 1]
        
        prev_accuracy = accuracy_score(y_test, prev_y_pred)
        prev_auc = roc_auc_score(y_test, prev_y_pred_proba)
        
        logger.info(f"Previous model - Accuracy: {prev_accuracy:.4f}, AUC: {prev_auc:.4f}")
        logger.info(f"New model - Accuracy: {new_accuracy:.4f}, AUC: {new_auc:.4f}")
        
        accuracy_improvement = new_accuracy - prev_accuracy
        auc_improvement = new_auc - prev_auc
        
        logger.info(f"Accuracy improvement: {accuracy_improvement:.4f}")
        logger.info(f"AUC improvement: {auc_improvement:.4f}")
        
        return {
            "previous_accuracy": prev_accuracy,
            "previous_auc": prev_auc,
            "accuracy_improvement": accuracy_improvement,
            "auc_improvement": auc_improvement
        }
        
    except Exception as e:
        logger.warning(f"Could not compare with previous model: {e}")
        return None

def main():
    """Main retraining function"""
    logger.info("Starting model retraining process...")
    
    # Get current timestamp
    timestamp = datetime.now()
    
    # Load latest data
    X, y = load_latest_data()
    
    # Retrain models
    results = retrain_models(X, y)
    
    # Select best model
    model_name, best_model, best_score, accuracy, auc = select_best_retrained_model(results, X, y)
    
    # Save timestamped model
    timestamped_path = save_timestamped_model(best_model, model_name, timestamp)
    
    # Update model symlink
    update_model_symlink(timestamped_path)
    
    # Save retraining log
    save_retrain_log(model_name, best_score, accuracy, auc, timestamp, timestamped_path)
    
    # Compare with previous model
    comparison = compare_with_previous_model(accuracy, auc)
    
    logger.info("Model retraining completed successfully!")
    
    return {
        'model_name': model_name,
        'best_score': best_score,
        'accuracy': accuracy,
        'auc': auc,
        'timestamp': timestamp,
        'comparison': comparison
    }

if __name__ == "__main__":
    retrain_results = main()
