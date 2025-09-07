"""
Model Training Script for Telco Customer Churn Prediction
"""

import pandas as pd
import numpy as np
import joblib
import json
import logging
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_preprocessed_data():
    """Load preprocessed training data"""
    train_path = "dags/data/processed/train.csv"
    logger.info(f"Loading training data from {train_path}")
    df = pd.read_csv(train_path)
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Remove tenure_bin column as it's already processed by the preprocessor
    if 'tenure_bin' in X.columns:
        X = X.drop('tenure_bin', axis=1)
    
    # Remove rows with NaN target values
    valid_mask = ~y.isnull()
    X = X[valid_mask]
    y = y[valid_mask]
    
    logger.info(f"Training data shape: {X.shape}")
    logger.info(f"Target distribution: {y.value_counts().to_dict()}")
    
    return X, y

def create_models():
    """Create model configurations"""
    logger.info("Creating model configurations...")
    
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

def train_models(X, y):
    """Train multiple models with hyperparameter tuning"""
    logger.info("Starting model training...")
    
    models = create_models()
    results = {}
    
    for name, config in models.items():
        logger.info(f"Training {name}...")
        
        # Create pipeline with SMOTE
        pipeline = create_smote_pipeline(config['model'])
        
        # Randomized search for hyperparameter tuning
        random_search = RandomizedSearchCV(
            pipeline,
            config['params'],
            n_iter=20,  # Number of parameter settings sampled
            cv=5,       # 5-fold cross-validation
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
            'best_score': random_search.best_score_,
            'cv_scores': random_search.cv_results_
        }
        
        logger.info(f"{name} - Best CV Score: {random_search.best_score_:.4f}")
        logger.info(f"{name} - Best Params: {random_search.best_params_}")
    
    return results

def evaluate_models(models, X, y):
    """Evaluate all trained models"""
    logger.info("Evaluating models...")
    
    evaluation_results = {}
    
    for name, result in models.items():
        logger.info(f"Evaluating {name}...")
        
        model = result['model']
        
        # Cross-validation scores
        cv_scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
        
        # Predictions
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1]
        
        # Metrics
        auc_score = roc_auc_score(y, y_pred_proba)
        
        evaluation_results[name] = {
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'auc_score': auc_score,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        logger.info(f"{name} - CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        logger.info(f"{name} - AUC: {auc_score:.4f}")
    
    return evaluation_results

def select_best_model(models, evaluation_results):
    """Select the best model based on CV score"""
    logger.info("Selecting best model...")
    
    best_model_name = max(evaluation_results.keys(), 
                         key=lambda x: evaluation_results[x]['cv_mean'])
    
    best_model = models[best_model_name]['model']
    best_score = evaluation_results[best_model_name]['cv_mean']
    
    logger.info(f"Best model: {best_model_name} with CV score: {best_score:.4f}")
    
    return best_model_name, best_model, best_score

def save_model(model, model_name, output_path):
    """Save the best model"""
    logger.info(f"Saving {model_name} model to {output_path}")
    
    # Create output directory
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save model
    joblib.dump(model, output_path)
    logger.info("Model saved successfully")

def save_training_report(models, evaluation_results, best_model_name, best_score, output_path):
    """Save training report with metadata and scores"""
    logger.info("Saving training report...")
    
    # Create output directory
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Prepare report data
    report = {
        "training_metadata": {
            "timestamp": pd.Timestamp.now().isoformat(),
            "best_model": best_model_name,
            "best_cv_score": float(best_score),
            "total_models_trained": len(models)
        },
        "model_scores": {}
    }
    
    # Add scores for each model
    for name, result in evaluation_results.items():
        report["model_scores"][name] = {
            "cv_mean": float(result['cv_mean']),
            "cv_std": float(result['cv_std']),
            "auc_score": float(result['auc_score']),
            "best_params": models[name]['best_params']
        }
    
    # Save report
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Training report saved to {output_path}")

def main():
    """Main training function"""
    logger.info("Starting model training process...")
    
    # Load preprocessed data
    X, y = load_preprocessed_data()
    
    # Train models
    models = train_models(X, y)
    
    # Evaluate models
    evaluation_results = evaluate_models(models, X, y)
    
    # Select best model
    best_model_name, best_model, best_score = select_best_model(models, evaluation_results)
    
    # Save best model
    model_path = "dags/models/model.pkl"
    save_model(best_model, best_model_name, model_path)
    
    # Save training report
    report_path = "dags/reports/training_report.json"
    save_training_report(models, evaluation_results, best_model_name, best_score, report_path)
    
    logger.info("Model training completed successfully!")
    
    return best_model, best_model_name, evaluation_results

if __name__ == "__main__":
    best_model, best_model_name, evaluation_results = main()
