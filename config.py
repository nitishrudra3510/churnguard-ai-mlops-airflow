"""
Configuration management for ChurnGuard AI
"""

import os
from pathlib import Path
from typing import Dict, Any
import json

class Config:
    """Configuration class for ChurnGuard AI"""
    
    # Project paths
    PROJECT_ROOT = Path(__file__).parent
    DATA_DIR = PROJECT_ROOT / "dags" / "data"
    MODELS_DIR = PROJECT_ROOT / "dags" / "models"
    REPORTS_DIR = PROJECT_ROOT / "dags" / "reports"
    
    # Data paths
    RAW_DATA_PATH = PROJECT_ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    CLEANED_DATA_PATH = DATA_DIR / "processed" / "cleaned_telco.csv"
    PROCESSED_DATA_PATH = DATA_DIR / "processed" / "processed.csv"
    TRAIN_DATA_PATH = DATA_DIR / "processed" / "train.csv"
    TEST_DATA_PATH = DATA_DIR / "processed" / "test.csv"
    
    # Model paths
    MODEL_PATH = MODELS_DIR / "model.pkl"
    PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
    DEPLOYED_MODEL_PATH = MODELS_DIR / "deployed" / "model.pkl"
    
    # Report paths
    TRAINING_REPORT_PATH = REPORTS_DIR / "training_report.json"
    EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_metrics.json"
    MONITORING_REPORT_PATH = REPORTS_DIR / "monitoring_summary.json"
    ALERTS_PATH = REPORTS_DIR / "alerts.json"
    VALIDATION_REPORT_PATH = REPORTS_DIR / "data_validation_report.json"
    
    # Model configuration
    MODEL_CONFIG = {
        "test_size": 0.2,
        "random_state": 42,
        "cv_folds": 5,
        "accuracy_threshold": 0.80,
        "drift_threshold": 0.05,
        "models": {
            "logistic_regression": {
                "solver": ["liblinear", "lbfgs"],
                "penalty": ["l1", "l2"],
                "C": [0.01, 0.1, 1, 10, 100]
            },
            "random_forest": {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4]
            },
            "xgboost": {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 6, 9],
                "learning_rate": [0.01, 0.1, 0.2],
                "subsample": [0.8, 0.9, 1.0]
            }
        }
    }
    
    # Feature engineering configuration
    FEATURE_CONFIG = {
        "tenure_bins": [0, 12, 24, 48, 72, 100],
        "tenure_labels": ['0-12', '12-24', '24-48', '48-72', '72+'],
        "service_columns": [
            'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
        ],
        "categorical_columns": [
            'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
            'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
            'PaperlessBilling', 'PaymentMethod'
        ],
        "numerical_columns": [
            'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
            'TotalCharges_missing', 'num_services', 'monthly_charges_per_service',
            'total_charges_per_month'
        ]
    }
    
    # API configuration
    API_CONFIG = {
        "host": "0.0.0.0",
        "port": 8000,
        "reload": True,
        "title": "ChurnGuard AI API",
        "description": "Customer Churn Prediction API",
        "version": "1.0.0"
    }
    
    # Monitoring configuration
    MONITORING_CONFIG = {
        "accuracy_threshold": 0.80,
        "drift_threshold": 0.05,
        "prediction_std_threshold": 0.1,
        "monitoring_frequency": "daily"
    }
    
    # Logging configuration
    LOGGING_CONFIG = {
        "level": "INFO",
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "file": "logs/churnguard.log"
    }
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories"""
        directories = [
            cls.DATA_DIR / "raw",
            cls.DATA_DIR / "processed",
            cls.MODELS_DIR / "deployed",
            cls.REPORTS_DIR / "eda_plots",
            Path("logs")
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def load_config(cls, config_file: str = None) -> Dict[str, Any]:
        """Load configuration from file"""
        if config_file and Path(config_file).exists():
            with open(config_file, 'r') as f:
                return json.load(f)
        return {}
    
    @classmethod
    def save_config(cls, config: Dict[str, Any], config_file: str = "config.json"):
        """Save configuration to file"""
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
    
    @classmethod
    def get_env_config(cls) -> Dict[str, Any]:
        """Get configuration from environment variables"""
        return {
            "api_host": os.getenv("API_HOST", cls.API_CONFIG["host"]),
            "api_port": int(os.getenv("API_PORT", cls.API_CONFIG["port"])),
            "model_path": os.getenv("MODEL_PATH", str(cls.MODEL_PATH)),
            "data_path": os.getenv("DATA_PATH", str(cls.RAW_DATA_PATH)),
            "log_level": os.getenv("LOG_LEVEL", cls.LOGGING_CONFIG["level"])
        }

# Global configuration instance
config = Config()

# Create directories on import
config.create_directories()
