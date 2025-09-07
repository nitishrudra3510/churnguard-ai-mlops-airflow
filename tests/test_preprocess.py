"""
Tests for preprocessing functionality
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocess import create_engineered_features, prepare_features_and_target, create_preprocessing_pipeline

class TestPreprocessing:
    """Test class for preprocessing functions"""
    
    def setup_method(self):
        """Setup test data"""
        self.sample_data = pd.DataFrame({
            'gender': ['Male', 'Female', 'Male'],
            'SeniorCitizen': [0, 1, 0],
            'Partner': ['Yes', 'No', 'Yes'],
            'Dependents': ['No', 'Yes', 'No'],
            'tenure': [1, 34, 2],
            'PhoneService': ['No', 'Yes', 'Yes'],
            'MultipleLines': ['No phone service', 'No', 'No'],
            'InternetService': ['DSL', 'DSL', 'Fiber optic'],
            'OnlineSecurity': ['No', 'Yes', 'No'],
            'OnlineBackup': ['Yes', 'No', 'Yes'],
            'DeviceProtection': ['No', 'Yes', 'No'],
            'TechSupport': ['No', 'No', 'No'],
            'StreamingTV': ['No', 'No', 'No'],
            'StreamingMovies': ['No', 'No', 'No'],
            'Contract': ['Month-to-month', 'One year', 'Month-to-month'],
            'PaperlessBilling': ['Yes', 'No', 'Yes'],
            'PaymentMethod': ['Electronic check', 'Mailed check', 'Electronic check'],
            'MonthlyCharges': [29.85, 56.95, 53.85],
            'TotalCharges': [29.85, 1889.5, 108.15],
            'Churn': ['No', 'No', 'Yes']
        })
    
    def test_create_engineered_features(self):
        """Test engineered features creation"""
        df_processed = create_engineered_features(self.sample_data)
        
        # Check if new features are created
        assert 'tenure_bin' in df_processed.columns
        assert 'num_services' in df_processed.columns
        assert 'monthly_charges_per_service' in df_processed.columns
        assert 'total_charges_per_month' in df_processed.columns
        
        # Check tenure_bin values
        assert df_processed['tenure_bin'].dtype.name == 'category'
        
        # Check num_services calculation
        assert df_processed['num_services'].dtype == 'int64'
        assert df_processed['num_services'].min() >= 0
        
        # Check monthly_charges_per_service calculation
        assert not df_processed['monthly_charges_per_service'].isnull().any()
        
        # Check total_charges_per_month calculation
        assert not df_processed['total_charges_per_month'].isnull().any()
    
    def test_prepare_features_and_target(self):
        """Test features and target preparation"""
        X, y, categorical_columns, numerical_columns = prepare_features_and_target(self.sample_data)
        
        # Check if target is binary
        assert y.dtype == 'int64'
        assert set(y.unique()).issubset({0, 1})
        
        # Check if features don't contain target
        assert 'Churn' not in X.columns
        
        # Check categorical columns
        assert len(categorical_columns) > 0
        assert all(col in X.columns for col in categorical_columns)
        
        # Check numerical columns
        assert len(numerical_columns) > 0
        assert all(col in X.columns for col in numerical_columns)
    
    def test_create_preprocessing_pipeline(self):
        """Test preprocessing pipeline creation"""
        X, y, categorical_columns, numerical_columns = prepare_features_and_target(self.sample_data)
        preprocessor = create_preprocessing_pipeline(categorical_columns, numerical_columns)
        
        # Check if preprocessor is created
        assert preprocessor is not None
        
        # Check if it has the right transformers
        assert 'cat' in preprocessor.named_transformers_
        assert 'num' in preprocessor.named_transformers_
    
    def test_pipeline_fit_transform(self):
        """Test pipeline fit and transform"""
        X, y, categorical_columns, numerical_columns = prepare_features_and_target(self.sample_data)
        preprocessor = create_preprocessing_pipeline(categorical_columns, numerical_columns)
        
        # Fit and transform
        X_transformed = preprocessor.fit_transform(X)
        
        # Check output shape
        assert X_transformed.shape[0] == X.shape[0]
        assert X_transformed.shape[1] > 0
        
        # Check for NaN values
        assert not np.isnan(X_transformed).any()
        
        # Check for infinite values
        assert not np.isinf(X_transformed).any()

if __name__ == "__main__":
    pytest.main([__file__])
