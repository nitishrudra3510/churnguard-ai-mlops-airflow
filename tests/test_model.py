"""
Tests for model functionality
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

class TestModel:
    """Test class for model functions"""
    
    def setup_method(self):
        """Setup test data"""
        # Create sample data
        np.random.seed(42)
        n_samples = 100
        
        self.X_test = np.random.randn(n_samples, 10)
        self.y_test = np.random.randint(0, 2, n_samples)
        
        # Create a simple mock model
        from sklearn.linear_model import LogisticRegression
        self.mock_model = LogisticRegression(random_state=42)
        self.mock_model.fit(self.X_test, self.y_test)
    
    def test_model_prediction_shape(self):
        """Test model prediction output shape"""
        predictions = self.mock_model.predict(self.X_test)
        probabilities = self.mock_model.predict_proba(self.X_test)
        
        # Check prediction shape
        assert predictions.shape[0] == self.X_test.shape[0]
        assert len(predictions.shape) == 1
        
        # Check probability shape
        assert probabilities.shape[0] == self.X_test.shape[0]
        assert probabilities.shape[1] == 2  # Binary classification
    
    def test_model_prediction_values(self):
        """Test model prediction values"""
        predictions = self.mock_model.predict(self.X_test)
        probabilities = self.mock_model.predict_proba(self.X_test)
        
        # Check prediction values are binary
        assert set(predictions).issubset({0, 1})
        
        # Check probability values are between 0 and 1
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)
        
        # Check probabilities sum to 1
        assert np.allclose(probabilities.sum(axis=1), 1.0)
    
    def test_model_consistency(self):
        """Test model prediction consistency"""
        # Make multiple predictions
        pred1 = self.mock_model.predict(self.X_test)
        pred2 = self.mock_model.predict(self.X_test)
        
        # Predictions should be identical
        assert np.array_equal(pred1, pred2)
    
    def test_model_with_different_data(self):
        """Test model with different data shapes"""
        # Test with single sample
        single_sample = self.X_test[0:1]
        pred_single = self.mock_model.predict(single_sample)
        prob_single = self.mock_model.predict_proba(single_sample)
        
        assert pred_single.shape == (1,)
        assert prob_single.shape == (1, 2)
        
        # Test with multiple samples
        multiple_samples = self.X_test[0:5]
        pred_multiple = self.mock_model.predict(multiple_samples)
        prob_multiple = self.mock_model.predict_proba(multiple_samples)
        
        assert pred_multiple.shape == (5,)
        assert prob_multiple.shape == (5, 2)

class TestAPIModel:
    """Test class for API model functionality"""
    
    def test_customer_data_validation(self):
        """Test customer data validation"""
        from app import CustomerData
        
        # Valid customer data
        valid_data = {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 2,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 53.85,
            "TotalCharges": 108.15
        }
        
        customer = CustomerData(**valid_data)
        assert customer.gender == "Female"
        assert customer.tenure == 2
        assert customer.MonthlyCharges == 53.85
    
    def test_prediction_response_validation(self):
        """Test prediction response validation"""
        from app import PredictionResponse
        
        # Valid prediction response
        valid_response = {
            "churn_prediction": "No",
            "churn_probability": 0.25,
            "confidence": "High"
        }
        
        response = PredictionResponse(**valid_response)
        assert response.churn_prediction == "No"
        assert response.churn_probability == 0.25
        assert response.confidence == "High"

if __name__ == "__main__":
    pytest.main([__file__])
