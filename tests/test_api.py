"""
Test suite for FastAPI application
"""

import pytest
import json
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health_endpoint():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data

def test_example_endpoint():
    """Test example data endpoint"""
    response = client.get("/example")
    assert response.status_code == 200
    data = response.json()
    assert "customer_data" in data
    assert "prediction" in data

def test_predict_endpoint():
    """Test prediction endpoint with valid data"""
    sample_data = {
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
    
    response = client.post("/predict", json=sample_data)
    assert response.status_code == 200
    data = response.json()
    assert "churn_prediction" in data
    assert "probability" in data
    assert data["churn_prediction"] in ["Yes", "No"]
    assert 0 <= data["probability"] <= 1

def test_predict_batch_endpoint():
    """Test batch prediction endpoint"""
    sample_data = [
        {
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
    ]
    
    response = client.post("/predict_batch", json=sample_data)
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1

def test_predict_invalid_data():
    """Test prediction with invalid data"""
    invalid_data = {
        "gender": "Invalid",
        "SeniorCitizen": "not_a_number",
        # Missing required fields
    }
    
    response = client.post("/predict", json=invalid_data)
    assert response.status_code == 422  # Validation error

def test_predict_missing_fields():
    """Test prediction with missing required fields"""
    incomplete_data = {
        "gender": "Female",
        "SeniorCitizen": 0
        # Missing many required fields
    }
    
    response = client.post("/predict", json=incomplete_data)
    assert response.status_code == 422  # Validation error

def test_api_docs():
    """Test API documentation endpoint"""
    response = client.get("/docs")
    assert response.status_code == 200

def test_openapi_schema():
    """Test OpenAPI schema endpoint"""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert "openapi" in schema
    assert "info" in schema
