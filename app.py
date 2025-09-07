"""
FastAPI Application for Telco Customer Churn Prediction
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import List, Dict, Any
import uvicorn

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="ChurnGuard AI API",
    description="Customer Churn Prediction API",
    version="1.0.0"
)

# Global variables for model and preprocessor
model = None
preprocessor = None

# Pydantic models for request/response
class CustomerData(BaseModel):
    """Customer data model for prediction"""
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

class PredictionResponse(BaseModel):
    """Prediction response model"""
    churn_prediction: str
    churn_probability: float
    confidence: str

class HealthResponse(BaseModel):
    """Health check response model"""
    status: str
    message: str
    model_loaded: bool

def load_model_and_preprocessor():
    """Load model and preprocessor"""
    global model, preprocessor
    
    try:
        # Load model
        model_path = "dags/models/deployed/model.pkl"
        if not Path(model_path).exists():
            model_path = "dags/models/model.pkl"
        
        model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        
        # Load preprocessor
        preprocessor_path = "dags/models/deployed/preprocessor.pkl"
        if not Path(preprocessor_path).exists():
            preprocessor_path = "dags/models/preprocessor.pkl"
        
        preprocessor = joblib.load(preprocessor_path)
        logger.info(f"Preprocessor loaded from {preprocessor_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error loading model/preprocessor: {e}")
        return False

def preprocess_customer_data(customer_data: CustomerData) -> pd.DataFrame:
    """Preprocess customer data for prediction"""
    logger.info("Preprocessing customer data...")
    
    # Convert to dictionary
    data_dict = customer_data.dict()
    
    # Create DataFrame
    df = pd.DataFrame([data_dict])
    
    # Add engineered features (same as in preprocessing script)
    # 1. Create tenure bins
    df['tenure_bin'] = pd.cut(
        df['tenure'], 
        bins=[0, 12, 24, 48, 72, 100], 
        labels=['0-12', '12-24', '24-48', '48-72', '72+']
    )
    
    # 2. Count number of services
    service_columns = [
        'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    
    # Convert Yes/No to 1/0 for counting
    service_df = df[service_columns].replace({
        'Yes': 1, 
        'No': 0, 
        'No phone service': 0,
        'No internet service': 0
    })
    service_df = service_df.astype(int)
    df['num_services'] = service_df.sum(axis=1)
    
    # 3. Create monthly charges per service ratio
    df['monthly_charges_per_service'] = df['MonthlyCharges'] / (df['num_services'] + 1)
    
    # 4. Create total charges per month ratio
    df['total_charges_per_month'] = df['TotalCharges'] / (df['tenure'] + 1)
    
    # 5. Add TotalCharges_missing indicator
    df['TotalCharges_missing'] = df['TotalCharges'].isnull().astype(int)
    
    # Fill missing TotalCharges with 0
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    
    # Now manually create the same features as in the training data
    # This mimics the one-hot encoding and scaling from the training pipeline
    
    # One-hot encode categorical variables (excluding tenure_bin which is already categorical)
    df_encoded = pd.get_dummies(df, columns=[
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod'
    ], drop_first=True)
    
    # Remove tenure_bin as it's not in the model training data
    # The model was trained without this feature
    
    # Scale numerical variables (using the same scaling as in training)
    numerical_columns = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 
                        'TotalCharges_missing', 'num_services', 'monthly_charges_per_service', 
                        'total_charges_per_month']
    
    # Load the scaler from the training data statistics
    train_data = pd.read_csv('dags/data/processed/train.csv')
    train_numerical = train_data[numerical_columns]
    
    for col in numerical_columns:
        if col in df_encoded.columns:
            mean_val = train_numerical[col].mean()
            std_val = train_numerical[col].std()
            df_encoded[col] = (df_encoded[col] - mean_val) / std_val
    
    # Get the exact columns the model expects (without tenure_bin)
    model_columns = [
        'gender_Male', 'Partner_Yes', 'Dependents_Yes', 'PhoneService_Yes',
        'MultipleLines_No phone service', 'MultipleLines_Yes', 'InternetService_Fiber optic',
        'InternetService_No', 'OnlineSecurity_No internet service', 'OnlineSecurity_Yes',
        'OnlineBackup_No internet service', 'OnlineBackup_Yes', 'DeviceProtection_No internet service',
        'DeviceProtection_Yes', 'TechSupport_No internet service', 'TechSupport_Yes',
        'StreamingTV_No internet service', 'StreamingTV_Yes', 'StreamingMovies_No internet service',
        'StreamingMovies_Yes', 'Contract_One year', 'Contract_Two year', 'PaperlessBilling_Yes',
        'PaymentMethod_Credit card (automatic)', 'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check',
        'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 'TotalCharges_missing',
        'num_services', 'monthly_charges_per_service', 'total_charges_per_month'
    ]
    
    # Add missing columns with 0 values
    for col in model_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    
    # Reorder columns to match model expectations
    df_encoded = df_encoded[model_columns]
    
    logger.info(f"Preprocessed data shape: {df_encoded.shape}")
    return df_encoded

def predict_churn(customer_data: CustomerData) -> Dict[str, Any]:
    """Predict churn for a customer"""
    logger.info("Making churn prediction...")
    
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Preprocess data (this now returns transformed data)
        X_transformed = preprocess_customer_data(customer_data)
        
        # Make prediction
        prediction = model.predict(X_transformed)[0]
        probability = model.predict_proba(X_transformed)[0][1]
        
        # Convert prediction to string
        churn_prediction = "Yes" if prediction == 1 else "No"
        
        # Determine confidence level
        if probability > 0.8 or probability < 0.2:
            confidence = "High"
        elif probability > 0.6 or probability < 0.4:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        result = {
            "churn_prediction": churn_prediction,
            "churn_probability": float(probability),
            "confidence": confidence
        }
        
        logger.info(f"Prediction: {churn_prediction}, Probability: {probability:.4f}")
        return result
        
    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# API Endpoints

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Welcome to ChurnGuard AI API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    model_loaded = model is not None and preprocessor is not None
    
    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        message="API is running" if model_loaded else "Model not loaded",
        model_loaded=model_loaded
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(customer_data: CustomerData):
    """Predict customer churn"""
    result = predict_churn(customer_data)
    return PredictionResponse(**result)

@app.post("/predict_batch")
async def predict_batch(customers: List[CustomerData]):
    """Predict churn for multiple customers"""
    if not customers:
        raise HTTPException(status_code=400, detail="No customer data provided")
    
    results = []
    for i, customer in enumerate(customers):
        try:
            result = predict_churn(customer)
            result["customer_id"] = i
            results.append(result)
        except Exception as e:
            results.append({
                "customer_id": i,
                "error": str(e)
            })
    
    return {"predictions": results}

@app.get("/model_info")
async def model_info():
    """Get model information"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "model_loaded": True,
        "preprocessor_loaded": preprocessor is not None
    }

# Startup event
@app.on_event("startup")
async def startup_event():
    """Load model and preprocessor on startup"""
    logger.info("Starting up ChurnGuard AI API...")
    success = load_model_and_preprocessor()
    
    if success:
        logger.info("API startup completed successfully")
    else:
        logger.error("API startup failed - model not loaded")

# Example usage endpoint
@app.get("/example")
async def get_example():
    """Get example customer data"""
    example_data = {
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
    
    return {
        "example_customer": example_data,
        "usage": "POST this data to /predict endpoint"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
