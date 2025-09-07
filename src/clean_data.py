"""
Data Cleaning Script for Telco Customer Churn Dataset
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_raw_data():
    """Load the raw dataset"""
    data_path = "/Users/nitishkumar/Documents/data engineer/churnguard-ai-mlops-airflow/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    logger.info(f"Loading raw data from {data_path}")
    df = pd.read_csv(data_path)
    return df

def clean_data(df):
    """Clean the dataset"""
    logger.info("Starting data cleaning process...")
    
    # Create a copy to avoid modifying original
    df_clean = df.copy()
    
    # 1. Trim whitespace from string columns
    logger.info("Trimming whitespace from string columns...")
    string_columns = df_clean.select_dtypes(include=['object']).columns
    for col in string_columns:
        df_clean[col] = df_clean[col].str.strip()
    
    # 2. Convert TotalCharges to numeric (handle empty strings as NaN)
    logger.info("Converting TotalCharges to numeric...")
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
    
    # 3. Add TotalCharges_missing indicator
    logger.info("Adding TotalCharges_missing indicator...")
    df_clean['TotalCharges_missing'] = df_clean['TotalCharges'].isnull().astype(int)
    
    # 4. Fill missing TotalCharges with 0 (as per business logic)
    logger.info("Filling missing TotalCharges with 0...")
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0)
    
    # 5. Drop customerID column
    logger.info("Dropping customerID column...")
    if 'customerID' in df_clean.columns:
        df_clean = df_clean.drop('customerID', axis=1)
    
    # 6. Check for any remaining missing values
    missing_after_clean = df_clean.isnull().sum()
    if missing_after_clean.sum() > 0:
        logger.warning("Remaining missing values after cleaning:")
        logger.warning(missing_after_clean[missing_after_clean > 0])
    else:
        logger.info("No missing values remaining after cleaning")
    
    # 7. Data type validation
    logger.info("Validating data types...")
    logger.info(f"Data types after cleaning:\n{df_clean.dtypes}")
    
    return df_clean

def save_cleaned_data(df, output_path):
    """Save cleaned data to CSV"""
    logger.info(f"Saving cleaned data to {output_path}")
    
    # Create output directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    logger.info(f"Cleaned data saved successfully. Shape: {df.shape}")

def generate_cleaning_report(df_original, df_cleaned, output_dir):
    """Generate cleaning report"""
    logger.info("Generating cleaning report...")
    
    report = {
        "original_shape": [int(x) for x in df_original.shape],
        "cleaned_shape": [int(x) for x in df_cleaned.shape],
        "columns_removed": ["customerID"],
        "columns_added": ["TotalCharges_missing"],
        "missing_values_handled": {
            "TotalCharges": {
                "original_missing": int(df_original['TotalCharges'].isnull().sum()),
                "filled_with": 0,
                "missing_indicator_added": True
            }
        },
        "data_types_changed": {
            "TotalCharges": "object -> float64"
        }
    }
    
    # Save report as JSON
    import json
    report_path = f"{output_dir}/cleaning_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Cleaning report saved to {report_path}")

def main():
    """Main data cleaning function"""
    logger.info("Starting data cleaning process...")
    
    # Load raw data
    df_original = load_raw_data()
    logger.info(f"Original data shape: {df_original.shape}")
    
    # Clean data
    df_cleaned = clean_data(df_original)
    logger.info(f"Cleaned data shape: {df_cleaned.shape}")
    
    # Save cleaned data
    output_path = "dags/data/processed/cleaned_telco.csv"
    save_cleaned_data(df_cleaned, output_path)
    
    # Generate cleaning report
    output_dir = Path("dags/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_cleaning_report(df_original, df_cleaned, output_dir)
    
    logger.info("Data cleaning completed successfully!")
    
    return df_cleaned

if __name__ == "__main__":
    df_cleaned = main()
