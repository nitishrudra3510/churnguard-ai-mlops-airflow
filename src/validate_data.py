"""
Data Validation Script
Validates data quality and schema compliance
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import json
from typing import Dict, List, Any

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def validate_data_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate data schema and types"""
    logger.info("Validating data schema...")
    
    # Expected schema
    expected_schema = {
        'gender': 'object',
        'SeniorCitizen': 'int64',
        'Partner': 'object',
        'Dependents': 'object',
        'tenure': 'int64',
        'PhoneService': 'object',
        'MultipleLines': 'object',
        'InternetService': 'object',
        'OnlineSecurity': 'object',
        'OnlineBackup': 'object',
        'DeviceProtection': 'object',
        'TechSupport': 'object',
        'StreamingTV': 'object',
        'StreamingMovies': 'object',
        'Contract': 'object',
        'PaperlessBilling': 'object',
        'PaymentMethod': 'object',
        'MonthlyCharges': 'float64',
        'TotalCharges': 'float64',
        'Churn': 'object'
    }
    
    validation_results = {
        'schema_valid': True,
        'missing_columns': [],
        'type_mismatches': [],
        'unexpected_columns': []
    }
    
    # Check for missing columns
    for col, expected_type in expected_schema.items():
        if col not in df.columns:
            validation_results['missing_columns'].append(col)
            validation_results['schema_valid'] = False
    
    # Check for unexpected columns
    for col in df.columns:
        if col not in expected_schema:
            validation_results['unexpected_columns'].append(col)
    
    # Check data types
    for col, expected_type in expected_schema.items():
        if col in df.columns:
            actual_type = str(df[col].dtype)
            if actual_type != expected_type:
                validation_results['type_mismatches'].append({
                    'column': col,
                    'expected': expected_type,
                    'actual': actual_type
                })
                validation_results['schema_valid'] = False
    
    return validation_results

def validate_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate data quality metrics"""
    logger.info("Validating data quality...")
    
    quality_results = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': {},
        'duplicate_rows': df.duplicated().sum(),
        'data_quality_score': 0.0
    }
    
    # Check missing values
    missing_values = df.isnull().sum()
    quality_results['missing_values'] = missing_values[missing_values > 0].to_dict()
    
    # Calculate data quality score
    total_cells = len(df) * len(df.columns)
    missing_cells = df.isnull().sum().sum()
    duplicate_cells = quality_results['duplicate_rows'] * len(df.columns)
    
    quality_score = 1.0 - (missing_cells + duplicate_cells) / total_cells
    quality_results['data_quality_score'] = quality_score
    
    return quality_results

def validate_categorical_values(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate categorical column values"""
    logger.info("Validating categorical values...")
    
    categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
    validation_results = {
        'categorical_validation': True,
        'invalid_values': {},
        'value_counts': {}
    }
    
    # Expected values for each categorical column
    expected_values = {
        'gender': ['Male', 'Female'],
        'Partner': ['Yes', 'No'],
        'Dependents': ['Yes', 'No'],
        'PhoneService': ['Yes', 'No'],
        'MultipleLines': ['Yes', 'No', 'No phone service'],
        'InternetService': ['DSL', 'Fiber optic', 'No'],
        'OnlineSecurity': ['Yes', 'No', 'No internet service'],
        'OnlineBackup': ['Yes', 'No', 'No internet service'],
        'DeviceProtection': ['Yes', 'No', 'No internet service'],
        'TechSupport': ['Yes', 'No', 'No internet service'],
        'StreamingTV': ['Yes', 'No', 'No internet service'],
        'StreamingMovies': ['Yes', 'No', 'No internet service'],
        'Contract': ['Month-to-month', 'One year', 'Two year'],
        'PaperlessBilling': ['Yes', 'No'],
        'PaymentMethod': ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
        'Churn': ['Yes', 'No']
    }
    
    for col in categorical_columns:
        if col in expected_values:
            unique_values = df[col].unique()
            invalid_values = [val for val in unique_values if val not in expected_values[col]]
            
            if invalid_values:
                validation_results['invalid_values'][col] = invalid_values
                validation_results['categorical_validation'] = False
            
            validation_results['value_counts'][col] = df[col].value_counts().to_dict()
    
    return validation_results

def validate_numerical_ranges(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate numerical column ranges"""
    logger.info("Validating numerical ranges...")
    
    numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    validation_results = {
        'numerical_validation': True,
        'out_of_range_values': {},
        'statistics': {}
    }
    
    # Expected ranges for numerical columns
    expected_ranges = {
        'SeniorCitizen': (0, 1),
        'tenure': (0, 100),
        'MonthlyCharges': (0, 200),
        'TotalCharges': (0, 10000)
    }
    
    for col in numerical_columns:
        if col in expected_ranges:
            min_val, max_val = expected_ranges[col]
            out_of_range = df[(df[col] < min_val) | (df[col] > max_val)]
            
            if len(out_of_range) > 0:
                validation_results['out_of_range_values'][col] = {
                    'count': len(out_of_range),
                    'min_found': df[col].min(),
                    'max_found': df[col].max(),
                    'expected_range': (min_val, max_val)
                }
                validation_results['numerical_validation'] = False
            
            validation_results['statistics'][col] = {
                'mean': df[col].mean(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'median': df[col].median()
            }
    
    return validation_results

def generate_validation_report(df: pd.DataFrame, output_dir: str = "dags/reports") -> Dict[str, Any]:
    """Generate comprehensive validation report"""
    logger.info("Generating validation report...")
    
    # Run all validations
    schema_results = validate_data_schema(df)
    quality_results = validate_data_quality(df)
    categorical_results = validate_categorical_values(df)
    numerical_results = validate_numerical_ranges(df)
    
    # Compile comprehensive report
    validation_report = {
        'validation_timestamp': pd.Timestamp.now().isoformat(),
        'data_shape': df.shape,
        'schema_validation': schema_results,
        'quality_validation': quality_results,
        'categorical_validation': categorical_results,
        'numerical_validation': numerical_results,
        'overall_valid': all([
            schema_results['schema_valid'],
            quality_results['data_quality_score'] > 0.8,
            categorical_results['categorical_validation'],
            numerical_results['numerical_validation']
        ])
    }
    
    # Save report
    output_path = Path(output_dir) / "data_validation_report.json"
    with open(output_path, 'w') as f:
        json.dump(validation_report, f, indent=2, default=str)
    
    logger.info(f"Validation report saved to {output_path}")
    return validation_report

def main():
    """Main validation function"""
    logger.info("Starting data validation...")
    
    # Load data
    data_path = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if not Path(data_path).exists():
        logger.error(f"Data file not found: {data_path}")
        return
    
    df = pd.read_csv(data_path)
    logger.info(f"Loaded data with shape: {df.shape}")
    
    # Generate validation report
    validation_report = generate_validation_report(df)
    
    # Print summary
    print("\n" + "="*50)
    print("DATA VALIDATION SUMMARY")
    print("="*50)
    print(f"Data Shape: {validation_report['data_shape']}")
    print(f"Schema Valid: {validation_report['schema_validation']['schema_valid']}")
    print(f"Data Quality Score: {validation_report['quality_validation']['data_quality_score']:.2f}")
    print(f"Categorical Valid: {validation_report['categorical_validation']['categorical_validation']}")
    print(f"Numerical Valid: {validation_report['numerical_validation']['numerical_validation']}")
    print(f"Overall Valid: {validation_report['overall_valid']}")
    
    if not validation_report['overall_valid']:
        print("\n⚠️  Data validation issues found:")
        if validation_report['schema_validation']['missing_columns']:
            print(f"  - Missing columns: {validation_report['schema_validation']['missing_columns']}")
        if validation_report['quality_validation']['missing_values']:
            print(f"  - Missing values: {validation_report['quality_validation']['missing_values']}")
        if validation_report['categorical_validation']['invalid_values']:
            print(f"  - Invalid categorical values: {validation_report['categorical_validation']['invalid_values']}")
    else:
        print("\n✅ Data validation passed successfully!")
    
    print("="*50)

if __name__ == "__main__":
    main()
