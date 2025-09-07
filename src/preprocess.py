"""
Data Preprocessing Script for Telco Customer Churn Dataset
"""

import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_cleaned_data():
    """Load the cleaned dataset"""
    data_path = "dags/data/processed/cleaned_telco.csv"
    logger.info(f"Loading cleaned data from {data_path}")
    df = pd.read_csv(data_path)
    return df

def create_engineered_features(df):
    """Create engineered features"""
    logger.info("Creating engineered features...")
    
    df_processed = df.copy()
    
    # 1. Create tenure bins
    logger.info("Creating tenure bins...")
    df_processed['tenure_bin'] = pd.cut(
        df_processed['tenure'], 
        bins=[0, 12, 24, 48, 72, 100], 
        labels=['0-12', '12-24', '24-48', '48-72', '72+']
    )
    
    # 2. Count number of services
    logger.info("Creating num_services feature...")
    service_columns = [
        'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    
    # Convert Yes/No to 1/0 for counting
    service_df = df_processed[service_columns].replace({
        'Yes': 1, 
        'No': 0, 
        'No phone service': 0,
        'No internet service': 0
    })
    # Ensure all values are numeric
    service_df = service_df.astype(int)
    df_processed['num_services'] = service_df.sum(axis=1)
    
    # 3. Create monthly charges per service ratio
    logger.info("Creating monthly_charges_per_service feature...")
    df_processed['monthly_charges_per_service'] = df_processed['MonthlyCharges'] / (df_processed['num_services'] + 1)
    
    # 4. Create total charges per month ratio
    logger.info("Creating total_charges_per_month feature...")
    df_processed['total_charges_per_month'] = df_processed['TotalCharges'] / (df_processed['tenure'] + 1)
    
    logger.info(f"Added engineered features. New shape: {df_processed.shape}")
    return df_processed

def prepare_features_and_target(df):
    """Prepare features and target variable"""
    logger.info("Preparing features and target variable...")
    
    # Define target variable
    target = 'Churn'
    
    # Separate features and target
    X = df.drop(target, axis=1)
    y = df[target].map({'Yes': 1, 'No': 0})  # Convert to binary
    
    # Remove rows with NaN target values
    valid_mask = ~y.isnull()
    X = X[valid_mask]
    y = y[valid_mask]
    
    logger.info(f"After removing NaN targets: X shape: {X.shape}, y shape: {y.shape}")
    
    # Define categorical and numerical columns
    categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
    numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    
    logger.info(f"Categorical columns: {categorical_columns}")
    logger.info(f"Numerical columns: {numerical_columns}")
    logger.info(f"Target distribution: {y.value_counts().to_dict()}")
    
    return X, y, categorical_columns, numerical_columns

def create_preprocessing_pipeline(categorical_columns, numerical_columns):
    """Create preprocessing pipeline"""
    logger.info("Creating preprocessing pipeline...")
    
    # Create transformers
    categorical_transformer = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
    numerical_transformer = StandardScaler()
    
    # Create column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', categorical_transformer, categorical_columns),
            ('num', numerical_transformer, numerical_columns)
        ],
        remainder='passthrough'
    )
    
    logger.info("Preprocessing pipeline created successfully")
    return preprocessor

def fit_and_transform_data(preprocessor, X, y, categorical_columns, numerical_columns):
    """Fit preprocessor and transform data"""
    logger.info("Fitting preprocessor and transforming data...")
    
    # Fit and transform features
    X_transformed = preprocessor.fit_transform(X)
    
    # Get feature names
    feature_names = []
    
    # Add categorical feature names
    if hasattr(preprocessor.named_transformers_['cat'], 'get_feature_names_out'):
        cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_columns)
        feature_names.extend(cat_features)
    
    # Add numerical feature names
    feature_names.extend(numerical_columns)
    
    # Add any remaining features
    remaining_features = [col for col in X.columns if col not in categorical_columns + numerical_columns]
    feature_names.extend(remaining_features)
    
    logger.info(f"Transformed data shape: {X_transformed.shape}")
    logger.info(f"Number of features: {len(feature_names)}")
    
    return X_transformed, feature_names

def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into train and test sets"""
    logger.info(f"Splitting data with test_size={test_size}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Train set shape: {X_train.shape}")
    logger.info(f"Test set shape: {X_test.shape}")
    logger.info(f"Train target distribution: {np.bincount(y_train)}")
    logger.info(f"Test target distribution: {np.bincount(y_test)}")
    
    return X_train, X_test, y_train, y_test

def save_preprocessed_data(X_train, X_test, y_train, y_test, feature_names, output_dir):
    """Save preprocessed data"""
    logger.info("Saving preprocessed data...")
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save as CSV
    train_df = pd.DataFrame(X_train, columns=feature_names)
    train_df['target'] = y_train
    train_df.to_csv(f"{output_dir}/train.csv", index=False)
    
    test_df = pd.DataFrame(X_test, columns=feature_names)
    test_df['target'] = y_test
    test_df.to_csv(f"{output_dir}/test.csv", index=False)
    
    # Save combined processed data
    all_df = pd.DataFrame(X_train, columns=feature_names)
    all_df['target'] = y_train
    all_df = pd.concat([all_df, pd.DataFrame(X_test, columns=feature_names).assign(target=y_test)], ignore_index=True)
    all_df.to_csv(f"{output_dir}/processed.csv", index=False)
    
    logger.info(f"Preprocessed data saved to {output_dir}")

def save_preprocessor(preprocessor, output_path):
    """Save preprocessor to file"""
    logger.info(f"Saving preprocessor to {output_path}")
    
    # Create output directory
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save preprocessor
    joblib.dump(preprocessor, output_path)
    logger.info("Preprocessor saved successfully")

def transform_for_predict(df, preprocessor_path="dags/models/preprocessor.pkl"):
    """Transform new data for prediction (exposed function)"""
    logger.info("Transforming data for prediction...")
    
    # Load preprocessor
    preprocessor = joblib.load(preprocessor_path)
    
    # Transform data
    X_transformed = preprocessor.transform(df)
    
    logger.info(f"Data transformed for prediction. Shape: {X_transformed.shape}")
    return X_transformed

def main():
    """Main preprocessing function"""
    logger.info("Starting data preprocessing...")
    
    # Load cleaned data
    df = load_cleaned_data()
    logger.info(f"Loaded data shape: {df.shape}")
    
    # Create engineered features
    df_processed = create_engineered_features(df)
    
    # Prepare features and target
    X, y, categorical_columns, numerical_columns = prepare_features_and_target(df_processed)
    
    # Create preprocessing pipeline
    preprocessor = create_preprocessing_pipeline(categorical_columns, numerical_columns)
    
    # Fit and transform data
    X_transformed, feature_names = fit_and_transform_data(preprocessor, X, y, categorical_columns, numerical_columns)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X_transformed, y)
    
    # Save preprocessed data
    output_dir = "dags/data/processed"
    save_preprocessed_data(X_train, X_test, y_train, y_test, feature_names, output_dir)
    
    # Save preprocessor
    preprocessor_path = "dags/models/preprocessor.pkl"
    save_preprocessor(preprocessor, preprocessor_path)
    
    logger.info("Data preprocessing completed successfully!")
    
    return X_train, X_test, y_train, y_test, preprocessor

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, preprocessor = main()
