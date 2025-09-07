"""
Exploratory Data Analysis for Telco Customer Churn Dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data():
    """Load the raw dataset"""
    data_path = "/Users/nitishkumar/Documents/data engineer/churnguard-ai-mlops-airflow/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    return df

def basic_info(df):
    """Print basic information about the dataset"""
    logger.info("=== DATASET BASIC INFORMATION ===")
    print(f"Dataset shape: {df.shape}")
    print(f"Number of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")
    
    print("\n=== DATA TYPES ===")
    print(df.dtypes)
    
    print("\n=== MISSING VALUES ===")
    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0])
    
    print("\n=== FIRST FEW ROWS ===")
    print(df.head())
    
    return missing_values

def detect_numeric_as_object(df):
    """Detect columns that are numeric but stored as object"""
    logger.info("=== DETECTING NUMERIC COLUMNS STORED AS OBJECT ===")
    
    numeric_as_object = []
    for col in df.columns:
        if df[col].dtype == 'object':
            # Try to convert to numeric
            try:
                pd.to_numeric(df[col], errors='raise')
                numeric_as_object.append(col)
                print(f"Column '{col}' appears to be numeric but stored as object")
            except (ValueError, TypeError):
                pass
    
    return numeric_as_object

def create_plots(df, output_dir):
    """Create various EDA plots"""
    logger.info("Creating EDA plots...")
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Target variable distribution
    plt.figure(figsize=(8, 6))
    df['Churn'].value_counts().plot(kind='bar')
    plt.title('Churn Distribution')
    plt.xlabel('Churn')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/churn_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Numeric features distribution
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, col in enumerate(numeric_cols[:4]):  # Plot first 4 numeric columns
            if i < len(axes):
                df[col].hist(bins=30, ax=axes[i])
                axes[i].set_title(f'Distribution of {col}')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Frequency')
        
        # Hide unused subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].set_visible(False)
            
        plt.tight_layout()
        plt.savefig(f"{output_dir}/numeric_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Categorical features
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, col in enumerate(categorical_cols[:4]):  # Plot first 4 categorical columns
            if i < len(axes):
                value_counts = df[col].value_counts()
                value_counts.plot(kind='bar', ax=axes[i])
                axes[i].set_title(f'Distribution of {col}')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Count')
                axes[i].tick_params(axis='x', rotation=45)
        
        # Hide unused subplots
        for i in range(len(categorical_cols), len(axes)):
            axes[i].set_visible(False)
            
        plt.tight_layout()
        plt.savefig(f"{output_dir}/categorical_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Correlation heatmap for numeric features
    if len(numeric_cols) > 1:
        plt.figure(figsize=(10, 8))
        correlation_matrix = df[numeric_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Correlation Matrix of Numeric Features')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/correlation_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # 5. Churn rate by categorical features
    categorical_cols_no_id = [col for col in categorical_cols if col not in ['customerID', 'Churn']]
    if len(categorical_cols_no_id) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, col in enumerate(categorical_cols_no_id[:4]):
            if i < len(axes):
                churn_by_category = df.groupby(col)['Churn'].value_counts(normalize=True).unstack()
                churn_by_category.plot(kind='bar', ax=axes[i])
                axes[i].set_title(f'Churn Rate by {col}')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Proportion')
                axes[i].legend(title='Churn')
                axes[i].tick_params(axis='x', rotation=45)
        
        # Hide unused subplots
        for i in range(len(categorical_cols_no_id), len(axes)):
            axes[i].set_visible(False)
            
        plt.tight_layout()
        plt.savefig(f"{output_dir}/churn_by_category.png", dpi=300, bbox_inches='tight')
        plt.close()

def save_summary(df, output_dir):
    """Save summary statistics to CSV"""
    logger.info("Saving summary statistics...")
    
    # Basic statistics
    summary_stats = df.describe(include='all')
    summary_stats.to_csv(f"{output_dir}/summary_statistics.csv")
    
    # Missing values summary
    missing_summary = df.isnull().sum().to_frame('missing_count')
    missing_summary['missing_percentage'] = (missing_summary['missing_count'] / len(df)) * 100
    missing_summary.to_csv(f"{output_dir}/missing_values_summary.csv")
    
    # Data types summary
    dtype_summary = df.dtypes.to_frame('data_type')
    dtype_summary.to_csv(f"{output_dir}/data_types_summary.csv")

def main():
    """Main EDA function"""
    logger.info("Starting Exploratory Data Analysis...")
    
    # Create output directory
    output_dir = Path("dags/reports/eda_plots")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    df = load_data()
    
    # Basic information
    missing_values = basic_info(df)
    
    # Detect numeric as object
    numeric_as_object = detect_numeric_as_object(df)
    
    # Create plots
    create_plots(df, output_dir)
    
    # Save summary
    save_summary(df, output_dir)
    
    logger.info(f"EDA completed! Plots saved to {output_dir}")
    logger.info(f"Found {len(numeric_as_object)} columns stored as object but appear numeric: {numeric_as_object}")
    
    return df

if __name__ == "__main__":
    df = main()
