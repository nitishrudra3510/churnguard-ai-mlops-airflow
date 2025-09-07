"""
Model Explainability and Feature Importance Analysis
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.tree import plot_tree
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import logging
from typing import Dict, List, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_model_and_data():
    """Load trained model and test data"""
    logger.info("Loading model and data...")
    
    # Load model
    model_path = "dags/models/model.pkl"
    model = joblib.load(model_path)
    
    # Load test data
    test_data = pd.read_csv("dags/data/processed/test.csv")
    X_test = test_data.drop(['target', 'tenure_bin'], axis=1, errors='ignore')
    y_test = test_data['target']
    
    # Load preprocessor
    preprocessor_path = "dags/models/preprocessor.pkl"
    preprocessor = joblib.load(preprocessor_path)
    
    # Transform data
    X_transformed = preprocessor.transform(X_test)
    
    return model, X_transformed, y_test, preprocessor

def get_feature_names(preprocessor) -> List[str]:
    """Get feature names from preprocessor"""
    feature_names = []
    
    # Add categorical feature names
    if hasattr(preprocessor.named_transformers_['cat'], 'get_feature_names_out'):
        cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out()
        feature_names.extend(cat_features)
    
    # Add numerical feature names
    num_features = preprocessor.named_transformers_['num'].get_feature_names_out()
    feature_names.extend(num_features)
    
    return feature_names

def calculate_feature_importance(model, X_test, y_test, feature_names: List[str]) -> Dict[str, Any]:
    """Calculate feature importance using multiple methods"""
    logger.info("Calculating feature importance...")
    
    importance_results = {}
    
    # 1. Built-in feature importance (for tree-based models)
    if hasattr(model, 'feature_importances_'):
        importance_results['built_in'] = {
            'importance': model.feature_importances_,
            'feature_names': feature_names
        }
    
    # 2. Permutation importance
    try:
        perm_importance = permutation_importance(
            model, X_test, y_test, 
            n_repeats=10, 
            random_state=42,
            n_jobs=-1
        )
        importance_results['permutation'] = {
            'importance': perm_importance.importances_mean,
            'std': perm_importance.importances_std,
            'feature_names': feature_names
        }
    except Exception as e:
        logger.warning(f"Could not calculate permutation importance: {e}")
    
    # 3. SHAP values (if available)
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test[:100])  # Use subset for speed
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Use positive class
        
        importance_results['shap'] = {
            'values': shap_values,
            'feature_names': feature_names
        }
    except ImportError:
        logger.warning("SHAP not available. Install with: pip install shap")
    except Exception as e:
        logger.warning(f"Could not calculate SHAP values: {e}")
    
    return importance_results

def create_feature_importance_plots(importance_results: Dict[str, Any], output_dir: str = "dags/reports"):
    """Create feature importance visualizations"""
    logger.info("Creating feature importance plots...")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # 1. Built-in importance plot
    if 'built_in' in importance_results:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        importance_df = pd.DataFrame({
            'feature': importance_results['built_in']['feature_names'],
            'importance': importance_results['built_in']['importance']
        }).sort_values('importance', ascending=True)
        
        ax.barh(importance_df['feature'], importance_df['importance'])
        ax.set_xlabel('Feature Importance')
        ax.set_title('Built-in Feature Importance')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'feature_importance_builtin.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. Permutation importance plot
    if 'permutation' in importance_results:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        importance_df = pd.DataFrame({
            'feature': importance_results['permutation']['feature_names'],
            'importance': importance_results['permutation']['importance'],
            'std': importance_results['permutation']['std']
        }).sort_values('importance', ascending=True)
        
        ax.barh(importance_df['feature'], importance_df['importance'], 
                xerr=importance_df['std'], capsize=5)
        ax.set_xlabel('Permutation Importance')
        ax.set_title('Permutation Feature Importance')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'feature_importance_permutation.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Combined importance plot
    if 'built_in' in importance_results and 'permutation' in importance_results:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Built-in importance
        builtin_df = pd.DataFrame({
            'feature': importance_results['built_in']['feature_names'],
            'importance': importance_results['built_in']['importance']
        }).sort_values('importance', ascending=True).tail(15)
        
        ax1.barh(builtin_df['feature'], builtin_df['importance'])
        ax1.set_xlabel('Built-in Importance')
        ax1.set_title('Top 15 Features - Built-in Importance')
        ax1.grid(True, alpha=0.3)
        
        # Permutation importance
        perm_df = pd.DataFrame({
            'feature': importance_results['permutation']['feature_names'],
            'importance': importance_results['permutation']['importance']
        }).sort_values('importance', ascending=True).tail(15)
        
        ax2.barh(perm_df['feature'], perm_df['importance'])
        ax2.set_xlabel('Permutation Importance')
        ax2.set_title('Top 15 Features - Permutation Importance')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'feature_importance_combined.png', dpi=300, bbox_inches='tight')
        plt.close()

def create_shap_plots(importance_results: Dict[str, Any], X_test, output_dir: str = "dags/reports"):
    """Create SHAP plots if available"""
    if 'shap' not in importance_results:
        return
    
    try:
        import shap
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # SHAP summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            importance_results['shap']['values'], 
            X_test[:100], 
            feature_names=importance_results['shap']['feature_names'],
            show=False
        )
        plt.title('SHAP Summary Plot')
        plt.tight_layout()
        plt.savefig(output_path / 'shap_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # SHAP bar plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            importance_results['shap']['values'], 
            X_test[:100], 
            feature_names=importance_results['shap']['feature_names'],
            plot_type="bar",
            show=False
        )
        plt.title('SHAP Feature Importance')
        plt.tight_layout()
        plt.savefig(output_path / 'shap_bar.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.warning(f"Could not create SHAP plots: {e}")

def analyze_prediction_distribution(model, X_test, y_test, feature_names: List[str]) -> Dict[str, Any]:
    """Analyze prediction distribution and patterns"""
    logger.info("Analyzing prediction distribution...")
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate prediction statistics
    prediction_stats = {
        'total_predictions': len(y_pred),
        'positive_predictions': int(np.sum(y_pred)),
        'negative_predictions': int(np.sum(1 - y_pred)),
        'mean_probability': float(np.mean(y_pred_proba)),
        'std_probability': float(np.std(y_pred_proba)),
        'min_probability': float(np.min(y_pred_proba)),
        'max_probability': float(np.max(y_pred_proba))
    }
    
    # Analyze prediction confidence
    high_confidence = np.sum((y_pred_proba > 0.8) | (y_pred_proba < 0.2))
    medium_confidence = np.sum((y_pred_proba >= 0.4) & (y_pred_proba <= 0.6))
    low_confidence = np.sum((y_pred_proba > 0.2) & (y_pred_proba < 0.4)) + np.sum((y_pred_proba > 0.6) & (y_pred_proba < 0.8))
    
    confidence_analysis = {
        'high_confidence': int(high_confidence),
        'medium_confidence': int(medium_confidence),
        'low_confidence': int(low_confidence),
        'high_confidence_pct': float(high_confidence / len(y_pred) * 100),
        'medium_confidence_pct': float(medium_confidence / len(y_pred) * 100),
        'low_confidence_pct': float(low_confidence / len(y_pred) * 100)
    }
    
    return {
        'prediction_stats': prediction_stats,
        'confidence_analysis': confidence_analysis
    }

def generate_explainability_report(importance_results: Dict[str, Any], 
                                 prediction_analysis: Dict[str, Any],
                                 output_dir: str = "dags/reports") -> Dict[str, Any]:
    """Generate comprehensive explainability report"""
    logger.info("Generating explainability report...")
    
    report = {
        'explainability_timestamp': pd.Timestamp.now().isoformat(),
        'feature_importance': {},
        'prediction_analysis': prediction_analysis
    }
    
    # Add feature importance results
    if 'built_in' in importance_results:
        top_features = pd.DataFrame({
            'feature': importance_results['built_in']['feature_names'],
            'importance': importance_results['built_in']['importance']
        }).sort_values('importance', ascending=False).head(10)
        
        report['feature_importance']['built_in'] = {
            'top_features': top_features.to_dict('records'),
            'total_features': len(importance_results['built_in']['feature_names'])
        }
    
    if 'permutation' in importance_results:
        top_features = pd.DataFrame({
            'feature': importance_results['permutation']['feature_names'],
            'importance': importance_results['permutation']['importance']
        }).sort_values('importance', ascending=False).head(10)
        
        report['feature_importance']['permutation'] = {
            'top_features': top_features.to_dict('records'),
            'total_features': len(importance_results['permutation']['feature_names'])
        }
    
    # Save report
    output_path = Path(output_dir) / "model_explainability_report.json"
    with open(output_path, 'w') as f:
        import json
        json.dump(report, f, indent=2, default=str)
    
    logger.info(f"Explainability report saved to {output_path}")
    return report

def main():
    """Main explainability analysis function"""
    logger.info("Starting model explainability analysis...")
    
    try:
        # Load model and data
        model, X_test, y_test, preprocessor = load_model_and_data()
        
        # Get feature names
        feature_names = get_feature_names(preprocessor)
        logger.info(f"Analyzing {len(feature_names)} features")
        
        # Calculate feature importance
        importance_results = calculate_feature_importance(model, X_test, y_test, feature_names)
        
        # Create visualizations
        create_feature_importance_plots(importance_results)
        create_shap_plots(importance_results, X_test)
        
        # Analyze prediction distribution
        prediction_analysis = analyze_prediction_distribution(model, X_test, y_test, feature_names)
        
        # Generate report
        explainability_report = generate_explainability_report(importance_results, prediction_analysis)
        
        # Print summary
        print("\n" + "="*60)
        print("MODEL EXPLAINABILITY ANALYSIS SUMMARY")
        print("="*60)
        
        if 'built_in' in importance_results:
            top_features = pd.DataFrame({
                'feature': importance_results['built_in']['feature_names'],
                'importance': importance_results['built_in']['importance']
            }).sort_values('importance', ascending=False).head(5)
            
            print("\nTop 5 Most Important Features (Built-in):")
            for _, row in top_features.iterrows():
                print(f"  {row['feature']}: {row['importance']:.4f}")
        
        print(f"\nPrediction Analysis:")
        print(f"  Total Predictions: {prediction_analysis['prediction_stats']['total_predictions']}")
        print(f"  Positive Predictions: {prediction_analysis['prediction_stats']['positive_predictions']}")
        print(f"  Mean Probability: {prediction_analysis['prediction_stats']['mean_probability']:.3f}")
        print(f"  High Confidence: {prediction_analysis['confidence_analysis']['high_confidence_pct']:.1f}%")
        
        print("\n✅ Model explainability analysis completed successfully!")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Error in explainability analysis: {e}")
        raise

if __name__ == "__main__":
    main()
