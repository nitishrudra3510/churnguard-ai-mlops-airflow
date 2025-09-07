"""
Apache Airflow DAG for MLOps Pipeline
Telco Customer Churn Prediction Pipeline
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python_operator import PythonOperator
from airflow.operators.bash_operator import BashOperator
from airflow.operators.dummy_operator import DummyOperator
from airflow.models import Variable
import json
import logging

# Default arguments
default_args = {
    'owner': 'mlops_team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Create DAG
dag = DAG(
    'churnguard_mlops_pipeline',
    default_args=default_args,
    description='End-to-end MLOps pipeline for customer churn prediction',
    schedule_interval='@daily',  # Run daily
    catchup=False,
    max_active_runs=1,
    tags=['mlops', 'churn', 'prediction']
)

# Task 1: Data Ingestion
def ingest_data(**context):
    """Ingest raw data"""
    import pandas as pd
    from pathlib import Path
    
    # Load raw data
    data_path = "/Users/nitishkumar/Documents/data engineer/churnguard-ai-mlops-airflow/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    df = pd.read_csv(data_path)
    
    # Save to raw data directory
    raw_path = "dags/data/raw/telco_raw.csv"
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)
    
    # Push metadata to XCom
    context['task_instance'].xcom_push(key='data_shape', value=df.shape)
    context['task_instance'].xcom_push(key='data_columns', value=list(df.columns))
    
    return f"Data ingested successfully. Shape: {df.shape}"

ingest_task = PythonOperator(
    task_id='ingest_data',
    python_callable=ingest_data,
    dag=dag
)

# Task 2: Data Cleaning
def clean_data(**context):
    """Clean the data"""
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
    
    from clean_data import main as clean_main
    result = clean_main()
    
    # Push metadata to XCom
    context['task_instance'].xcom_push(key='cleaned_shape', value=result.shape)
    
    return f"Data cleaned successfully. Shape: {result.shape}"

clean_task = PythonOperator(
    task_id='clean_data',
    python_callable=clean_data,
    dag=dag
)

# Task 3: Data Preprocessing
def preprocess_data(**context):
    """Preprocess the data"""
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
    
    from preprocess import main as preprocess_main
    X_train, X_test, y_train, y_test, preprocessor = preprocess_main()
    
    # Push metadata to XCom
    context['task_instance'].xcom_push(key='train_shape', value=X_train.shape)
    context['task_instance'].xcom_push(key='test_shape', value=X_test.shape)
    
    return f"Data preprocessed successfully. Train: {X_train.shape}, Test: {X_test.shape}"

preprocess_task = PythonOperator(
    task_id='preprocess_data',
    python_callable=preprocess_data,
    dag=dag
)

# Task 4: Model Training
def train_model(**context):
    """Train the model"""
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
    
    from train import main as train_main
    best_model, best_model_name, evaluation_results = train_main()
    
    # Push metadata to XCom
    context['task_instance'].xcom_push(key='best_model_name', value=best_model_name)
    context['task_instance'].xcom_push(key='evaluation_results', value=evaluation_results)
    
    return f"Model trained successfully. Best model: {best_model_name}"

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag
)

# Task 5: Model Evaluation
def evaluate_model(**context):
    """Evaluate the model"""
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
    
    from evaluate import main as evaluate_main
    metrics = evaluate_main()
    
    # Push metrics to XCom
    context['task_instance'].xcom_push(key='test_accuracy', value=metrics['accuracy'])
    context['task_instance'].xcom_push(key='test_auc', value=metrics['auc_score'])
    
    return f"Model evaluated successfully. Accuracy: {metrics['accuracy']:.4f}"

evaluate_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag
)

# Task 6: Model Monitoring
def monitor_model(**context):
    """Monitor the model"""
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
    
    from monitor import main as monitor_main
    monitoring_results = monitor_main()
    
    # Push monitoring results to XCom
    context['task_instance'].xcom_push(key='accuracy_ok', value=monitoring_results['accuracy_ok'])
    context['task_instance'].xcom_push(key='alerts', value=monitoring_results['alerts'])
    
    return f"Model monitoring completed. Accuracy OK: {monitoring_results['accuracy_ok']}"

monitor_task = PythonOperator(
    task_id='monitor_model',
    python_callable=monitor_model,
    dag=dag
)

# Task 7: Conditional Retraining
def should_retrain(**context):
    """Check if model should be retrained"""
    accuracy_ok = context['task_instance'].xcom_pull(key='accuracy_ok')
    alerts = context['task_instance'].xcom_pull(key='alerts')
    
    # Retrain if accuracy is below threshold or if there are high-severity alerts
    high_severity_alerts = [alert for alert in alerts if alert['severity'] == 'high']
    
    should_retrain = not accuracy_ok or len(high_severity_alerts) > 0
    
    context['task_instance'].xcom_push(key='should_retrain', value=should_retrain)
    
    return f"Should retrain: {should_retrain}"

retrain_decision_task = PythonOperator(
    task_id='retrain_decision',
    python_callable=should_retrain,
    dag=dag
)

# Task 8: Retrain Model (conditional)
def retrain_model(**context):
    """Retrain the model if needed"""
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
    
    from retrain import main as retrain_main
    retrain_results = retrain_main()
    
    # Push retrain results to XCom
    context['task_instance'].xcom_push(key='retrain_accuracy', value=retrain_results['accuracy'])
    context['task_instance'].xcom_push(key='retrain_auc', value=retrain_results['auc'])
    
    return f"Model retrained successfully. Accuracy: {retrain_results['accuracy']:.4f}"

retrain_task = PythonOperator(
    task_id='retrain_model',
    python_callable=retrain_model,
    dag=dag
)

# Task 9: Deploy Model
def deploy_model(**context):
    """Deploy the model"""
    import shutil
    from pathlib import Path
    
    # Copy model to deployed location
    model_path = "dags/models/model.pkl"
    deployed_path = "dags/models/deployed/model.pkl"
    
    # Create deployed directory
    Path(deployed_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Copy model
    shutil.copy2(model_path, deployed_path)
    
    # Also copy preprocessor
    preprocessor_path = "dags/models/preprocessor.pkl"
    deployed_preprocessor_path = "dags/models/deployed/preprocessor.pkl"
    shutil.copy2(preprocessor_path, deployed_preprocessor_path)
    
    return "Model deployed successfully"

deploy_task = PythonOperator(
    task_id='deploy_model',
    python_callable=deploy_model,
    dag=dag
)

# Task 10: Pipeline Summary
def pipeline_summary(**context):
    """Generate pipeline summary"""
    # Pull data from XCom
    data_shape = context['task_instance'].xcom_pull(key='data_shape')
    cleaned_shape = context['task_instance'].xcom_pull(key='cleaned_shape')
    train_shape = context['task_instance'].xcom_pull(key='train_shape')
    test_shape = context['task_instance'].xcom_pull(key='test_shape')
    best_model_name = context['task_instance'].xcom_pull(key='best_model_name')
    test_accuracy = context['task_instance'].xcom_pull(key='test_accuracy')
    test_auc = context['task_instance'].xcom_pull(key='test_auc')
    accuracy_ok = context['task_instance'].xcom_pull(key='accuracy_ok')
    should_retrain = context['task_instance'].xcom_pull(key='should_retrain')
    
    summary = {
        "pipeline_execution": {
            "timestamp": datetime.now().isoformat(),
            "data_shape": data_shape,
            "cleaned_shape": cleaned_shape,
            "train_shape": train_shape,
            "test_shape": test_shape,
            "best_model": best_model_name,
            "test_accuracy": test_accuracy,
            "test_auc": test_auc,
            "accuracy_ok": accuracy_ok,
            "retrained": should_retrain
        }
    }
    
    # Save summary
    summary_path = "dags/reports/pipeline_summary.json"
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    return f"Pipeline completed successfully. Accuracy: {test_accuracy:.4f}"

summary_task = PythonOperator(
    task_id='pipeline_summary',
    python_callable=pipeline_summary,
    dag=dag
)

# Task Dependencies
ingest_task >> clean_task >> preprocess_task >> train_task >> evaluate_task >> monitor_task

# Conditional retraining
monitor_task >> retrain_decision_task
retrain_decision_task >> retrain_task >> deploy_task
retrain_decision_task >> deploy_task

# Final summary
deploy_task >> summary_task
