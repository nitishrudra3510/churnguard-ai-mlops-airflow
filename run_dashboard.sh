#!/bin/bash

# ChurnGuard AI - Dashboard Runner Script
# This script starts the Streamlit dashboard for model performance visualization

echo "🎯 Starting ChurnGuard AI Dashboard..."
echo "=================================="

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Creating one..."
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
else
    echo "✅ Virtual environment found. Activating..."
    source venv/bin/activate
fi

# Check if reports exist
if [ ! -f "dags/reports/evaluation_metrics.json" ]; then
    echo "⚠️  No evaluation reports found. Running pipeline first..."
    echo "Running data validation..."
    python src/validate_data.py
    
    echo "Running data cleaning..."
    python src/clean_data.py
    
    echo "Running preprocessing..."
    python src/preprocess.py
    
    echo "Running training..."
    python src/train.py
    
    echo "Running evaluation..."
    python src/evaluate.py
    
    echo "Running monitoring..."
    python src/monitor.py
    
    echo "Running explainability analysis..."
    python src/explain_model.py
fi

# Start Streamlit dashboard
echo "🚀 Starting Streamlit dashboard..."
echo "Dashboard will be available at: http://localhost:8501"
echo "Press Ctrl+C to stop the dashboard"
echo ""

streamlit run dashboard.py --server.port 8501 --server.address 0.0.0.0
