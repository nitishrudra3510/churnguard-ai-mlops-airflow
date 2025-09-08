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

# Ensure Streamlit is installed
python -c "import streamlit" 2>/dev/null || {
  echo "📦 Installing Streamlit..."
  pip install --no-cache-dir streamlit >/dev/null 2>&1 || pip install streamlit
}

# Free default and fallback ports if occupied
lsof -ti:8501 | xargs -r kill -9 >/dev/null 2>&1 || true
lsof -ti:8502 | xargs -r kill -9 >/dev/null 2>&1 || true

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

# Start Streamlit dashboard (use lighter, reliable dashboard by default)
PORT=${1:-8502}
APP=${2:-working_dashboard.py}

echo "🚀 Starting Streamlit dashboard..."
echo "App: ${APP}"
echo "Dashboard will be available at: http://localhost:${PORT}"
echo "Press Ctrl+C to stop the dashboard"
echo ""

streamlit run "${APP}" --server.port ${PORT} --server.address 127.0.0.1
