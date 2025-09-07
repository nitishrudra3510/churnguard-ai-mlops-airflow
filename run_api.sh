#!/bin/bash

# ChurnGuard AI - Run API Script
# This script starts the FastAPI application

echo "🚀 Starting ChurnGuard AI API..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Please run setup first:"
    echo "   python -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Check if required files exist
if [ ! -f "dags/models/model.pkl" ]; then
    echo "❌ Model not found. Please run the training pipeline first:"
    echo "   python src/train.py"
    exit 1
fi

if [ ! -f "dags/models/preprocessor.pkl" ]; then
    echo "❌ Preprocessor not found. Please run the preprocessing pipeline first:"
    echo "   python src/preprocess.py"
    exit 1
fi

# Start the API
echo "✅ Starting FastAPI server on http://localhost:8000"
echo "📚 API documentation available at http://localhost:8000/docs"
echo "🔍 Health check available at http://localhost:8000/health"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

uvicorn app:app --reload --port 8000 --host 0.0.0.0
