#!/bin/bash

# ChurnGuard AI - Run Pipeline Once Script
# This script runs the complete ML pipeline once

echo "🔄 Running ChurnGuard AI Pipeline..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Creating one..."
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

# Create necessary directories
mkdir -p dags/data/{raw,processed}
mkdir -p dags/models
mkdir -p dags/reports/eda_plots
mkdir -p dags/models/deployed

echo "📊 Step 1/6: Running EDA..."
python src/eda.py
if [ $? -ne 0 ]; then
    echo "❌ EDA failed"
    exit 1
fi

echo "🧹 Step 2/6: Cleaning data..."
python src/clean_data.py
if [ $? -ne 0 ]; then
    echo "❌ Data cleaning failed"
    exit 1
fi

echo "⚙️ Step 3/6: Preprocessing data..."
python src/preprocess.py
if [ $? -ne 0 ]; then
    echo "❌ Data preprocessing failed"
    exit 1
fi

echo "🤖 Step 4/6: Training model..."
python src/train.py
if [ $? -ne 0 ]; then
    echo "❌ Model training failed"
    exit 1
fi

echo "📈 Step 5/6: Evaluating model..."
python src/evaluate.py
if [ $? -ne 0 ]; then
    echo "❌ Model evaluation failed"
    exit 1
fi

echo "🔍 Step 6/6: Monitoring model..."
python src/monitor.py
if [ $? -ne 0 ]; then
    echo "❌ Model monitoring failed"
    exit 1
fi

echo ""
echo "✅ Pipeline completed successfully!"
echo "📁 Results saved in dags/reports/"
echo "🤖 Model saved in dags/models/"
echo ""
echo "To start the API, run: ./run_api.sh"
echo "To view results, check dags/reports/ directory"
