#!/bin/bash


echo "🌪️ Starting ChurnGuard AI Airflow Setup..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Creating one..."
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

# Set Airflow home directory
export AIRFLOW_HOME=$(pwd)/airflow_home

# Create Airflow home directory
mkdir -p $AIRFLOW_HOME

# Initialize Airflow database
echo "🗄️ Initializing Airflow database..."
airflow db init

# Create admin user (skip if already exists)
echo "👤 Creating admin user..."
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@churnguard.ai \
    --password admin || echo "Admin user already exists"

# Create necessary directories
mkdir -p $AIRFLOW_HOME/dags
mkdir -p $AIRFLOW_HOME/logs
mkdir -p $AIRFLOW_HOME/plugins

# Copy DAG to Airflow dags folder
cp dags/mlops_pipeline.py $AIRFLOW_HOME/dags/

echo ""
echo "✅ Airflow setup completed!"
echo ""
echo "🚀 Starting Airflow services..."
echo ""
echo "📊 Web UI will be available at: http://localhost:8080"
echo "👤 Username: admin"
echo "🔑 Password: admin"
echo ""
echo "Press Ctrl+C to stop all services"
echo ""

# Start Airflow services in background
echo "Starting Airflow webserver..."
airflow webserver --port 8080 &
WEBSERVER_PID=$!

# Wait a moment for webserver to start
sleep 5

echo "Starting Airflow scheduler..."
airflow scheduler &
SCHEDULER_PID=$!

# Function to cleanup on exit
cleanup() {
    echo ""
    echo "🛑 Stopping Airflow services..."
    kill $WEBSERVER_PID $SCHEDULER_PID 2>/dev/null
    echo "✅ Airflow services stopped"
    exit 0
}

# Set trap to cleanup on script exit
trap cleanup SIGINT SIGTERM

# Wait for processes
wait
