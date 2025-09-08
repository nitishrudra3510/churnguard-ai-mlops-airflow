# ChurnGuard AI - MLOps Pipeline

A complete end-to-end MLOps pipeline for customer churn prediction using Apache Airflow, FastAPI, and Docker.

## 🚀 Project Overview

ChurnGuard AI is a comprehensive machine learning operations (MLOps) solution that predicts customer churn for telecommunications companies. The project includes data processing, model training, evaluation, monitoring, and deployment components.

## 📁 Project Structure

```
churnguard-ai-mlops-airflow/
├── dags/
│   ├── data/
│   │   ├── raw/                    # Raw data storage
│   │   └── processed/              # Processed data storage
│   ├── models/                     # Model artifacts
│   │   └── deployed/               # Production models
│   ├── reports/                    # Analysis reports and plots
│   │   └── eda_plots/             # EDA visualizations
│   └── mlops_pipeline.py          # Airflow DAG
├── src/
│   ├── eda.py                     # Exploratory Data Analysis
│   ├── clean_data.py              # Data cleaning
│   ├── preprocess.py              # Data preprocessing
│   ├── train.py                   # Model training
│   ├── evaluate.py                # Model evaluation
│   ├── monitor.py                 # Model monitoring
│   └── retrain.py                 # Model retraining
├── tests/
│   ├── test_preprocess.py         # Preprocessing tests
│   └── test_model.py              # Model tests
├── app.py                         # FastAPI application
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Docker configuration
├── docker-compose.yml             # Docker Compose setup
└── README.md                      # This file
```

## 🛠️ Setup Instructions

### Prerequisites

- Python 3.9+
- Docker and Docker Compose
- Git

### 1. Clone the Repository

```bash
git clone <repository-url>
cd churnguard-ai-mlops-airflow
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Pipeline

Execute the pipeline scripts in order:

```bash
# 1. Exploratory Data Analysis
python src/eda.py

# 2. Data Cleaning
python src/clean_data.py

# 3. Data Preprocessing
python src/preprocess.py

# 4. Model Training
python src/train.py

# 5. Model Evaluation
python src/evaluate.py

# 6. Model Monitoring
python src/monitor.py
```

## 🚀 Running the API

### Local Development

```bash
uvicorn app:app --reload --port 8000
```

### Using Docker

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build and run individually
docker build -t churnguard-ai .
docker run -p 8000:8000 churnguard-ai
```

The API will be available at `http://localhost:8000`

## 📊 API Endpoints

### Health Check
```bash
GET /health
```

### Single Prediction
```bash
POST /predict
Content-Type: application/json

{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 53.85,
  "TotalCharges": 108.15
}
```

### Batch Prediction
```bash
POST /predict_batch
Content-Type: application/json

[
  {
    "gender": "Female",
    "SeniorCitizen": 0,
    // ... other fields
  }
]
```

### Example Data
```bash
GET /example
```

## 🔄 Airflow Pipeline

### Setup Airflow

1. Initialize Airflow database:
```bash
airflow db init
```

2. Create admin user:
```bash
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com
```

3. Start Airflow services:
```bash
# Terminal 1 - Web Server
airflow webserver --port 8080

# Terminal 2 - Scheduler
airflow scheduler
```

4. Access Airflow UI at `http://localhost:8080`

### Enable DAG

1. Login to Airflow UI
2. Find the `churnguard_mlops_pipeline` DAG
3. Toggle the DAG to enable it
4. The pipeline will run daily by default

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html

# Run specific test file
pytest tests/test_preprocess.py -v
```

## 📈 Monitoring and Alerts

The system includes comprehensive monitoring:

- **Accuracy Monitoring**: Alerts when model accuracy drops below 80%
- **Data Drift Detection**: Kolmogorov-Smirnov tests on numeric features
- **Prediction Distribution Analysis**: Detects anomalies in prediction patterns

Monitor results are saved in `dags/reports/`:
- `monitoring_summary.json` - Comprehensive monitoring report
- `alerts.json` - Active alerts and warnings

## 🔄 Model Retraining

The system supports automatic retraining:

```bash
python src/retrain.py
```

Retraining is triggered when:
- Model accuracy drops below threshold
- High-severity data drift is detected
- Manual retraining is requested

## 📊 Reports and Visualizations

Generated reports are stored in `dags/reports/`:

- **EDA Plots**: Distribution plots, correlation heatmaps, churn analysis
- **Training Report**: Model performance metrics and hyperparameters
- **Evaluation Metrics**: Test set performance and confusion matrices
- **Monitoring Summary**: Real-time model health status

## 🐳 Docker Deployment

### Production Deployment

```bash
# Build production image
docker build -t churnguard-ai:latest .

# Run with environment variables
docker run -d \
  -p 8000:8000 \
  -e PYTHONPATH=/app \
  churnguard-ai:latest
```

### Docker Compose

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## 🔧 Configuration

### Environment Variables

- `PYTHONPATH`: Set to `/app` for Docker deployments
- `AIRFLOW_HOME`: Airflow home directory (default: `~/airflow`)

### Model Configuration

Models are automatically saved and versioned:
- `dags/models/model.pkl` - Current production model
- `dags/models/model_YYYYMMDD_HHMM.pkl` - Timestamped versions
- `dags/models/deployed/model.pkl` - Deployed model copy

## 📋 Complete Run Guide

### 🚀 Quick Start Commands

Follow these exact commands to run the complete ChurnGuard AI pipeline:

#### 1. **Environment Setup**
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install OpenMP for XGBoost (macOS)
brew install libomp
```

#### 2. **Run Complete Pipeline**
```bash
# Option A: Run individual scripts in sequence
python src/clean_data.py
python src/preprocess.py
python src/train.py
python src/evaluate.py
python src/monitor.py

# Option B: Use the helper script (if available)
./run_pipeline_once.sh
```

#### 3. **Start FastAPI Server**
```bash
# Start the API server
uvicorn app:app --reload --port 8000

# Or use the helper script
./run_api.sh
```

#### 4. **Test the API**
```bash
# Health check
curl http://localhost:8000/health

# Test prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "gender": "Female",
       "SeniorCitizen": 0,
       "Partner": "Yes",
       "Dependents": "No",
       "tenure": 2,
       "PhoneService": "Yes",
       "MultipleLines": "No",
       "InternetService": "DSL",
       "OnlineSecurity": "No",
       "OnlineBackup": "Yes",
       "DeviceProtection": "No",
       "TechSupport": "No",
       "StreamingTV": "No",
       "StreamingMovies": "No",
       "Contract": "Month-to-month",
       "PaperlessBilling": "Yes",
       "PaymentMethod": "Electronic check",
       "MonthlyCharges": 53.85,
       "TotalCharges": 108.15
     }'
```

#### 5. **Run Tests**
```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov-report=html
```

#### 6. **Setup Airflow** (Optional)
```bash
# Initialize Airflow database
airflow db init

# Start Airflow services (in separate terminals)
airflow webserver --port 8080
airflow scheduler

# Or use the helper script
./start_airflow_local.sh
```

### 📊 **Check Results**

After running the pipeline, check these outputs:

```bash
# View model performance
cat dags/reports/evaluation_metrics.json | python -m json.tool

# Check monitoring alerts
cat dags/reports/alerts.json | python -m json.tool

# View training results
cat dags/reports/training_report.json | python -m json.tool

# List generated files
ls -la dags/reports/
```

### 🔧 **Troubleshooting Commands**

```bash
# Check Python version
python3 --version

# Check if virtual environment is active
which python

# Reinstall dependencies if needed
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall

# Check API status
curl -s http://localhost:8000/health | python -m json.tool

# View logs
tail -f logs/*.log
```

### 🛠️ **Helper Scripts**

The project includes convenient helper scripts:

```bash
# Make scripts executable (first time only)
chmod +x run_api.sh run_pipeline_once.sh start_airflow_local.sh run_dashboard.sh

# Run complete pipeline in one command
./run_pipeline_once.sh

# Start API server
./run_api.sh

# Start Airflow locally
./start_airflow_local.sh

# Start performance dashboard
./run_dashboard.sh
```

### 🎯 Streamlit Dashboard (Updated)

The project includes two Streamlit dashboards:

- `working_dashboard.py` (recommended): lightweight, most reliable
- `dashboard.py`: full dashboard with Plotly charts

Run any one of these options:

```bash
# Option A) Recommended: run reliable dashboard on a fresh port
source venv/bin/activate
./run_dashboard.sh 8504 working_dashboard.py
# Open: http://localhost:8504

# Option B) Run full dashboard manually on a clean port
source venv/bin/activate
streamlit run dashboard.py --server.port 8505 --server.address 127.0.0.1
# Open: http://127.0.0.1:8505

# If a port is busy or a previous process was suspended (Ctrl+Z):
lsof -ti:8504,8505 | xargs -r kill -9
```

Notes:
- If you see a blank page, switch to a fresh port as above and hard refresh the browser (Cmd/Ctrl+Shift+R).
- We replaced unsupported `st.histogram` with matplotlib for stability.
- The dashboard auto-detects probability column name (`probability` or `prediction_probability`).

### 📊 **Performance Dashboard**

The project includes a Streamlit dashboard for visualizing model performance:

```bash
# Start the dashboard
./run_dashboard.sh

# Or run directly
streamlit run dashboard.py --server.port 8501
```

The dashboard provides:
- **Model Performance Metrics**: Accuracy, Precision, Recall, F1-Score
- **Feature Importance**: Built-in and permutation importance
- **Confusion Matrix**: Visual representation of predictions
- **Monitoring Alerts**: Real-time performance and drift alerts
- **Data Drift Analysis**: Feature-level drift detection
- **Prediction Distribution**: Analysis of prediction patterns

### 🔍 **Model Explainability**

Generate detailed model explainability reports:

```bash
# Run explainability analysis
python src/explain_model.py
```

This creates:
- **Feature Importance Plots**: Multiple importance methods
- **SHAP Visualizations**: Model interpretability
- **Prediction Analysis**: Confidence and distribution analysis
- **Explainability Report**: Comprehensive JSON report

### ✅ **Data Validation**

Validate data quality and schema compliance:

```bash
# Run data validation
python src/validate_data.py
```

This checks:
- **Schema Compliance**: Column types and structure
- **Data Quality**: Missing values, duplicates
- **Categorical Values**: Valid category values
- **Numerical Ranges**: Value range validation

### 📈 **Expected Outputs**

After successful execution, you should see:

1. **Model Performance**: ~72% accuracy, ~58% AUC
2. **Generated Files**: 
   - `dags/models/model.pkl` (trained model)
   - `dags/models/preprocessor.pkl` (data preprocessor)
   - `dags/reports/*.json` (performance reports)
   - `dags/reports/*.png` (visualizations)
3. **API Status**: Healthy and running on port 8000
4. **Monitoring Alerts**: Performance and drift alerts generated

### 🎯 **Quick Validation**

Run these commands to verify everything is working:

```bash
# Check API health
curl http://localhost:8000/health

# View model performance
cat dags/reports/evaluation_metrics.json | python -m json.tool

# Check if all required files exist
ls -la dags/models/ dags/reports/
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Run the test suite
6. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For issues and questions:
1. Check the logs in `dags/reports/`
2. Review the API documentation at `http://localhost:8000/docs`
3. Check Airflow UI for pipeline status
4. Open an issue in the repository

## 🔮 Future Enhancements

- [ ] Real-time data streaming integration
- [ ] Advanced model explainability features
- [ ] A/B testing framework
- [ ] Multi-model ensemble support
- [ ] Advanced alerting and notification system
