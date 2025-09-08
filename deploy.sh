#!/bin/bash

# ChurnGuard AI - Production Deployment Script
# This script deploys the ChurnGuard AI application to production

set -e  # Exit on any error

echo "🚀 ChurnGuard AI - Production Deployment"
echo "======================================"

# Configuration
APP_NAME="churnguard-ai"
PORT=${PORT:-8000}
HOST=${HOST:-0.0.0.0}
WORKERS=${WORKERS:-4}

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if running as root
if [ "$EUID" -eq 0 ]; then
    print_warning "Running as root. Consider using a non-root user for production."
fi

# Check system requirements
print_status "Checking system requirements..."

# Check Python version
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
    print_status "Python version: $PYTHON_VERSION"
else
    print_error "Python 3 is not installed. Please install Python 3.8+"
    exit 1
fi

# Check Docker (if using Docker deployment)
if command -v docker &> /dev/null; then
    DOCKER_VERSION=$(docker --version | cut -d' ' -f3 | cut -d',' -f1)
    print_status "Docker version: $DOCKER_VERSION"
else
    print_warning "Docker not found. Will use direct Python deployment."
fi

# Create production directory structure
print_status "Creating production directory structure..."
mkdir -p /opt/$APP_NAME/{dags,logs,models,reports}
mkdir -p /opt/$APP_NAME/dags/{data,models,reports}
mkdir -p /opt/$APP_NAME/dags/data/{raw,processed}
mkdir -p /opt/$APP_NAME/dags/models/{deployed}
mkdir -p /opt/$APP_NAME/dags/reports/{eda_plots}

# Copy application files
print_status "Copying application files..."
cp -r . /opt/$APP_NAME/
cd /opt/$APP_NAME

# Set proper permissions
print_status "Setting proper permissions..."
chown -R www-data:www-data /opt/$APP_NAME 2>/dev/null || chown -R $USER:$USER /opt/$APP_NAME
chmod -R 755 /opt/$APP_NAME

# Create virtual environment
print_status "Creating virtual environment..."
python3 -m venv /opt/$APP_NAME/venv
source /opt/$APP_NAME/venv/bin/activate

# Install dependencies
print_status "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Run data pipeline
print_status "Running data pipeline..."
python src/clean_data.py
python src/preprocess.py
python src/train.py
python src/evaluate.py
python src/monitor.py

# Create systemd service file
print_status "Creating systemd service..."
cat > /etc/systemd/system/$APP_NAME.service << EOF
[Unit]
Description=ChurnGuard AI FastAPI Application
After=network.target

[Service]
Type=exec
User=www-data
Group=www-data
WorkingDirectory=/opt/$APP_NAME
Environment=PATH=/opt/$APP_NAME/venv/bin
ExecStart=/opt/$APP_NAME/venv/bin/uvicorn app:app --host $HOST --port $PORT --workers $WORKERS
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Reload systemd and enable service
print_status "Enabling and starting service..."
systemctl daemon-reload
systemctl enable $APP_NAME
systemctl start $APP_NAME

# Check service status
sleep 5
if systemctl is-active --quiet $APP_NAME; then
    print_status "Service started successfully!"
    print_status "Application is running on http://$HOST:$PORT"
    print_status "API documentation available at http://$HOST:$PORT/docs"
else
    print_error "Service failed to start. Check logs with: journalctl -u $APP_NAME -f"
    exit 1
fi

# Create nginx configuration (optional)
print_status "Creating nginx configuration..."
cat > /etc/nginx/sites-available/$APP_NAME << EOF
server {
    listen 80;
    server_name _;

    location / {
        proxy_pass http://127.0.0.1:$PORT;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
    }
}
EOF

# Enable nginx site (if nginx is installed)
if command -v nginx &> /dev/null; then
    ln -sf /etc/nginx/sites-available/$APP_NAME /etc/nginx/sites-enabled/
    nginx -t && systemctl reload nginx
    print_status "Nginx configuration created and reloaded"
fi

# Create monitoring script
print_status "Creating monitoring script..."
cat > /opt/$APP_NAME/monitor.sh << 'EOF'
#!/bin/bash
# Health check script
curl -f http://localhost:8000/health > /dev/null 2>&1
if [ $? -eq 0 ]; then
    echo "$(date): Service is healthy"
else
    echo "$(date): Service is unhealthy, restarting..."
    systemctl restart churnguard-ai
fi
EOF

chmod +x /opt/$APP_NAME/monitor.sh

# Add to crontab for monitoring
(crontab -l 2>/dev/null; echo "*/5 * * * * /opt/$APP_NAME/monitor.sh >> /opt/$APP_NAME/logs/monitor.log") | crontab -

print_status "Deployment completed successfully!"
echo ""
echo "📋 Deployment Summary:"
echo "======================"
echo "Application: $APP_NAME"
echo "Port: $PORT"
echo "Host: $HOST"
echo "Workers: $WORKERS"
echo "Service: systemctl status $APP_NAME"
echo "Logs: journalctl -u $APP_NAME -f"
echo "API: http://$HOST:$PORT"
echo "Docs: http://$HOST:$PORT/docs"
echo ""
echo "🔧 Management Commands:"
echo "======================"
echo "Start:   systemctl start $APP_NAME"
echo "Stop:    systemctl stop $APP_NAME"
echo "Restart: systemctl restart $APP_NAME"
echo "Status:  systemctl status $APP_NAME"
echo "Logs:    journalctl -u $APP_NAME -f"
echo ""
echo "✅ Deployment successful! Your ChurnGuard AI is now running in production."
