#!/bin/bash
# Aurora Backend Startup Script

echo "🌟 Starting Aurora Health Companion Backend..."

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.10+"
    exit 1
fi

# Create virtual environment if needed
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -r requirements.txt -q

# Copy env if needed
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "⚠️  Created .env from template. Please set your GEMINI_API_KEY in backend/.env"
fi

# Start server
echo "🚀 Aurora backend running at http://localhost:8000"
echo "📖 API docs at http://localhost:8000/docs"
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
