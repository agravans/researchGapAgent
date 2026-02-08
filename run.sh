#!/bin/bash

# Research Gap Finder - Start Script
# Starts both the FastAPI backend and React frontend

echo "🚀 Starting Research Gap Finder..."
echo ""

# Check if we're in the right directory
if [ ! -f "agent.py" ]; then
    echo "❌ Error: Please run this script from the sciSpace directory"
    exit 1
fi

# Function to cleanup on exit
cleanup() {
    echo ""
    echo "🛑 Shutting down..."
    kill $BACKEND_PID 2>/dev/null
    kill $FRONTEND_PID 2>/dev/null
    exit 0
}

trap cleanup SIGINT SIGTERM

# Kill existing processes on ports 8000 and 3000
echo "🔍 Checking for existing processes..."
EXISTING_8000=$(lsof -ti:8000 2>/dev/null)
EXISTING_3000=$(lsof -ti:3000 2>/dev/null)

if [ ! -z "$EXISTING_8000" ]; then
    echo "⚠️  Killing existing process on port 8000 (PID: $EXISTING_8000)"
    kill -9 $EXISTING_8000 2>/dev/null
    sleep 1
fi

if [ ! -z "$EXISTING_3000" ]; then
    echo "⚠️  Killing existing process on port 3000 (PID: $EXISTING_3000)"
    kill -9 $EXISTING_3000 2>/dev/null
    sleep 1
fi

# Check for virtual environment
if [ -d "venv" ]; then
    source venv/bin/activate
    echo "✅ Virtual environment activated"
else
    echo "⚠️  No virtual environment found. Creating one..."
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
fi

# Check for frontend dependencies
if [ ! -d "frontend/node_modules" ]; then
    echo "📦 Installing frontend dependencies..."
    cd frontend
    npm install
    cd ..
fi

# Create logs directory
mkdir -p logs

echo ""
echo "🔧 Starting Backend (FastAPI) on http://localhost:8000..."
cd backend
python api.py 2>&1 | tee ../logs/backend.log &
BACKEND_PID=$!
cd ..

# Wait for backend to start
sleep 3

echo "🎨 Starting Frontend (React) on http://localhost:3000..."
cd frontend
npm run dev &
FRONTEND_PID=$!
cd ..

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  🔬 Research Gap Finder is running!"
echo "═══════════════════════════════════════════════════════════"
echo ""
echo "  📱 Frontend:  http://localhost:3000"
echo "  🔌 Backend:   http://localhost:8000"
echo "  📚 API Docs:  http://localhost:8000/docs"
echo ""
echo "  Press Ctrl+C to stop all services"
echo "═══════════════════════════════════════════════════════════"
echo ""

# Wait for either process to exit
wait
