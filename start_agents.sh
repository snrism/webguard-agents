#!/bin/bash
# Script to start all agent servers for A2A protocol

echo "Starting WebGuard Agent Servers..."
echo "=================================="

# Check for credentials
if [ -z "$GOOGLE_SERVICE_ACCOUNT_KEY" ]; then
    echo "WARNING: GOOGLE_SERVICE_ACCOUNT_KEY not set."
    echo "Agents will attempt to use Application Default Credentials (ADC)."
    echo "Make sure you've run: gcloud auth application-default login"
    echo ""
fi

# Start each agent server in the background
echo "Starting TextAgent on port 8001..."
python servers/text_agent_server.py &
TEXT_PID=$!

echo "Starting ImageAgent on port 8002..."
python servers/image_agent_server.py &
IMAGE_PID=$!

echo "Starting ReasonerAgent on port 8003..."
python servers/reasoner_agent_server.py &
REASONER_PID=$!

echo ""
echo "All agents started!"
echo "TextAgent:     http://localhost:8001"
echo "ImageAgent:    http://localhost:8002"
echo "ReasonerAgent: http://localhost:8003"
echo ""
echo "Press Ctrl+C to stop all servers"
echo "PIDs: Text=$TEXT_PID, Image=$IMAGE_PID, Reasoner=$REASONER_PID"

# Wait for all background processes
wait
