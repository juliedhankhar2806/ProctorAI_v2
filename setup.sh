#!/bin/bash
# setup.sh — run once to install everything
# Usage:  bash setup.sh

echo "=== ProctorAI Setup ==="

# System deps (Fedora)
echo "[1/3] Installing system packages..."
sudo dnf install -y python3 python3-pip python3-devel gcc cmake libGL mesa-libGL

# Virtual environment
echo "[2/3] Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Python packages
echo "[3/3] Installing Python packages..."
pip install --upgrade pip
pip install flask opencv-python mediapipe ultralytics numpy

echo ""
echo "✅ Setup complete!"
echo ""
echo "To run ProctorAI:"
echo "  source venv/bin/activate"
echo "  python run.py"
echo ""
echo "Or in VS Code: open this folder and press F5"
