#!/bin/bash
set -e

VENV_DIR="vi_asr_venv"

echo "==================================="
echo "1. Activating virtual environment $VENV_DIR..."
source $VENV_DIR/bin/activate

echo "2. Installing PyTorch, Transformers and related libraries..."
# Install latest transformers which supports Moonshine
pip install torch transformers scipy sounddevice numpy

echo "==================================="
echo "Setup complete! We just added HuggingFace dependencies to your existing environment."
echo ""
echo "To transcribe from your Microphone (records 10s by default):"
echo "  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python run_vi_asr_hf.py --record-seconds 10"
echo ""
echo "To transcribe a file:"
echo "  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python run_vi_asr_hf.py --wav-file <path-to-wav>"
echo "==================================="
