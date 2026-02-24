#!/bin/bash
set -e

VENV_DIR="vi_asr_venv"

echo "==================================="
echo "1. Creating Python virtual environment in $VENV_DIR..."
python3 -m venv $VENV_DIR

echo "2. Activating virtual environment..."
source $VENV_DIR/bin/activate

echo "3. Installing moonshine-voice and dependencies..."
pip install moonshine-voice sounddevice numpy

echo "==================================="
echo "Setup is complete!"
echo "Note: If you run into 'sounddevice' portaudio library missing error, try running:"
echo "sudo apt-get install libportaudio2"
echo ""
echo "To run the microphone transcription, use:"
echo "  source $VENV_DIR/bin/activate"
echo "  python run_vi_asr.py"
echo ""
echo "To transcribe a file, use:"
echo "  source $VENV_DIR/bin/activate"
echo "  python run_vi_asr.py --wav-file <path-to-wav>"
echo "==================================="
