#!/usr/bin/env bash
# Linux / macOS Terminal: ./run.sh   (macOS: double-click run.command in Finder instead).
# First time only: right-click > Open if macOS warns about an unidentified developer.
set -e
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null; then echo "Python 3 not found - install it from python.org"; read -r -p "Press Enter to close"; exit 1; fi
# LightGBM / XGBoost need libomp on macOS
if command -v brew >/dev/null && ! brew list libomp >/dev/null 2>&1; then brew install libomp || true; fi
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m src.pipeline --fast
streamlit run frontend/dashboard.py
