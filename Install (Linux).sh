#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo " VISCA Speaker Tracking - Environment Setup"
echo "============================================"
echo

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "[ERROR] Python 3.10+ was not found in PATH."
    exit 1
fi

if [ ! -x "venv/bin/python" ]; then
    echo "Creating virtual environment in \"venv\"..."
    "$PYTHON_BIN" -m venv venv
else
    echo "Virtual environment \"venv\" already exists."
fi

echo
echo "Upgrading pip..."
"venv/bin/python" -m pip install --upgrade pip

echo
echo "Installing required packages from requirements.txt..."
"venv/bin/python" -m pip install -r requirements.txt

echo
echo "============================================"
echo " Setup complete! Run ./run.sh to start."
echo "============================================"
