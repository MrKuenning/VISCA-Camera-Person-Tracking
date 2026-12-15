#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -x "venv/bin/python" ]; then
    echo "[ERROR] Virtual environment not found."
    echo "Please run ./install.sh first to set up the required libraries."
    exit 1
fi

exec "venv/bin/python" src/app.py
