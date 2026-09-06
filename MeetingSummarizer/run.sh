#!/usr/bin/env bash
# Create the venv if needed, install pinned deps, launch the app.
# Linux/macOS counterpart of run.ps1 -- keep the two in step.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"

if [ ! -d venv ]; then
    echo "Creating venv with $PYTHON ($($PYTHON --version))..."
    "$PYTHON" -m venv venv
fi

venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements.txt

exec venv/bin/python app.py
