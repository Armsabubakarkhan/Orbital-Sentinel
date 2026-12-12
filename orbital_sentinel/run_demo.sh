#!/usr/bin/env bash
# Orbital Sentinel launcher for Linux / macOS. Needs Python 3.9 to 3.12.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
else
  . .venv/bin/activate
fi
python main.py --selfcheck || true
read -p "Press Enter to launch the application... " _
python main.py "$@"
