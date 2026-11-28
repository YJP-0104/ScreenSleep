#!/usr/bin/env bash
# One-click setup for Mac/Linux: creates a virtual environment and installs everything.
# Run from the repo folder:  bash setup_mac_linux.sh
set -e

echo "Creating virtual environment in .venv ..."
python3 -m venv .venv

echo "Installing libraries from requirements.txt ..."
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo
echo "Done! Next time, activate the environment with:"
echo "    source .venv/bin/activate"
echo "Then start Jupyter with:"
echo "    jupyter lab"
