#!/bin/bash -eu
# Create pip dev env as .venv, regenerate requirements.txt from requirements.in, and install it

python3 -m venv .venv
source .venv/bin/activate
#pip uninstall -y $(pip freeze) 
pip install pip-tools
pip-compile
pip install -r requirements.txt
