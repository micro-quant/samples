#!/bin/bash -eu
# Create pip dev env as .venv and install requirements.txt

python3 -m venv .venv
source .venv/bin/activate
#pip uninstall -y $(pip freeze) 
pip install pip-tools
pip-compile
pip install -r requirements.txt
