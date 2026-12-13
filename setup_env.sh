#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install -r requirements.txt
python3 -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))'
python3 -m pip freeze > environment-installed.txt
