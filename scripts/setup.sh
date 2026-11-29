#!/usr/bin/env bash
# Instala dependências CPU-only do projeto.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}

if [ ! -d ".venv" ]; then
  echo "[setup] criando venv em .venv"
  "$PYTHON" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip wheel >/dev/null

echo "[setup] instalando torch/torchvision (CPU)"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo "[setup] instalando demais dependências"
pip install kagglehub scikit-learn pandas matplotlib pillow numpy

echo "[setup] pronto. Use: source .venv/bin/activate && python -m src.pipeline"
