#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN=python3.11
  elif command -v python3.10 >/dev/null 2>&1; then
    PYTHON_BIN=python3.10
  else
    PYTHON_BIN=python3
  fi
fi
if [[ ! -d .venv ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
source .venv/bin/activate
if ! python -m pip install -r requirements.txt; then
  echo "Dependency installation failed. Check access to PyPI and github.com, then rerun this script." >&2
  exit 1
fi
python -c "from models.sam_block import download_sam_checkpoint; download_sam_checkpoint('checkpoints/sam_vit_b_01ec64.pth')"
echo "Setup complete. Activate with: source .venv/bin/activate"
