#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODE="${1:-smoke}"

if [[ "$MODE" == "data" ]]; then
  bash scripts/download_data.sh "${2:-all}" "${3:-$ROOT/data}"
  exit 0
fi

if [[ "$MODE" == "setup" ]]; then
  bash scripts/setup.sh
  exit 0
fi

if [[ ! -x .venv/bin/python ]] || ! .venv/bin/python -c "import torch, clip, segment_anything, yaml" >/dev/null 2>&1; then
  bash scripts/setup.sh
fi
source .venv/bin/activate

case "$MODE" in
  smoke)
    python smoke_test.py --blocks 1
    ;;
  smoke-full)
    python smoke_test.py --blocks 4
    ;;
  train)
    python scripts/check_data.py --config configs/train_config.yaml
    python train.py --config configs/train_config.yaml
    ;;
  eval)
    python scripts/check_data.py --config configs/eval_config.yaml
    python eval.py --config configs/eval_config.yaml
    ;;
  test)
    python -m pytest -q
    ;;
  *)
    echo "Usage: bash scripts/run.sh {setup|data|smoke|smoke-full|train|eval|test}" >&2
    exit 2
    ;;
esac
