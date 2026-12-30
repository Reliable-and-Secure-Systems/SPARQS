#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
SEED=${SEED:-0}

ann() {
  "$PYTHON" train.py --act relu --stage backbone --seed "$SEED"
  "$PYTHON" train.py --act relu --stage exits --seed "$SEED"
}

snn() {
  "$PYTHON" train.py --act qcfs --stage backbone --seed "$SEED"
  "$PYTHON" train.py --act qcfs --stage exits --seed "$SEED"
  "$PYTHON" finetune_snn.py --seed "$SEED"
  "$PYTHON" evaluate.py --split val --seed "$SEED"
  "$PYTHON" rl_policy.py --T 4 --seed "$SEED"
}

case "${1:-all}" in
  ann | snn) "$1" ;;
  all) ann; snn ;;
  *) echo "usage: $0 [ann|snn|all]" >&2; exit 2 ;;
esac
