#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
EPOCHS=${EPOCHS:-20}
SEED=${SEED:-}

train() {
  local options=(--model "$1" --epochs "$EPOCHS")
  if [ -n "$SEED" ]; then
    options+=(--seed "$SEED" --save_path "results/$2_seed$SEED.pth")
  fi
  "$PYTHON" train.py "${options[@]}"
}

ann() { train mlp standard_mlp; }
dynamic_ann() { train branchy_mlp branchy_mlp; }
qsnn() { train quantized_snn_mlp quantized_snn_mlp; }
qdsnn() { train branchy_quantized_snn_mlp branchy_quantized_snn_mlp; }

case "${1:-all}" in
  ann | dynamic_ann | qsnn | qdsnn) "$1" ;;
  all) ann; dynamic_ann; qsnn; qdsnn ;;
  *) echo "usage: $0 [ann|dynamic_ann|qsnn|qdsnn|all]" >&2; exit 2 ;;
esac
