#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
EPOCHS=${EPOCHS:-20}
SEED=${SEED:-}

train() {
  local options=(--model "$1" --epochs "$EPOCHS")
  if [ -n "$SEED" ]; then
    options+=(--seed "$SEED" --output_model "results/$2_seed$SEED.pth")
  fi
  "$PYTHON" train.py "${options[@]}" "${@:3}"
}

ann() { train standard_lenet standard_lenet; }
dynamic_ann() { train branchy_lenet branchy_lenet; }
qsnn() { train quantized_snn_lenet quantized_snn_lenet_delay_valsel_int8; }
qdsnn() { train branchy_quantized_snn branchy_quantized_snn_delay_hr_int8; }
controls() {
  train quantized_snn_lenet_no_delay quantized_snn_lenet_int8 --time_steps 4
  train branchy_quantized_snn_subtract branchy_quantized_snn_delay_int8
}

case "${1:-all}" in
  ann | dynamic_ann | qsnn | qdsnn | controls) "$1" ;;
  all) ann; dynamic_ann; qsnn; qdsnn; controls ;;
  *) echo "usage: $0 [ann|dynamic_ann|qsnn|qdsnn|controls|all]" >&2; exit 2 ;;
esac
