#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
ANN_EPOCHS=${ANN_EPOCHS:-50}
SNN_EPOCHS=${SNN_EPOCHS:-20}
SNN_BATCH_SIZE=${SNN_BATCH_SIZE:-64}

ann() {
  "$PYTHON" train.py --model standard_alexnet --epochs "$ANN_EPOCHS"
  "$PYTHON" train_matched_static.py --epochs "$ANN_EPOCHS"
}

dynamic_ann() { "$PYTHON" train.py --model branchy_alexnet --epochs "$ANN_EPOCHS"; }

qsnn() {
  "$PYTHON" train_quantized_snn_alexnet.py --epochs "$SNN_EPOCHS" --batch_size "$SNN_BATCH_SIZE"
  "$PYTHON" repair_checkpoint.py --model qsnn
}

qdsnn() {
  "$PYTHON" train.py --model branchy_quantized_snn --epochs "$SNN_EPOCHS" --batch_size "$SNN_BATCH_SIZE"
  "$PYTHON" repair_checkpoint.py --model qdsnn
}

case "${1:-all}" in
  ann | dynamic_ann | qsnn | qdsnn) "$1" ;;
  all) ann; dynamic_ann; qsnn; qdsnn ;;
  *) echo "usage: $0 [ann|dynamic_ann|qsnn|qdsnn|all]" >&2; exit 2 ;;
esac
