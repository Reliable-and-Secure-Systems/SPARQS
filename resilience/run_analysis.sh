#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
OUT=resilience/analysis

if [ "$#" -eq 0 ]; then
  set -- mlp lenet alexnet mnist_mobilenetv1
fi
for arch in "$@"; do
  seeds="0 1 2"
  if [ "$arch" = alexnet ]; then
    seeds=0
  fi
  for seed in $seeds; do
    "$PYTHON" resilience/analyze.py --arch "$arch" --seed "$seed" --json-out "$OUT/${arch}_seed$seed.json"
    "$PYTHON" resilience/analyze.py --arch "$arch" --seed "$seed" --variants qdsnn --thresholds 1.01 1.01 \
      --json-out "$OUT/${arch}_seed${seed}_exits_off.json"
    "$PYTHON" resilience/adaptation.py --arch "$arch" --seed "$seed"
    "$PYTHON" resilience/confidence_calibration.py --arch "$arch" --seed "$seed"
  done
  if [ "$arch" = alexnet ]; then
    "$PYTHON" resilience/efficiency.py --archs alexnet --thresholds 0.5 0.5 --json-out "$OUT/efficiency_alexnet_0.5_0.5.json"
    "$PYTHON" resilience/efficiency.py --archs alexnet --thresholds 0.2 0.4 --json-out "$OUT/efficiency_alexnet_0.2_0.4.json"
  else
    "$PYTHON" resilience/select_design_point.py --arch "$arch"
  fi
  "$PYTHON" resilience/ann_cost.py --arch "$arch"
done

for script in efficiency exposure rl_vs_grid exit_ablation sensitivity; do
  "$PYTHON" "resilience/$script.py"
done
