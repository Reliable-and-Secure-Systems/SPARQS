#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}

export_network() {
  for variant in qsnn qdsnn; do
    "$PYTHON" lava_loihi_sim/sparq/export.py --arch "$1" --variant "$variant"
  done
}

campaign() {
  if [ "$1" = mnist_mobilenetv1 ]; then
    "$PYTHON" MobileNetV1/run_campaign.py "${@:2}"
  else
    "$PYTHON" resilience/campaign.py --arch "$@"
  fi
}

all_variants() {
  for variant in ann ann_int8 qsnn qdsnn; do
    campaign "$1" --variant "$variant" "${@:2}"
  done
}

higher_ber() {
  for variant in $2; do
    campaign "$1" --variant "$variant" --parts faults "${@:3}"
  done
}

mlp() {
  export_network mlp
  all_variants mlp
  campaign mlp --variant qdsnn --split val --per-class 50 --realisations 5 --attack-seeds 1
  for seed in 1 2; do
    all_variants mlp --seed "$seed" --attack-seeds 1
    campaign mlp --variant qdsnn --seed "$seed" --split val --per-class 50 --parts clean
  done
}

lenet() {
  export_network lenet
  for seed in 0 1 2; do
    all_variants lenet --seed "$seed"
    higher_ber lenet "ann_int8 qsnn" --seed "$seed" --tag hiber --bers 1e-2 3e-2 1e-1
    higher_ber lenet "ann_int8 qsnn" --seed "$seed" --tag hiber2 --bers 5e-3 7e-3
  done
  campaign lenet --variant qdsnn --split val --per-class 50 --realisations 5 --attack-seeds 2
  for seed in 1 2; do
    campaign lenet --variant qdsnn --seed "$seed" --split val --per-class 50 --parts clean
  done
}

alexnet() {
  "$PYTHON" resilience/alexnet_pool_probe.py
  "$PYTHON" resilience/topology_profile.py --arch alexnet
  all_variants alexnet
  higher_ber alexnet "ann_int8 qsnn qdsnn" --tag hiber --bers 3e-3 1e-2 3e-2
  higher_ber alexnet "ann_int8 qsnn qdsnn" --tag hiber2 --bers 2e-3 5e-3
  campaign alexnet --variant qdsnn --split val --parts clean
}

mnist_mobilenetv1() {
  "$PYTHON" resilience/topology_profile.py --arch mnist_mobilenetv1
  for seed in 0 1 2; do
    all_variants mnist_mobilenetv1 --seed "$seed"
    higher_ber mnist_mobilenetv1 "ann_int8 qsnn qdsnn" --seed "$seed" --tag hiber --bers 6e-3 1e-2 3e-2
  done
  campaign mnist_mobilenetv1 --variant qdsnn --split val --realisations 5 --attack-seeds 3
  for seed in 1 2; do
    campaign mnist_mobilenetv1 --variant qdsnn --seed "$seed" --split val --parts clean
  done
}

if [ "$#" -eq 0 ]; then
  set -- mlp lenet alexnet mnist_mobilenetv1
fi
for arch in "$@"; do
  case "$arch" in
    mlp | lenet | alexnet | mnist_mobilenetv1) "$arch" ;;
    *) echo "usage: $0 [mlp|lenet|alexnet|mnist_mobilenetv1 ...]" >&2; exit 2 ;;
  esac
done
