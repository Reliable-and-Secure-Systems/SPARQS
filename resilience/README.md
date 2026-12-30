# Reliability, security, and cost evaluation

The evaluation has two steps. A campaign runs a network without a threat, with bit flips in its weights, and with attacked inputs, and stores the outputs of every image in `cache/`. The analysis scripts calculate all metrics from these files. The exit thresholds of the QDSNN can therefore be changed without running the network again.

```bash
bash resilience/run_campaigns.sh          # all networks, or for example: lenet alexnet
bash resilience/run_analysis.sh           # writes to resilience/analysis/
```

All commands are started in the root folder of the repository, after the networks have been trained. With all training seeds, the campaigns took about 27 hours for the MLP and 4 hours for LeNet-5 (mostly on a CPU), and 5 hours for AlexNet and 1 hour for MobileNetV1 on a GPU.

A single campaign is started with:

```bash
python resilience/campaign.py --arch lenet --variant qdsnn
python MobileNetV1/run_campaign.py --variant qdsnn
```

`--variant` is `ann`, `ann_int8`, `qsnn`, or `qdsnn`. `--smoke` runs a short test with 40 images. An interrupted run of `campaign.py` continues where it stopped.

## Scripts and results

| Result | Script |
|---|---|
| Table 1, spiking networks, and the delay of the exit controller | `efficiency.py` |
| Table 1, ANN, dynamic ANN, and INT8 ANN | `ann_cost.py` |
| Table 1, accuracy in fixed point | `lava_loihi_sim/sparq/run_lava.py` |
| Table 2, fault exposure | `exposure.py` |
| Tables 3, 4, and 6, accuracy and degradation under faults and attacks | `analyze.py` |
| Table 5, routing under faults against a fixed exit | `adaptation.py` |
| Table 7, sweep and selection of the exit thresholds | `select_design_point.py` |
| Table 8, confidence of wrong predictions | `confidence_calibration.py` |
| learned policy against a grid search | `rl_vs_grid.py` |
| networks with disabled exits | `exit_ablation.py` |
| weights of the metric and pairing of the levels | `sensitivity.py` |
| LeNet-5 exits with both reset mechanisms | `reset_check.py` |

`topology_profile.py` and `alexnet_pool_probe.py` measure the layer sizes and fan-outs of AlexNet and MobileNetV1 for the cost model.

## Threats

- **Faults:** random bit flips in the stored weights. The bit error rate gives the share of flipped bits, with 32 bits per FP32 weight and 8 bits per INT8 weight. Each rate is repeated with 10 fault patterns.
- **Attacks:** a share ρ of the pixels is set to the minimum or maximum value. A random search keeps the most harmful of 16 candidates per image and is repeated with 5 seeds (1 for the additional training seeds of the MLP). The attacks aim at a wrong prediction, a high energy, or a wrong early exit.

`protocol/grids.json` holds the bit error rates and pixel budgets, and `protocol/subsets` the evaluation images. The fault rate and the pixel budget of the same position form a severity level.

## Metric

Each threat is rated by six terms between 0 (no effect) and 100:

| Term | Meaning | Weight for faults | Weight for attacks |
|---|---|---|---|
| D_A | changed predictions | 0.40 | 0.35 |
| D_M | loss of confidence | 0.20 | 0.15 |
| I_E | additional energy | 0.05 | 0.20 |
| I_L | additional latency | 0.05 | 0.15 |
| U | changed exits | 0.10 | 0.05 |
| H | wrong predictions at an earlier exit | 0.20 | 0.10 |

The weighted sums are the reliability degradation R and the security degradation S, where S uses the most harmful attack. They are combined into the Spiking Resilience Score, SRS = √((100 − R)(100 − S)). The figure of merit Φ compares a network with the QSNN in accuracy, SRS, energy, and latency with the weights 0.4, 0.3, 0.15, and 0.15.

## Cost model

- **Spiking networks (Loihi 2):** energy = synaptic operations × 8 pJ + neurons × ticks × 30 pJ, with 10 µs per tick. The number of ticks is the number of input timesteps plus the depth of the network. The QDSNN stops when an exit is confident enough, and all layers are counted until then.
- **ANNs (A100):** energy = MACs × 4.6 pJ + bytes × 80 pJ. The latency follows from 312 TFLOP/s and 1555 GB/s.
- **INT8 ANNs (edge accelerator):** 0.23 pJ per MAC, 1.25 pJ per byte in SRAM, and 160 pJ per byte in DRAM.

All energy and latency values are model-based estimates.
