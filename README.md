# SPARQS: Joint Efficiency, Reliability, and Security Optimization of Spiking Early-Exit Quantized Neural Networks

SPARQS combines spiking neurons, INT8 quantization, and early exits in one network, the Quantized Dynamic Spiking Neural Network (QDSNN). Easy inputs leave the network at an early exit. The confidence thresholds of the exits are learned with Q-learning.

The framework evaluates accuracy, energy, latency, reliability under bit flips in the weight memory, and security under attacks on the input. It compares five variants of each network:

| Variant | Neurons | Weights | Early exits |
|---|---|---|---|
| ANN | ReLU | FP32 | no |
| Dynamic ANN | ReLU | FP32 | yes |
| INT8 ANN | ReLU | INT8 | no |
| QSNN | spiking | INT8 | no |
| QDSNN | spiking | INT8 | yes |

The networks are an 8-layer MLP, LeNet-5, and MobileNetV1 on MNIST and AlexNet on CIFAR-10.

## Results

All variants are evaluated on the same 1,000 test images per dataset. Energy and latency are model-based estimates, not hardware measurements: Intel Loihi 2 for the spiking networks and an NVIDIA A100 for the other ones. Two energy values stand for an edge accelerator with the weights in SRAM / DRAM.

| Network | Variant | Accuracy (%) | Operations (M) | Latency (µs) | Power (W) | Energy (µJ) |
|---|---|---|---|---|---|---|
| **8-layer MLP** | ANN | 98.80 | 32.22 | 83 | 126.2 | 10,474 |
| | Dynamic ANN | 99.18 † | 14.94 | 39 | 126.2 | 4,858 |
| | INT8 ANN | 98.80 | 32.22 | – | – | 47.7 / 5,163 |
| | QSNN (T=4) | 99.10 | 6.51 | 120 | 0.48 | 57.9 |
| | **QDSNN (T=4)** | 98.50 | **1.83** | **49** | **0.35** | **17.0** |
| **LeNet-5** | ANN | 99.80 | 0.417 | 0.18 | 134.9 | 24.6 |
| | Dynamic ANN | 99.46 † | 0.257 | 0.08 | 139.7 | 10.8 |
| | INT8 ANN | 99.80 | 0.417 | – | – | 0.18 / 9.9 |
| | QSNN (T=16) | 99.30 | 3.10 | 210 | 0.14 | 28.9 |
| | **QDSNN (T=16)** | 98.70 | **2.64** | **145** | 0.16 | **23.9** |
| **AlexNet** | ANN | 88.90 | 200.52 | 93 | 134.3 | 12,481 |
| | INT8 ANN | 89.00 | 200.52 | – | – | 91.3 / 5,782 |
| | ANN (small classifier) | 89.50 | 172.17 | – | – | 49.3 / 1,240 |
| | Dynamic ANN | 89.90 | 91.28 | – | – | 24.1 / 383 |
| | QSNN (T=32) | 69.40 | 487.4 | 400 | 10.3 | 4,115 |
| | **QDSNN (T=32)** | 67.50 | **394.7** | **317** | 10.5 | **3,329** |
| **MobileNetV1** | ANN | 99.60 | 11.67 | 8.8 | 130.5 | 1,150 |
| | Dynamic ANN | 99.50 | 4.21 | 0.81 | 148.3 | 120 |
| | INT8 ANN | 99.60 | 11.67 | – | – | 7.0 / 514 |
| | QSNN (T=4) | 99.30 | 4.52 | 320 | 0.50 | 158.6 |
| | **QDSNN (T=4)** | 98.90 | **1.01** | **129** | **0.44** | **57.5** |

† full test set

- The early exits reduce the energy of the spiking networks by 3.4× on the MLP, 2.8× on MobileNetV1, and 1.2× on LeNet-5 and AlexNet. Over the training seeds, the energy decreases by up to 3.5× and the latency by up to 2.8×.
- The estimate includes the layers that keep running until the network is halted. The saving needs a fast exit controller: one additional tick reduces it to 2.1× on the MLP, 2.3× on MobileNetV1, and 1.1× on LeNet-5.
- Compared with the INT8 ANN, the QDSNN needs less energy on all networks except LeNet-5 if the weights are fetched from DRAM. If all weights fit on the chip, only the MLP keeps this advantage.

The table below shows the degradation by bit flips (R) and by the most harmful attack (S) at severity level 3, the Spiking Resilience Score (SRS), and the figure of merit Φ, which also includes accuracy, energy, and latency and is relative to the QSNN.

| Network | Variant | R ↓ | S ↓ | SRS ↑ | Φ ↑ |
|---|---|---|---|---|---|
| **8-layer MLP** | ANN | 44.95 | 1.32 | 73.70 | – |
| | INT8 ANN | 1.99 | 1.32 | **98.35** | – |
| | QSNN | 5.43 | 2.66 | 95.95 | 1.000 |
| | QDSNN | 17.12 | 6.70 | 87.94 | **1.337** |
| **LeNet-5** | ANN | 36.70 | 4.88 | 77.60 | – |
| | INT8 ANN | 0.68 | 4.58 | **97.36** | – |
| | QSNN | 2.62 | 8.33 | 94.48 | 1.000 |
| | QDSNN | 7.42 | 14.11 | 89.17 | **1.066** |
| **AlexNet** | ANN | 45.20 | 28.36 | 62.66 | – |
| | INT8 ANN | 0.96 | 28.00 | 84.44 | – |
| | QSNN | 2.80 | 11.10 | **92.96** | 1.000 |
| | QDSNN | 3.08 | 13.55 | 91.53 | **1.052** |
| **MobileNetV1** | ANN | 44.95 | 4.72 | 72.42 | – |
| | INT8 ANN | 6.45 | 5.11 | **94.22** | – |
| | QSNN | 1.02 | 13.20 | 92.69 | 1.000 |
| | QDSNN | 2.81 | 20.92 | 87.67 | **1.310** |

- Quantization avoids the collapse that bit flips cause in the FP32 networks.
- The QDSNN gives up part of the resilience of the QSNN and is ahead of it when efficiency is included (Φ > 1).
- On average, an inference of the QDSNN uses only 8% (MobileNetV1) to 63% (AlexNet) of the stored weight bits.

## Repository structure

```
5-layer-MLP/      8-layer MLP on MNIST: models and training
LeNet-Clean/      LeNet-5 on MNIST: models and training
AlexNet/          AlexNet on CIFAR-10: models and training
MobileNetV1/      MobileNetV1 on MNIST: models, training, and campaign
resilience/       fault and attack campaigns, cost model, resilience metric, analysis
lava_loihi_sim/   fixed-point simulation of the MLP and LeNet-5 with Lava
protocol/         evaluation images, threat levels, and confidence intervals
```

Every folder except `protocol/` has its own README. Datasets, checkpoints, and results are not part of the repository.

## Installation

```bash
git clone https://github.com/Reliable-and-Secure-Systems/SPARQS.git
cd SPARQS
pip install -r requirements.txt
```

The code needs Python 3.10 or newer. The results were produced with PyTorch 2.13, torchvision 0.28, and snnTorch 1.0. The Lava simulation needs a separate environment, see [lava_loihi_sim](lava_loihi_sim/README.md).

## Reproducing the results

Training downloads MNIST and CIFAR-10 on the first run. Start with the MLP, because MobileNetV1 reads the MNIST files of its folder.

```bash
bash 5-layer-MLP/run_training.sh
bash LeNet-Clean/run_training.sh
bash AlexNet/run_training.sh
bash MobileNetV1/run_training.sh
```

The MLP, LeNet-5, and MobileNetV1 are trained with three seeds. Repeat their scripts with `SEED=1` and `SEED=2`, for example `SEED=1 bash LeNet-Clean/run_training.sh`. AlexNet is trained once. Most of the reported LeNet-5 and AlexNet networks of the first seed were trained without a fixed random seed, so a new training gives slightly different numbers.

```bash
bash resilience/run_campaigns.sh
bash resilience/run_analysis.sh
```

The first script runs every network with and without faults and attacks and stores the outputs of every image. The second one calculates all results from these files. [resilience](resilience/README.md) lists which script belongs to which table of the paper.

## Authors

- **Harshvardhan Sharma** - Brandenburg Technical University, Cottbus, Germany
- **Mahdi Taheri** - Brandenburg Technical University & Tallinn University of Technology

## Acknowledgements

This work was supported by:
- Estonian Research Council grant PUT PRG1467 "CRASHLESS"
- EU Grant Project 101160182 "TAICHIP"
- Deutsche Forschungsgemeinschaft (DFG) - Project-ID "458578717"

## License

This project is released for academic and research purposes.

## Citation

If you use SPARQS in your research, experiments, publications, or derivative work, please cite our paper:

```bibtex
@article{taheri2026sparqs,
  title   = {SPARQS: Joint Efficiency, Reliability, and Security Optimization of Spiking Early-Exit Quantized Neural Networks},
  author  = {Taheri, Mahdi and Sharma, Harshvardhan and Herglotz, Christian and Jenihhin, Maksim},
  journal = {Journal of Systems Architecture},
  note    = {Special Issue on the Architecture of Computing Systems (ARCS 2026)},
  year    = {2026}
}
```

## References

- P. Patne, M. Taheri, A. Mahani, M. Jenihhin, R. Mahani, and C. Herglotz, "SPARQ: Spiking Early-Exit Neural Networks for Energy-Efficient Edge AI", ARCS 2026, [arXiv:2603.14380](https://arxiv.org/abs/2603.14380). SPARQS extends the networks and the exit policy from this conference paper.
- [snnTorch](https://github.com/jeshraghian/snntorch)
- [Lava](https://github.com/lava-nc/lava)
- M. Horowitz, "Computing's energy problem (and what we can do about it)", ISSCC 2014.
