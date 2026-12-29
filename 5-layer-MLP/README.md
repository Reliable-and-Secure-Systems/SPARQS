# 8-layer MLP on MNIST

The network has hidden layers with 4096, 2048, 1024, 512, 256, 4096, and 4096 neurons. The dynamic variants have two early exits, after the first and the third layer.

## Training

```bash
bash run_training.sh          # all networks
bash run_training.sh qdsnn    # one of: ann, dynamic_ann, qsnn, qdsnn
SEED=1 bash run_training.sh   # another training seed
```

| `train.py --model` | Network | Checkpoint in `results/` |
|---|---|---|
| `mlp` | ANN | `standard_mlp.pth` |
| `branchy_mlp` | dynamic ANN | `branchy_mlp.pth` |
| `quantized_snn_mlp` | QSNN | `quantized_snn_mlp.pth` |
| `branchy_quantized_snn_mlp` | QDSNN and exit policy | `branchy_quantized_snn_mlp.pth`, `branchy_quantized_snn_mlp_agent.pkl` |

`SEED=1` adds `_seed1` to these names. The default seed is 42 and gives the networks that the paper calls seed 0.

All networks are trained with Adam, a cosine schedule, and mixup, and the checkpoint with the best validation accuracy is kept. The spiking networks use Poisson-encoded images and 4 timesteps. MinMax observers record the value ranges during training, and the network is converted to INT8 when a checkpoint is saved. The LIF neurons and the exit classifiers stay in floating point.

The accuracy, energy, and resilience are evaluated in [resilience](../resilience/README.md).
