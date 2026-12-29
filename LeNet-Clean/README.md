# LeNet-5 on MNIST

The network has two convolutional and three fully connected layers. The dynamic variants have an early exit after each convolutional layer.

## Training

```bash
bash run_training.sh          # all networks
bash run_training.sh qdsnn    # one of: ann, dynamic_ann, qsnn, qdsnn, controls
SEED=1 bash run_training.sh   # another training seed
```

| `train.py --model` | Network | Checkpoint in `results/` |
|---|---|---|
| `standard_lenet` | ANN | `standard_lenet.pth` |
| `branchy_lenet` | dynamic ANN | `branchy_lenet.pth` |
| `quantized_snn_lenet` | QSNN | `quantized_snn_lenet_delay_valsel_int8.pth` |
| `branchy_quantized_snn` | QDSNN and exit policy | `branchy_quantized_snn_delay_hr_int8.pth`, `branchy_quantized_snn_delay_hr_int8_agent.pkl` |
| `quantized_snn_lenet_no_delay` | control: QSNN without the pipeline delay | `quantized_snn_lenet_int8.pth` |
| `branchy_quantized_snn_subtract` | control: QDSNN with reset by subtraction | `branchy_quantized_snn_delay_int8.pth` |

`SEED=1` adds `_seed1` to these names.

The spiking networks use Poisson-encoded images and 16 timesteps. On neuromorphic hardware, a layer receives the spikes of the previous layer one tick later. The QSNN and the QDSNN are trained with this delay (`forward_pipeline`). The QDSNN is also trained with the hard reset of the target hardware, because its exits are sensitive to the reset. The control without the delay is trained with 4 timesteps.

MinMax observers record the value ranges during training, and the network is converted to INT8 when a checkpoint is saved. The LIF neurons and the exit classifiers stay in floating point.

The accuracy, energy, and resilience are evaluated in [resilience](../resilience/README.md), the effect of the delay in [lava_loihi_sim](../lava_loihi_sim/README.md).
