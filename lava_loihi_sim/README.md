# Fixed-point simulation with Lava

These scripts run the spiking MLP and LeNet-5 in the fixed-point arithmetic of Intel Loihi 2. They use the Lava simulator and need no neuromorphic hardware.

| File in `sparq/` | Purpose |
|---|---|
| `export.py` | stores the INT8 weights, the input spikes, and the PyTorch predictions of the 1,000 test images |
| `run_lava.py` | simulates an exported network and compares its predictions with PyTorch |
| `delay_control.py` | tests networks trained without the pipeline delay |
| `fixed_point.py`, `winlif.py` | number formats and the neuron model of the simulation |

`export.py` also creates the layer sizes and fan-outs for the cost model in [resilience](../resilience/README.md).

## Environment

`run_lava.py` needs a separate environment with Python 3.10:

```bash
pip install lava-nc==0.10.0 numpy==1.26.4
```

The other scripts run in the main environment. All commands are started in the root folder of the repository.

## Accuracy in fixed point

```bash
python lava_loihi_sim/sparq/export.py --arch lenet --variant qdsnn
python lava_loihi_sim/sparq/run_lava.py lava_loihi_sim/exports/lenet_qdsnn_delay_hr_T16.npz
```

`--arch` is `mlp` or `lenet`, `--variant` is `qsnn` or `qdsnn`. The result is stored next to the export. An interrupted simulation continues where it stopped, and `--shard 0 --nshards 4` splits the images over four runs. On Windows, only one simulation should run at a time.

| Network | Accuracy (%) | Same prediction as PyTorch (%) |
|---|---|---|
| MLP, QSNN | 98.8 | 99.6 |
| MLP, QDSNN | 98.4 | 99.2 |
| LeNet-5, QSNN | 99.3 | 99.9 |
| LeNet-5, QDSNN | 99.0 | 99.7 |

- Convolutions and average pooling become weight matrices.
- The weights are rounded to even values, which matches the precision of signed weights on the chip.
- Every layer adds a delay of one tick. The bias of a layer acts only on the ticks on which its input arrives. `--bias-every-tick` applies it on all ticks.
- The simulated graph cannot branch. Each image of the QDSNN therefore runs through the layers up to the exit that it takes in PyTorch.

## Effect of the pipeline delay

LeNet-5 trained without the delay loses accuracy if the biases act on every tick, and it keeps its accuracy if they act only on the input ticks:

```bash
python lava_loihi_sim/sparq/export.py --arch lenet --variant qsnn --ckpt results/quantized_snn_lenet_int8.pth --T 4 --out lava_loihi_sim/exports/lenet_nodelay_T4.npz
python lava_loihi_sim/sparq/delay_control.py lava_loihi_sim/exports/lenet_nodelay_T4.npz lava_loihi_sim/exports/lenet_qsnn_delay_T16.npz
```

The path of `--ckpt` starts in the folder of the network, here `LeNet-Clean/`. The paper reports the network without the delay for 4, 8, and 16 timesteps.
