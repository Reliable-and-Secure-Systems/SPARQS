# AlexNet on CIFAR-10

The network has five convolutional and three fully connected layers and is adapted to images of 32×32 pixels. The spiking dynamic variant has early exits after the second and the fourth convolutional layer, the dynamic ANN after the first and the fourth.

## Training

```bash
bash run_training.sh          # all networks
bash run_training.sh qdsnn    # one of: ann, dynamic_ann, qsnn, qdsnn
```

| Network | Script | Checkpoint in `results/` |
|---|---|---|
| ANN | `train.py --model standard_alexnet` | `standard_alexnet.pth` |
| ANN with the small classifier of the dynamic ANN | `train_matched_static.py` | `matched_static_alexnet.pth` |
| dynamic ANN | `train.py --model branchy_alexnet` | `branchy_alexnet.pth` |
| QSNN | `train_quantized_snn_alexnet.py`, `repair_checkpoint.py --model qsnn` | `quantized_snn_alexnet_qat_clean.pth` |
| QDSNN and exit policy | `train.py --model branchy_quantized_snn`, `repair_checkpoint.py --model qdsnn` | `branchy_quantized_snn_qat_clean.pth`, `rl_agent_qat.pkl` |

The spiking networks use Poisson-encoded images and 32 timesteps. With the batch size of 64 set in `run_training.sh`, they need a GPU with a large memory. `SNN_BATCH_SIZE=32` is enough for 8 GB.

The training can leave non-finite values in a few layers of the checkpoint. `repair_checkpoint.py` replaces them and estimates the statistics of the batch normalization and the INT8 ranges again on 30 training batches. The evaluation uses the repaired `_clean.pth` files.

The checkpoints of the spiking networks hold floating-point weights. They are rounded to INT8 when [resilience](../resilience/README.md) loads them.
