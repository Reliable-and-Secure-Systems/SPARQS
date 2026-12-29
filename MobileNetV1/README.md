# MobileNetV1 on MNIST

The network has 27 convolutional layers and reads the MNIST images padded to 32×32 pixels. The dynamic variants have two early exits, after the 11th and the 23rd convolutional layer.

## Training

```bash
bash run_training.sh          # all networks
bash run_training.sh snn      # one of: ann, snn
SEED=1 bash run_training.sh   # another training seed
```

The MNIST files are read from `5-layer-MLP/data/MNIST/raw`, where the training of the MLP stores them. Set `MNIST_DIR` to use another folder.

| Step | Script | Result in `results/` |
|---|---|---|
| ANN and its exits | `train.py --act relu --stage backbone`, `--stage exits` | `mobilenetv1_relu_*_seed0` |
| ANN with the QCFS activation, which prepares the conversion | `train.py --act qcfs --stage backbone`, `--stage exits` | `mobilenetv1_qcfs_*_seed0` |
| spiking network, trained further with 8 timesteps | `finetune_snn.py` | `mobilenetv1_snnT8_exits_seed0` |
| accuracy per timestep | `evaluate.py` | `accuracy_val.json` |
| exit policy for 4 timesteps | `rl_policy.py --T 4` | `rl_policy.json` |

The spiking network reads the pixel values directly at every timestep and uses integrate-and-fire neurons without leakage. The exits are trained while the backbone is frozen. `convert.py` folds the batch normalization into the weights, rounds them to INT8, and replaces the activations by spiking neurons.

`protocol/subsets` holds the split into training and validation images. `prepare_splits.py` shows how it was made.

## Campaign

`run_campaign.py` measures the network with faults and attacks and stores the results for the scripts in [resilience](../resilience/README.md):

```bash
python run_campaign.py --variant qdsnn
```
