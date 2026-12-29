import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS_DIR = os.path.join(HERE, "results")
MNIST_DIR = os.environ.get("MNIST_DIR", os.path.join(ROOT, "5-layer-MLP", "data", "MNIST", "raw"))

PREFIX, ARCH = "mnist", "mobilenetv1"
NUM_CLASSES, IN_CHANNELS, IMAGE_SIZE = 10, 1, 32

SPLIT_SEED = 0
VAL_PER_CLASS = 500
SUBSET_PER_CLASS = 100
SPLIT_NAMES = dict(
    val="mnist_mbnet_val500pc_seed0",
    val_cal="mnist_mbnet_valcal100pc_seed0",
    test_res="mnist_test_res100pc_seed0",
)

QCFS_LEVELS = 8
QCFS_LAMBDA_INIT = 4.0
DEAD_CHANNEL_VAR = 1e-8
EXIT_DECAY = 0.9

SHIFT_PAD = 2
MOMENTUM = 0.9
TRAIN = dict(
    backbone=dict(epochs=30, batch_size=256, lr=0.02, weight_decay=1e-4, warmup=2),
    exits=dict(epochs=10, batch_size=256, lr=0.05, weight_decay=5e-4, warmup=0),
)
FINETUNE = dict(T=8, backbone_epochs=15, exit_epochs=5, batch_size=128, lr=1e-3)


def run_dir(network, stage, seed):
    return os.path.join(RESULTS_DIR, f"{ARCH}_{network}_{stage}_seed{seed}")


def ann_checkpoint(seed):
    return os.path.join(run_dir("relu", "exits", seed), "best.pth")


def snn_checkpoint(seed):
    return os.path.join(run_dir(f"snnT{FINETUNE['T']}", "exits", seed), "best.pth")
