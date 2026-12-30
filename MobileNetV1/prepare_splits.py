import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
from data import load_mnist
from protocol import splits


def main():
    _, labels, _, _, dataset_hash = load_mnist()
    val = np.array(splits.stratified_pick(labels, C.VAL_PER_CLASS, C.SPLIT_SEED))
    calibration = val[splits.stratified_pick(labels[val], C.SUBSET_PER_CLASS, C.SPLIT_SEED)]
    meta = dict(dataset="mnist", indexes="official MNIST train array", dataset_hash=dataset_hash)
    for key, indices, per_class in (("val", val, C.VAL_PER_CLASS), ("val_cal", calibration, C.SUBSET_PER_CLASS)):
        digest = splits.save_subset(C.SPLIT_NAMES[key], indices, dict(meta, per_class=per_class))
        print(C.SPLIT_NAMES[key], digest)


if __name__ == "__main__":
    main()
