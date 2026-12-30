import hashlib
import os

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from protocol import splits


def load_mnist(folder=C.MNIST_DIR):
    arrays, digest = [], hashlib.sha256()
    for part in ("train", "t10k"):
        with open(os.path.join(folder, f"{part}-images-idx3-ubyte"), "rb") as f:
            raw_images = f.read()
        with open(os.path.join(folder, f"{part}-labels-idx1-ubyte"), "rb") as f:
            raw_labels = f.read()
        digest.update(raw_images)
        digest.update(raw_labels)
        images = np.frombuffer(raw_images, np.uint8, offset=16).reshape(-1, 1, 28, 28)
        arrays.append(np.pad(images, ((0, 0), (0, 0), (2, 2), (2, 2))))
        arrays.append(np.frombuffer(raw_labels, np.uint8, offset=8).astype(np.int64))
    return (*arrays, digest.hexdigest()[:16])


def to_float(images):
    return images.float().div(255.0)


class MNIST:
    def __init__(self):
        self.train_x, self.train_y, self.test_x, self.test_y, self.dataset_hash = load_mnist()
        val, self.split_hash, meta = splits.load_subset(C.SPLIT_NAMES["val"])
        if meta["dataset_hash"] != self.dataset_hash:
            raise RuntimeError("the split was made from a different copy of MNIST")
        is_val = np.zeros(len(self.train_y), dtype=bool)
        is_val[val] = True
        self.index = dict(train=np.flatnonzero(~is_val), val=np.flatnonzero(is_val), test=np.arange(len(self.test_y)))

    def arrays(self, part):
        images, labels = (self.test_x, self.test_y) if part == "test" else (self.train_x, self.train_y)
        return images, labels, self.index[part]


def random_shift(x, pad):
    n, _, h, w = x.shape
    padded = F.pad(x, (pad, pad, pad, pad))
    dy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = dy[:, None] + torch.arange(h, device=x.device)[None, :]
    cols = dx[:, None] + torch.arange(w, device=x.device)[None, :]
    samples = torch.arange(n, device=x.device)[:, None, None]
    shifted = padded.permute(0, 2, 3, 1)[samples, rows[:, :, None], cols[:, None, :]]
    return shifted.permute(0, 3, 1, 2).contiguous()


def batches(dataset, part, batch_size, device, train_seed=None, epoch=0, max_batches=None):
    images, labels, index = dataset.arrays(part)
    if train_seed is not None:
        index = index[np.random.default_rng(train_seed * 100003 + epoch).permutation(len(index))]
    for k, start in enumerate(range(0, len(index), batch_size)):
        if max_batches is not None and k >= max_batches:
            break
        chosen = index[start : start + batch_size]
        x = to_float(torch.from_numpy(images[chosen]).to(device))
        y = torch.from_numpy(labels[chosen]).to(device)
        yield x, y
