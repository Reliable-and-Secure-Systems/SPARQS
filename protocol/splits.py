import hashlib
import json
import os

import numpy as np

SUBSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "subsets")


def hash_indices(indices):
    ordered = np.asarray(sorted(int(i) for i in indices), dtype=np.int64)
    return hashlib.sha256(ordered.tobytes()).hexdigest()[:16]


def stratified_pick(labels, per_class, seed):
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    picked = []
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        if len(members) < per_class:
            raise ValueError(f"class {c} has {len(members)} samples, {per_class} are needed")
        picked.extend(rng.choice(members, size=per_class, replace=False).tolist())
    return sorted(int(i) for i in picked)


def _path(name):
    return os.path.join(SUBSET_DIR, f"{name}.json")


def exists(name):
    return os.path.exists(_path(name))


def save_subset(name, indices, meta):
    digest = hash_indices(indices)
    if exists(name):
        stored = load_subset(name)[1]
        if stored != digest:
            raise RuntimeError(f"subset {name} exists with hash {stored}, the new one has {digest}")
        return digest
    os.makedirs(SUBSET_DIR, exist_ok=True)
    payload = dict(name=name, hash=digest, n=len(indices), meta=meta, indices=[int(i) for i in indices])
    with open(_path(name), "w") as f:
        json.dump(payload, f)
    return digest


def load_subset(name):
    with open(_path(name)) as f:
        d = json.load(f)
    if hash_indices(d["indices"]) != d["hash"]:
        raise RuntimeError(f"subset {name}: the stored hash does not match its indices")
    return d["indices"], d["hash"], d["meta"]
