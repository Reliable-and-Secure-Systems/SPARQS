import numpy as np


def _first_tick(confidence, threshold):
    fired = confidence > threshold
    return np.where(fired.any(axis=0), fired.argmax(axis=0), len(confidence))


def route(rec, thresholds):
    T, n = rec["e1_p1"].shape
    first1 = _first_tick(rec["e1_p1"], thresholds[0])
    first2 = _first_tick(rec["e2_p1"], thresholds[1])
    exit_ = np.where((first1 <= first2) & (first1 < T), 1, np.where(first2 < T, 2, 3))
    tick = np.where(exit_ == 1, first1, np.where(exit_ == 2, first2, T - 1))
    out = dict(exit=exit_.astype(np.int64), tick=(tick + 1).astype(np.int64))
    samples = np.arange(n)
    for key in ("pred", "p1", "p2"):
        exit1, exit2 = rec[f"e1_{key}"][tick, samples], rec[f"e2_{key}"][tick, samples]
        out[key] = np.where(exit_ == 1, exit1, np.where(exit_ == 2, exit2, rec[f"f_{key}"]))
    return out


def load_condition(npz, name):
    prefix = name + "__"
    return {k[len(prefix) :]: npz[k] for k in npz.files if k.startswith(prefix)}
