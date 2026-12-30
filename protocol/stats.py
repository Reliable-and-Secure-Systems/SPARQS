import numpy as np


def _resample(shape, rng):
    repetitions, samples = shape
    return np.ix_(rng.integers(0, repetitions, size=repetitions), rng.integers(0, samples, size=samples))


def bootstrap_ci(per_sample, n_boot=2000, alpha=0.05, seed=0):
    values = np.atleast_2d(np.asarray(per_sample, dtype=float))
    rng = np.random.default_rng(seed)
    means = np.array([values[_resample(values.shape, rng)].mean() for _ in range(n_boot)])
    low, high = np.nanpercentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(values.mean()), float(low), float(high)


def paired_bootstrap_diff(a, b, n_boot=2000, alpha=0.05, seed=0):
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    if a.shape != b.shape:
        raise ValueError(f"paired arrays differ in shape: {a.shape} and {b.shape}")
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        pick = _resample(a.shape, rng)
        diffs[k] = a[pick].mean() - b[pick].mean()
    low, high = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return float(a.mean() - b.mean()), float(low), float(high), float(min(1.0, p))
