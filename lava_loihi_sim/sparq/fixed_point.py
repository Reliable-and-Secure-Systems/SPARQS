import numpy as np

UNITY = 4096
MAX_MANTISSA = 4095
MAX_EXPONENT = 7


def decay_to_dv(decay):
    return int(round((1.0 - decay) * UNITY))


def split_bias(bias):
    bias = np.rint(bias).astype(np.int64)
    exponent = np.zeros(bias.shape, np.int32)
    for _ in range(MAX_EXPONENT):
        exponent[np.abs(bias >> exponent) > MAX_MANTISSA] += 1
    return (np.sign(bias) * (np.abs(bias) >> exponent)).astype(np.int32), exponent


def even_weights(weights):
    return np.clip(np.round(weights.astype(np.int32) / 2.0) * 2, -126, 126).astype(np.int32)


def load_export(path):
    with np.load(path) as z:
        export = {k: z[k] for k in z.files}
    for name, prefix, count in (("layers", "", "n_layers"), ("exits", "e", "n_exits")):
        export[name] = [
            dict(
                w=even_weights(export[f"{prefix}w{k}"]),
                scale=float(export[f"{prefix}scale{k}"]),
                bias=export[f"{prefix}bias{k}"].astype(np.float64),
            )
            for k in range(int(export[count]))
        ]
    return export
