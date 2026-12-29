import numpy as np

COMPONENTS = ("D_A", "D_M", "I_E", "I_L", "U", "H")

W_FAULT = dict(D_A=0.40, D_M=0.20, I_E=0.05, I_L=0.05, U=0.10, H=0.20)
W_ATTACK = dict(D_A=0.35, D_M=0.15, I_E=0.20, I_L=0.15, U=0.05, H=0.10)


def squash(ratio):
    inflation = max(0.0, float(ratio) - 1.0)
    return 100.0 * inflation / (1.0 + inflation)


def aggregate(components, weights):
    total = weighted = 0.0
    for name in COMPONENTS:
        value, weight = components[name], weights[name]
        if np.isnan(value) or weight == 0:
            continue
        weighted += weight * value
        total += weight
    return weighted / total if total > 0 else float("nan")


def srs(r, s):
    if np.isnan(r) or np.isnan(s):
        return float("nan")
    a = max(0.0, 100.0 - max(r, 0.0))
    b = max(0.0, 100.0 - max(s, 0.0))
    return float(np.sqrt(a * b))


def phi(acc, srs_value, energy, latency, ref, weights=(0.4, 0.3, 0.15, 0.15)):
    w_acc, w_srs, w_energy, w_latency = weights
    a = acc / ref["acc"]
    r = max(1e-9, srs_value) / max(1e-9, ref["srs"])
    e = energy / ref["energy"]
    t = latency / ref["latency"]
    return float((a**w_acc) * (r**w_srs) / ((e**w_energy) * (t**w_latency)))
