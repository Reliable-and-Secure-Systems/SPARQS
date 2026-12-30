import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "resilience"))

from cost import E_NEURON, E_SYNOP
from fixed_point import UNITY, decay_to_dv, load_export


def predict(export, bias_every_tick):
    layers, T = export["layers"], int(export["T"])
    leak = 1 - decay_to_dv(float(export["beta"])) / UNITY
    inputs = export["spikes"].astype(np.float64)
    weights = [layer["w"].T.astype(np.float64) for layer in layers]
    thresholds = [max(1, round(float(export["threshold"]) / layer["scale"])) * layer["scale"] for layer in layers]
    membranes = [np.zeros((len(inputs), w.shape[1])) for w in weights]
    no_input = np.zeros_like(inputs[:, 0])
    delayed = [no_input] + [np.zeros_like(v) for v in membranes[:-1]]
    for t in range(T + len(layers)):
        outputs = []
        for k, (layer, x) in enumerate(zip(layers, delayed)):
            is_readout = k == len(layers) - 1
            bias = layer["bias"] if bias_every_tick or k < t <= k + T else 0.0
            v = (1.0 if is_readout else leak) * membranes[k] + layer["scale"] * x @ weights[k] + bias
            if not is_readout:
                spikes = v > thresholds[k]
                v = np.where(spikes, v - thresholds[k], v)
                outputs.append(spikes.astype(np.float64))
            membranes[k] = v
        delayed = [inputs[:, t] if t < T else no_input, *outputs]
    return membranes[-1].argmax(1)


def cost(export):
    layers, T = export["layers"], int(export["T"])
    neurons = np.array([len(layer["bias"]) for layer in layers[:-1]])
    events = np.append(export["spikes"].sum((1, 2)).mean(), export["golden_fire"] * neurons * T)
    synops = float(events @ export["ac_fanout"])
    return synops, float(synops * E_SYNOP + neurons.sum() * (T + len(layers)) * E_NEURON)


def main():
    ap = argparse.ArgumentParser(description="Accuracy of static networks under the delay of one tick per layer")
    ap.add_argument("exports", nargs="+", help="QSNN files written by export.py")
    args = ap.parse_args()
    rows = []
    for path in args.exports:
        export = load_export(path)

        def accuracy(pred):
            return 100 * float((pred == export["labels"]).mean())

        synops, energy = cost(export)
        row = dict(
            export=os.path.basename(path),
            T=int(export["T"]),
            n=len(export["labels"]),
            offchip=accuracy(export["golden_pred"]),
            every_tick=accuracy(predict(export, bias_every_tick=True)),
            gated=accuracy(predict(export, bias_every_tick=False)),
            synops_M=synops / 1e6,
            E_uJ=energy * 1e6,
        )
        rows.append(row)
        print(
            f"{row['export']} T={row['T']}: off-chip {row['offchip']:.1f}%, bias on every tick {row['every_tick']:.1f}%, "
            f"bias on input ticks {row['gated']:.1f}%, {row['synops_M']:.2f} M ops, {row['E_uJ']:.1f} uJ"
        )
    with open(os.path.join(os.path.dirname(args.exports[0]), "delay_control.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
