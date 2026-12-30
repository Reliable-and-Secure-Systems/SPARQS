import argparse
import os
import sys

import numpy as np
import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

from cost import TOPOLOGIES
from fault_inject import int8_scale


def mean_fanout(layer, x):
    if isinstance(layer, nn.Linear):
        return float(layer.out_features)
    nonzero = (torch.round(layer.weight / int8_scale(layer.weight)) != 0).float()
    ones = torch.ones(1, *x.shape[1:])
    synapses = F.conv2d(ones, nonzero, None, layer.stride, layer.padding, layer.dilation, layer.groups)
    return float(synapses.double().sum()) / ones.numel()


@torch.no_grad()
def profile(model, run, neuron_type, exits=()):
    fanout, neurons, exit_after = [0.0], [], []
    seen = set()

    def first_call(record):
        def hook(module, inputs, out):
            if module not in seen:
                seen.add(module)
                record(module, inputs[0], out[0] if isinstance(out, tuple) else out)

        return hook

    def record_neurons(module, x, out):
        neurons.append(out[0].numel())
        fanout.append(0.0)

    def record_synapses(module, x, out):
        fanout[-1] += mean_fanout(module, x)

    def record_exit(module, x, out):
        exit_after.append(len(neurons) - 1)

    handles, layers = [], []
    for name, m in model.named_modules():
        if isinstance(m, neuron_type):
            handles.append(m.register_forward_hook(first_call(record_neurons)))
        elif isinstance(m, (nn.Conv2d, nn.Linear)) and not name.startswith("exit"):
            handles.append(m.register_forward_hook(first_call(record_synapses)))
            layers.append(m)
    handles += [m.register_forward_hook(first_call(record_exit)) for m in exits]
    run()
    for h in handles:
        h.remove()
    return dict(
        fanout=np.array(fanout),
        out_dims=np.array(neurons + [layers[-1].out_features]),
        exit_after=np.array(exit_after, int),
    )


def fit_pool_map(variant):
    z = np.load(os.path.join(HERE, "cache", f"alexnet_{variant}_poolprobe.npz"))
    emitted = [z[k] for k in z.files if k.startswith("S_")]
    entering = [z[k] for k in z.files if k.startswith("I_")]
    coefficients = [(1.0, 0.0)]
    for s, e in zip(emitted, entering[1:]):
        if np.array_equal(s, e):
            coefficients.append((1.0, 0.0))
            continue
        s, e = s.reshape(-1).astype(float), e.reshape(-1).astype(float)
        coefficients.append(tuple(np.linalg.lstsq(np.stack([s, s * s], 1), e, rcond=None)[0]))
    return np.array(coefficients)


def alexnet(variant):
    from campaign import NEVER, encode, load_subset
    from registry import load

    spec = load("alexnet", variant)
    model, exits = spec.model, []
    if spec.is_dynamic:
        model.prepare_for_inference(confidence_thresholds=[NEVER, NEVER])
        exits = [model.exit1, model.exit2]
    spikes = encode(spec, load_subset("alexnet", 100)[0][:2], spec.T)
    return dict(profile(model, lambda: model(spikes), snn.Leaky, exits), pool_map=fit_pool_map(variant))


def mobilenet(variant):
    sys.path.insert(0, os.path.join(ROOT, "MobileNetV1"))
    import config
    import data
    from convert import IFNeuron, load_network

    model, _ = load_network(config.snn_checkpoint(0), "qcfs")
    images = next(data.batches(data.MNIST(), "val", 2, "cpu"))[0]
    return profile(model, lambda: model.forward_all(images), IFNeuron, model.exits if variant == "qdsnn" else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["alexnet", "mnist_mobilenetv1"])
    args = ap.parse_args()
    os.makedirs(TOPOLOGIES, exist_ok=True)
    for variant in ("qsnn", "qdsnn"):
        topology = alexnet(variant) if args.arch == "alexnet" else mobilenet(variant)
        path = os.path.join(TOPOLOGIES, f"{args.arch}_{variant}.npz")
        np.savez(path, **topology)
        print(f"saved {path}: {topology['out_dims'][:-1].sum()} neurons, exits after {topology['exit_after']}")
        print(f"  synapses per event {np.round(topology['fanout'], 1).tolist()}")


if __name__ == "__main__":
    main()
