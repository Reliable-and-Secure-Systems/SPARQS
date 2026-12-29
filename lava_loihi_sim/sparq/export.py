import argparse
import importlib
import os
import sys

import numpy as np
import snntorch as snn
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "resilience"), ROOT]

from campaign import load_subset, routed_logits
from cost import topology_path
from fault_inject import quantized_weight_modules
from registry import load, use_module

ENCODING_SEED = 0
EXIT_AFTER = {"mlp": [0, 2], "lenet": [0, 1]}


def quantize(matrix, bias):
    scale = max(float(np.abs(matrix).max()), 1e-12) / 127.0
    return np.clip(np.round(matrix / scale), -127, 127).astype(np.int8), scale, np.asarray(bias, np.float32)


def linear_layers(modules):
    layers = []
    for m in modules:
        weight = m.weight()
        layers.append((weight.int_repr().numpy(), weight.q_scale(), m.bias().detach().numpy()))
    return layers, [w.shape[:1] for w, _, _ in layers]


def unrolled_lenet(modules):
    weights = [(m.weight().int_repr().float() * m.weight().q_scale()).double() for m in modules]
    stages = (
        lambda x: F.conv2d(x, weights[0], padding=2),
        lambda x: F.conv2d(F.avg_pool2d(x, 2), weights[1]),
        lambda x: F.linear(F.avg_pool2d(x, 2).flatten(1), weights[2]),
        lambda x: F.linear(x, weights[3]),
        lambda x: F.linear(x, weights[4]),
    )
    layers, shapes = [], [(1, 28, 28)]
    for module, stage in zip(modules, stages):
        unit_inputs = torch.eye(int(np.prod(shapes[-1])), dtype=torch.float64).view(-1, *shapes[-1])
        out = stage(unit_inputs)
        bias = module.bias().detach().numpy()
        layers.append(quantize(out.flatten(1).T.numpy(), np.repeat(bias, out[0].numel() // len(bias))))
        shapes.append(tuple(out.shape[1:]))
    return layers, shapes[1:]


def exit_layer(head, shape):
    area = int(np.prod(shape[1:]))
    weight = head.fc.weight.detach().double().numpy() / area
    return quantize(np.repeat(weight, area, axis=1), head.fc.bias.detach().numpy())


def simulate(spikes, layers, beta, threshold):
    weights = [torch.from_numpy(w.astype(np.float32)) * scale for w, scale, _ in layers]
    biases = [torch.from_numpy(bias) for _, _, bias in layers]
    membranes = [torch.zeros(spikes.shape[1], w.shape[0]) for w in weights[:-1]]
    firing = np.zeros(len(membranes))
    logits = 0.0
    for x in spikes:
        for k, mem in enumerate(membranes):
            mem = beta * mem + F.linear(x, weights[k], biases[k])
            x = (mem >= threshold).float()
            membranes[k] = mem - x * threshold
            firing[k] += x.mean().item() / len(spikes)
        logits = logits + F.linear(x, weights[-1], biases[-1])
    return logits, firing


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Export an INT8 spiking network for the fixed-point simulation")
    ap.add_argument("--arch", required=True, choices=["mlp", "lenet"])
    ap.add_argument("--variant", required=True, choices=["qsnn", "qdsnn"])
    ap.add_argument("--ckpt", help="checkpoint, relative to the module folder (default: the reported one)")
    ap.add_argument("--T", type=int, help="timesteps (default: as reported)")
    ap.add_argument("--out", help="default: the file read by resilience/cost.py")
    args = ap.parse_args()
    out = os.path.abspath(args.out or topology_path(args.arch, args.variant))
    overrides = {}
    if args.T:
        overrides["T"] = args.T
    if args.ckpt:
        overrides["ckpt"] = args.ckpt
        if args.variant == "qdsnn":
            overrides["agent"] = args.ckpt.replace(".pth", "_agent.pkl")

    use_module(args.arch)
    images, labels = load_subset(args.arch, 100)[:2]
    torch.manual_seed(ENCODING_SEED)
    spec = load(args.arch, args.variant, **overrides)
    encoder = importlib.import_module(f"models.quantized_snn_{args.arch}")
    spikes = encoder.encode_poisson(images, spec.T)

    modules = [m for _, m in quantized_weight_modules(spec.model)]
    layers, shapes = linear_layers(modules) if args.arch == "mlp" else unrolled_lenet(modules)
    fanout = [w.shape[0] if args.arch == "mlp" else np.count_nonzero(w) / w.shape[1] for w, _, _ in layers]
    lif = next(m for m in spec.model.modules() if isinstance(m, snn.Leaky))
    fields = dict(
        T=spec.T,
        beta=float(lif.beta),
        threshold=float(lif.threshold),
        reset="hard" if lif.reset_mechanism == "zero" else "subtract",
        n_layers=len(layers),
        ac_fanout=np.array(fanout, np.float64),
        spikes=spikes.flatten(2).transpose(0, 1).numpy().astype(np.uint8),
        labels=labels.numpy(),
    )
    exits = []
    if spec.is_dynamic:
        exit_after = EXIT_AFTER[args.arch]
        heads = (spec.model.exit1, spec.model.exit2)
        exits = [exit_layer(head, shapes[k]) for head, k in zip(heads, exit_after)]
        exit_logits, final, taken = spec.model(spikes)
        logits = routed_logits(exit_logits, final, taken)
        fields.update(
            exit_after=np.array(exit_after),
            exit_decay=spec.model.accum_decay,
            exit_points=taken.numpy(),
            exit_timesteps=spec.model.last_exit_timesteps.numpy(),
        )
    else:
        logits, firing = simulate(spikes.flatten(2), layers, fields["beta"], fields["threshold"])
        fields.update(golden_fire=firing)
    fields.update(n_exits=len(exits), golden_pred=logits.argmax(1).numpy())
    for prefix, group in (("", layers), ("e", exits)):
        for k, (w, scale, bias) in enumerate(group):
            fields.update({f"{prefix}w{k}": w, f"{prefix}scale{k}": np.float32(scale), f"{prefix}bias{k}": bias})

    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **fields)
    accuracy = 100 * float((logits.argmax(1) == labels).float().mean())
    print(f"saved {out}: T={spec.T}, accuracy {accuracy:.2f}% on {len(labels)} images")


if __name__ == "__main__":
    main()
