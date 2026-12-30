import argparse
import importlib
import itertools
import os
import sys

import numpy as np
import torch
import torch.nn as nn

from analyze import RESULTS, write_json
from protocol import splits
from registry import ROOT, load, use_module

E_MAC_INT8, E_SRAM, E_DRAM = 0.23e-12, 1.25e-12, 160e-12
E_MAC_A100, E_MEM_A100, FLOPS_A100, BANDWIDTH_A100 = 4.6e-12, 80e-12, 312e12, 1555e9
ACC_TOLERANCE = 0.5
NEVER = 1.01
GRID = np.append(np.round(np.arange(0.30, 0.951, 0.05), 3), [0.99, NEVER])

INPUT_SHAPE = {
    "mlp": (1, 28, 28),
    "lenet": (1, 28, 28),
    "alexnet": (3, 32, 32),
    "mnist_mobilenetv1": (1, 32, 32),
}
BRANCHY_CLASS = {
    "mlp": ("models.branchy_mlp", "BranchyMLP", "results/branchy_mlp.pth"),
    "lenet": ("models.branchy_models", "BranchyLeNet", "results/branchy_lenet.pth"),
    "alexnet": ("models.branchy_models", "BranchyAlexNet", "results/branchy_alexnet.pth"),
}
STAGES = [("features1", "exit1"), ("features2", "exit2"), ("final_features", "output_layer")]
MOBILENET_STAGES = [
    tuple(f"backbone.stages.{i}." for i in range(4)) + ("exits.0.",),
    ("backbone.stages.4.", "exits.1."),
    ("backbone.stages.5.", "backbone.head."),
]


def layer_records(model, forward, shape):
    records = []

    def hook(name):
        def record(m, inputs, out):
            macs = m.weight[0].numel() * out[0].numel() if isinstance(m, nn.Conv2d) else m.weight.numel()
            records.append(
                dict(
                    name=name,
                    macs=macs,
                    weights=m.weight.numel(),
                    biases=0 if m.bias is None else m.bias.numel(),
                    activations=inputs[0][0].numel() + out[0].numel(),
                )
            )

        return record

    handles = [
        m.register_forward_hook(hook(name))
        for name, m in model.named_modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]
    with torch.no_grad():
        forward(torch.zeros(1, *shape))
    for h in handles:
        h.remove()
    return records


def cost(records):
    macs, weights, biases, activations = (
        sum(r[k] for r in records) for k in ("macs", "weights", "biases", "activations")
    )
    compute = macs * E_MAC_INT8 + activations * E_SRAM
    traffic = 4 * (weights + biases + activations)
    return dict(
        MMACs=macs / 1e6,
        E_sram_uJ=1e6 * (compute + weights * E_SRAM),
        E_dram_uJ=1e6 * (compute + weights * E_DRAM),
        a100_E_uJ=1e6 * (macs * E_MAC_A100 + traffic * E_MEM_A100),
        a100_t_us=1e6 * max(2 * macs / FLOPS_A100, traffic / BANDWIDTH_A100),
    )


def route(probs, thresholds):
    confident = [p.max(1) >= t for p, t in zip(probs, thresholds)]
    exits = np.where(confident[0], 1, np.where(confident[1], 2, 3))
    pred = np.stack([p.argmax(1) for p in probs])[exits - 1, np.arange(len(exits))]
    return exits, pred


def dynamic_cost(probs, labels, thresholds, path_costs):
    exits, pred = route(probs, thresholds)
    share = [float(np.mean(exits == k)) for k in (1, 2, 3)]
    expected = {k: sum(f * c[k] for f, c in zip(share, path_costs)) for k in path_costs[0]}
    acc = 100 * float(np.mean(pred == labels))
    return dict(thresholds=[float(t) for t in thresholds], acc=acc, exit_frac=share, **expected)


def calibrate(probs, labels, path_costs):
    reference = dynamic_cost(probs, labels, (NEVER, NEVER), path_costs)["acc"]
    points = [dynamic_cost(probs, labels, t, path_costs) for t in itertools.product(GRID, GRID)]
    accurate = [p for p in points if p["acc"] >= reference - ACC_TOLERANCE]
    return min(accurate, key=lambda p: p["MMACs"])["thresholds"]


@torch.no_grad()
def all_exit_probs(forward, images, device, batch_size=500):
    model_outputs = [forward(x.to(device)) for x in images.split(batch_size)]
    return [torch.softmax(torch.cat(o), 1).cpu().numpy() for o in zip(*model_outputs)]


def load_weights(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


def branchy_network(arch):
    use_module(arch)
    module, name, path = BRANCHY_CLASS[arch]
    model = load_weights(getattr(importlib.import_module(module), name)(num_classes=10), path)
    model.training_mode = True
    return model


def full_test_set(arch):
    from data_loader import get_data_loaders

    images, labels = zip(*get_data_loaders(augment=False)[2])
    return torch.cat(images), torch.cat(labels).numpy()


def alexnet_subsets():
    from campaign import load_subset

    return [(x, y.numpy()) for x, y, _, _ in (load_subset("alexnet", 100, s) for s in ("val", "test"))]


def mobilenet():
    sys.path.insert(0, os.path.join(ROOT, "MobileNetV1"))
    import config
    import data
    import models

    path = config.ann_checkpoint(0)
    model = models.MobileNetV1("relu")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    dataset = data.MNIST()
    subsets = []
    for part, name in (("train", config.SPLIT_NAMES["val_cal"]), ("test", config.SPLIT_NAMES["test_res"])):
        images, labels, _ = dataset.arrays(part)
        index = np.asarray(splits.load_subset(name)[0])
        subsets.append((data.to_float(torch.from_numpy(images[index])), labels[index]))
    return model.eval(), subsets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(INPUT_SHAPE))
    ap.add_argument("--json-out")
    args = ap.parse_args()
    output = os.path.abspath(args.json_out or os.path.join(RESULTS, f"ann_cost_{args.arch}.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shape = INPUT_SHAPE[args.arch]
    results = {}

    if args.arch == "mnist_mobilenetv1":
        model, (val, test) = mobilenet()
        forward, stages = model.forward_all, MOBILENET_STAGES
        records = layer_records(model, forward, shape)
        results["ann"] = cost([r for r in records if not r["name"].startswith("exits.")])
    else:
        ann = load(args.arch, "ann").model
        results["ann"] = cost(layer_records(ann, ann, shape))
        model = forward = branchy_network(args.arch)
        stages = STAGES
        records = layer_records(model, forward, shape)
        if args.arch == "alexnet":
            val, test = alexnet_subsets()
        else:
            val, test = None, full_test_set(args.arch)

    paths = [cost([r for r in records if r["name"].startswith(sum(stages[: k + 1], ()))]) for k in range(len(stages))]
    model.to(device)
    if val is None:
        thresholds = model.confidence_thresholds
    else:
        thresholds = calibrate(all_exit_probs(forward, val[0], device), val[1], paths)
    results["dynamic_ann"] = dynamic_cost(all_exit_probs(forward, test[0], device), test[1], thresholds, paths)

    if args.arch == "alexnet":
        from train_matched_static import MatchedStaticAlexNet

        small = load_weights(MatchedStaticAlexNet(num_classes=10), "results/matched_static_alexnet.pth")
        results["small_classifier_ann"] = cost(layer_records(small, small, shape))
        with torch.no_grad():
            pred = torch.cat([small.to(device)(x.to(device)).argmax(1).cpu() for x in test[0].split(500)])
        results["small_classifier_ann"]["acc"] = 100 * float(np.mean(pred.numpy() == test[1]))

    for name, r in results.items():
        accuracy = f"acc {r['acc']:.2f}%  " if "acc" in r else ""
        print(
            f"{args.arch} {name}: {accuracy}{r['MMACs']:.3f} M MACs  INT8 {r['E_sram_uJ']:.2f} uJ (SRAM) "
            f"{r['E_dram_uJ']:.1f} uJ (DRAM)  A100 {r['a100_E_uJ']:.1f} uJ {r['a100_t_us']:.2f} us "
            f"{r['a100_E_uJ'] / r['a100_t_us']:.1f} W"
        )
    write_json(output, results)


if __name__ == "__main__":
    main()
