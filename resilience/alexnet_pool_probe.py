import os
import sys

import numpy as np
import snntorch as snn
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from campaign import NEVER, encode, load_subset
from registry import load


def count_events(x):
    return (x > 0).flatten(1).sum(1).cpu()


class PoolProbe:
    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.emitted, self.entering, self.handles = {}, {}, []
        for name, m in self.model.named_modules():
            if name.startswith("exit"):
                continue
            if isinstance(m, snn.Leaky):
                self.emitted[name] = []
                self.handles.append(m.register_forward_hook(self._emitted_hook(name)))
            elif isinstance(m, (nn.Conv2d, nn.Linear)):
                self.entering[name] = []
                self.handles.append(m.register_forward_hook(self._entering_hook(name)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()

    def _emitted_hook(self, name):
        def hook(module, inputs, out):
            self.emitted[name].append(count_events(out[0] if isinstance(out, tuple) else out))

        return hook

    def _entering_hook(self, name):
        def hook(module, inputs, out):
            self.entering[name].append(count_events(inputs[0]))

        return hook


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(HERE, "cache"), exist_ok=True)
    for variant in ("qsnn", "qdsnn"):
        spec = load("alexnet", variant)
        model = spec.model.to(device)
        if spec.is_dynamic:
            model.prepare_for_inference(confidence_thresholds=[NEVER, NEVER])
        batches = []
        for images in load_subset("alexnet", 100)[0].split(50):
            with PoolProbe(model) as probe:
                model(encode(spec, images, spec.T).to(device))
            counts = {f"S_{k}": torch.stack(v) for k, v in probe.emitted.items()}
            counts.update({f"I_{k}": torch.stack(v) for k, v in probe.entering.items()})
            batches.append(counts)
        path = os.path.join(HERE, "cache", f"alexnet_{variant}_poolprobe.npz")
        np.savez_compressed(path, **{k: torch.cat([b[k] for b in batches], 1).numpy() for k in batches[0]})
        print(f"saved {path}")


if __name__ == "__main__":
    main()
