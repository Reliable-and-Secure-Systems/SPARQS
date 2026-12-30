import argparse
import os
import sys

import snntorch as snn
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from campaign import NEVER, Probe, encode, load_subset, tick_stats
from registry import CATALOG, load


def set_reset(model, mechanism):
    for m in model.modules():
        if isinstance(m, snn.Leaky):
            m.reset_mechanism = mechanism
            m.state_function = m._base_zero if mechanism == "zero" else m._base_sub


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="*", help="LeNet-5 QDSNN checkpoints, relative to LeNet-Clean")
    args = ap.parse_args()
    for checkpoint in args.checkpoints or [CATALOG["lenet"]["qdsnn"]["ckpt"]]:
        spec = load("lenet", "qdsnn", ckpt=checkpoint)
        spec.model.prepare_for_inference(confidence_thresholds=[NEVER, NEVER])
        images, labels = load_subset("lenet", 100)[:2]
        spikes = encode(spec, images, spec.T)
        for reset in ("subtract", "zero"):
            set_reset(spec.model, reset)
            with Probe(spec.model, "lenet", True) as probe:
                spec.model(spikes)
            readouts = [tick_stats(logits, float(spec.model.accum_decay), 1.0)[3] for logits in probe.head_out]
            accuracy = [100 * float((acc.argmax(1) == labels).float().mean()) for acc in readouts]
            print(f"{os.path.basename(checkpoint)} reset={reset}: " + " / ".join(f"{a:.1f}" for a in accuracy))


if __name__ == "__main__":
    main()
