import argparse
import json
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
import data as D
from convert import load_network


@torch.no_grad()
def spiking_accuracy(model, neurons, dataset, part, T, device):
    hits, n = torch.zeros(T, 3), 0
    for x, y in D.batches(dataset, part, 250, device):
        for _, neuron in neurons:
            neuron.reset()
        acc = [0.0] * 3
        for t in range(T):
            acc = [C.EXIT_DECAY * a + o for a, o in zip(acc, model.forward_all(x))]
            hits[t] += torch.tensor([(a.argmax(1) == y).sum().item() for a in acc])
        n += len(y)
    return 100 * hits / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--T", type=int, default=C.FINETUNE["T"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, neurons = load_network(C.snn_checkpoint(args.seed), "qcfs")
    accuracy = spiking_accuracy(model.to(device), neurons, D.MNIST(), args.split, args.T, device)
    print(f"INT8 spiking MobileNetV1, seed {args.seed}, {args.split} split: accuracy per timestep")
    print("   T  exit1  exit2  final")
    for t, row in enumerate(accuracy.tolist(), 1):
        print(f"  {t:2d}  " + "  ".join(f"{v:5.2f}" for v in row))
    out = C.run_dir(f"snnT{C.FINETUNE['T']}", "exits", args.seed)
    with open(os.path.join(out, f"accuracy_{args.split}.json"), "w") as f:
        json.dump(accuracy.tolist(), f)


if __name__ == "__main__":
    main()
