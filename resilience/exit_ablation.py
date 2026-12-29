import argparse
import json
import os

import numpy as np

from analyze import RESULTS, write_json

ARCHS = ("mlp", "lenet", "alexnet", "mnist_mobilenetv1")


def read(results_dir, name):
    path = os.path.join(results_dir, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def summary(variant):
    levels = variant["levels"]
    return dict(
        acc=variant["clean_acc"],
        E_uJ=variant["clean_cost"]["realistic"]["E_uJ"],
        R=[x["R"] for x in levels],
        S=[x["S_worst"] for x in levels],
        SRS=[x["SRS_worst"] for x in levels],
        thresholds=variant["thresholds"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=RESULTS)
    args = ap.parse_args()
    results = {}
    for arch in ARCHS:
        for seed in (0, 1, 2):
            learned = read(args.results_dir, f"{arch}_seed{seed}")
            disabled = read(args.results_dir, f"{arch}_seed{seed}_exits_off")
            if learned is None or disabled is None:
                continue
            row = dict(
                qsnn=summary(learned["qsnn"]),
                exits_off=summary(disabled["qdsnn"]),
                routed=summary(learned["qdsnn"]),
            )
            results[f"{arch}_seed{seed}"] = row
            print(f"== {arch} seed {seed}")
            for name, r in row.items():
                print(f"   {name:9s} acc {r['acc']:6.2f}  E {r['E_uJ']:9.1f} uJ  SRS {np.round(r['SRS'], 1).tolist()}")
            for name, a, b in (("training", "exits_off", "qsnn"), ("routing", "routed", "exits_off")):
                change = np.round(np.subtract(row[a]["SRS"], row[b]["SRS"]), 1).tolist()
                print(
                    f"   effect of {name}: acc {row[a]['acc'] - row[b]['acc']:+.2f}  "
                    f"E {100 * (row[a]['E_uJ'] / row[b]['E_uJ'] - 1):+.1f}%  SRS {change}"
                )
    write_json(os.path.join(args.results_dir, "exit_ablation.json"), results)


if __name__ == "__main__":
    main()
