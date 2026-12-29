import argparse
import os

import numpy as np

from analyze import CACHE, RESULTS, load_variant, outputs, topology_of, write_json
from cost import sample_costs

ARCHS = ("mlp", "lenet", "alexnet", "mnist_mobilenetv1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="*", default=ARCHS)
    ap.add_argument("--thresholds", type=float, nargs=2, help="exit thresholds (default: the learned ones)")
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--json-out", default=os.path.join(RESULTS, "efficiency.json"))
    args = ap.parse_args()
    results = {}
    for arch in args.archs:
        for variant in ("qsnn", "qdsnn"):
            campaign = load_variant(args.cache_dir, arch, variant)
            if campaign is None:
                print(f"{arch} {variant}: no cache")
                continue
            labels, meta, conditions = campaign
            thresholds = (args.thresholds or meta["deployed_thresholds"]) if meta["is_dynamic"] else None
            pred, _, _, exits, ticks = outputs(conditions["clean"], meta, thresholds)
            costs = sample_costs(conditions["clean"], topology_of(arch, meta), exits, ticks, meta["is_dynamic"])
            row = {
                schedule: dict(
                    E_uJ=c["energy"].mean() * 1e6, t_run=c["ticks"].mean(), synops_M=c["synops"].mean() / 1e6
                )
                for schedule, c in costs.items()
            }
            row.update(acc=100 * (pred == labels).mean(), thresholds=thresholds, n=len(labels))
            if meta["is_dynamic"]:
                row["exit_frac"] = [np.mean(exits == k) for k in (1, 2, 3)]
            results[f"{arch}_{variant}"] = row
            r = row["realistic"]
            print(
                f"{arch:17s} {variant:5s} acc {row['acc']:5.2f}%  {r['synops_M']:8.2f} M ops  {10 * r['t_run']:5.0f} us  "
                f"{r['E_uJ']:8.1f} uJ  {r['E_uJ'] / (10 * r['t_run']):5.2f} W  "
                f"halt delay 1/10 ticks {row['ctrl1']['E_uJ']:.1f}/{row['ctrl10']['E_uJ']:.1f} uJ"
            )
    write_json(args.json_out, results)


if __name__ == "__main__":
    main()
