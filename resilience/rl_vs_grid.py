import argparse
import itertools
import json
import os

import numpy as np

from analyze import CACHE, RESULTS, load_variant, srs_levels, summarize, topology_of, with_seed, write_json
from replay import route

ALPHA, N_STAGES, NEVER = 0.3, 3, 1.01
GRID = np.append(np.round(np.arange(0.30, 0.951, 0.05), 3), [0.99, NEVER])


def reward(rec, labels, thresholds):
    r = route(rec, thresholds)
    correct = r["pred"] == labels
    saving = ALPHA * (N_STAGES - r["exit"]) / N_STAGES
    return float(np.where(correct, 1.0 + saving, -1.0).mean()), float(correct.mean() * 100)


def test_result(campaign, thresholds, topology):
    labels, meta, conditions = campaign
    acc, rows, cost = summarize(labels, meta, conditions, thresholds, 1, topology)
    levels = srs_levels(rows, meta["ber_grid"], meta["rho_grid"])
    return dict(
        thresholds=list(thresholds),
        acc=acc,
        E_uJ=cost["realistic"]["E_uJ"],
        t_run=cost["realistic"]["t_run"],
        SRS=[x["SRS_worst"] for x in levels],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="*", default=["mlp", "lenet", "alexnet", "mnist_mobilenetv1"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--results-dir", default=RESULTS)
    args = ap.parse_args()
    results = {}
    for arch, seed in itertools.product(args.archs, args.seeds):
        val = load_variant(args.cache_dir, arch, with_seed("qdsnn", seed) + "_val")
        test = load_variant(args.cache_dir, arch, with_seed("qdsnn", seed))
        if val is None or test is None:
            continue
        labels, meta, conditions = val
        learned = tuple(meta["deployed_thresholds"])
        scores = {
            (float(a), float(b)): reward(conditions["clean"], labels, (a, b)) for a, b in itertools.product(GRID, GRID)
        }
        learned_reward, learned_acc = reward(conditions["clean"], labels, learned)
        best, (best_reward, best_acc) = max(scores.items(), key=lambda item: item[1])
        rank = 1 + sum(r > learned_reward + 1e-12 for r, _ in scores.values())
        topology = topology_of(arch, test[1])
        rl, grid = test_result(test, learned, topology), test_result(test, best, topology)
        rl.update(val_reward=learned_reward, val_acc=learned_acc, val_rank=rank, n_grid=len(scores))
        grid.update(val_reward=best_reward, val_acc=best_acc)
        with open(os.path.join(args.results_dir, f"{arch}_seed{seed}.json")) as f:
            qsnn_energy = json.load(f)["qsnn"]["clean_cost"]["realistic"]["E_uJ"]
        results[f"{arch}_seed{seed}"] = dict(rl=rl, grid=grid, qsnn_E_uJ=qsnn_energy)
        print(f"== {arch} seed {seed}: learned policy ranks {rank} of {len(scores)} by validation reward")
        for name, r in (("RL", rl), ("grid", grid)):
            print(
                f"   {name:4s} {r['thresholds']}  reward {r['val_reward']:.4f}  test acc {r['acc']:.2f}  "
                f"E {r['E_uJ']:.2f} uJ ({qsnn_energy / r['E_uJ']:.2f}x)  SRS {np.round(r['SRS'], 1).tolist()}"
            )
    write_json(os.path.join(args.results_dir, "rl_vs_grid.json"), results)


if __name__ == "__main__":
    main()
