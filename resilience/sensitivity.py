import argparse
import itertools
import json
import os

import numpy as np

from analyze import RESULTS, VARIANTS, components, write_json
from metrics import COMPONENTS, W_ATTACK, W_FAULT

ARCHS = ("mlp", "lenet", "alexnet", "mnist_mobilenetv1")
SCORES = ("R", "S", "SRS")
TARGETS = (5.0, 10.0, 20.0)


def vector(row):
    values = components(row)
    return np.array([values[k] for k in COMPONENTS], float)


def aggregate_all(values, weights):
    known = ~np.isnan(values)
    return weights[:, known] @ values[known] / weights[:, known].sum(1)


def scores(result, w_fault, w_attack, levels):
    out = np.empty((len(SCORES), len(w_fault), len(levels), len(result)))
    for v, variant in enumerate(result.values()):
        for i, (ber, rho) in enumerate(levels):
            faults = [r for r in variant["rows"] if r["threat"] == "fault" and np.isclose(r["level"], ber)]
            attacks = [r for r in variant["rows"] if r["threat"] == "attack" and np.isclose(r["level"], rho)]
            r = aggregate_all(vector(faults[0]), w_fault)
            s = np.max([aggregate_all(vector(a), w_attack) for a in attacks], axis=0)
            srs = np.sqrt(np.clip(100 - r, 0, None) * np.clip(100 - s, 0, None))
            out[:, :, i, v] = r, s, srs
    return out


def kendall_tau(a, b):
    concordant = discordant = ties_a = ties_b = 0
    for i, j in itertools.combinations(range(a.shape[-1]), 2):
        x, y = np.sign(a[..., i] - a[..., j]), np.sign(b[..., i] - b[..., j])
        concordant = concordant + (x * y > 0)
        discordant = discordant + (x * y < 0)
        ties_a = ties_a + ((x == 0) & (y != 0))
        ties_b = ties_b + ((x != 0) & (y == 0))
    untied = concordant + discordant
    norm = np.sqrt((untied + ties_a) * (untied + ties_b))
    return np.where(norm > 0, (concordant - discordant) / np.maximum(norm, 1), 1.0)


def ranking(values):
    return np.argsort(values, axis=-1, kind="stable")[..., ::-1]


def weight_study(result, levels, draws, rng):
    chosen = [np.array([w[k] for k in COMPONENTS]) for w in (W_FAULT, W_ATTACK)]
    base = scores(result, chosen[0][None], chosen[1][None], levels)
    out = {}
    for mode in ("local", "flat"):
        alpha = [20 * w if mode == "local" else np.ones(len(w)) for w in chosen]
        sampled = np.array([[rng.dirichlet(a) for a in alpha] for _ in range(draws)])
        varied = scores(result, sampled[:, 0], sampled[:, 1], levels)
        out[mode] = {}
        for k, name in enumerate(SCORES):
            sign = 1 if name == "SRS" else -1
            a, b = np.broadcast_arrays(sign * base[k], sign * varied[k])
            tau = kendall_tau(a, b)
            out[mode][name] = dict(
                tau_mean=float(tau.mean()),
                tau_p05=float(np.percentile(tau, 5)),
                same_rank=float((ranking(a) == ranking(b)).all(-1).mean()),
            )
    return out


def matched_levels(rows):
    faults = [(r["level"], r["dacc"]) for r in rows if r["threat"] == "fault"]
    attacks = [(r["level"], r["dacc"]) for r in rows if r["threat"] == "attack" and r["objective"] == "misclass"]
    out = []
    for target in TARGETS:
        ber, rho = (min(points, key=lambda p: abs(p[1] - target)) for points in (faults, attacks))
        out.append(dict(target=target, ber=ber[0], ber_dacc=ber[1], rho=rho[0], rho_dacc=rho[1]))
    return out


def pairing(result, levels):
    pairs = [(x["ber"], x["rho"]) for x in levels]
    values = scores(result, *(np.array([[w[k] for k in COMPONENTS]]) for w in (W_FAULT, W_ATTACK)), pairs)[:, 0]
    names = list(result)
    out = []
    for i, level in enumerate(levels):
        by_score = {s: dict(zip(names, values[k, i].tolist())) for k, s in enumerate(SCORES)}
        order = sorted(names, key=lambda v: -by_score["SRS"][v])
        out.append(dict(level, srs=by_score["SRS"], R=by_score["R"], S=by_score["S"], rank=order))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--results-dir", default=RESULTS)
    args = ap.parse_args()
    rng = np.random.default_rng(20261130)
    results = {}
    for arch, seed in itertools.product(ARCHS, (0, 1, 2)):
        path = os.path.join(args.results_dir, f"{arch}_seed{seed}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            loaded = json.load(f)
        result = {v: loaded[v] for v in VARIANTS if v in loaded}
        grid = [dict(level=x["level"], ber=x["ber"], rho=x["rho"]) for x in result["qsnn"]["levels"]]
        levels = [(x["ber"], x["rho"]) for x in grid]
        results[f"{arch}_seed{seed}"] = study = dict(
            variants=list(result),
            levels=levels,
            weights=weight_study(result, levels, args.draws, rng),
            pairing=dict(index=pairing(result, grid), matched=pairing(result, matched_levels(result["qsnn"]["rows"]))),
        )
        print(f"== {arch} seed {seed}")
        for mode, metrics in study["weights"].items():
            text = ", ".join(f"{m} {x['tau_mean']:.2f} ({100 * x['same_rank']:.0f}%)" for m, x in metrics.items())
            print(f"   {mode} weights, mean tau (same ranking): {text}")
        for x in study["pairing"]["index"]:
            print(f"   L{x['level']}: " + " > ".join(x["rank"]))
        for x in study["pairing"]["matched"]:
            print(f"   {x['target']:g} pp accuracy loss: " + " > ".join(x["rank"]))
    write_json(os.path.join(args.results_dir, "sensitivity.json"), results)


if __name__ == "__main__":
    main()
