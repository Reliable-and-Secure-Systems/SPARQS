import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from cost import T_TICK, load_topology, sample_costs
from metrics import W_ATTACK, W_FAULT, aggregate, squash, srs
from protocol.stats import bootstrap_ci
from replay import load_condition, route

CACHE = os.path.join(HERE, "cache")
RESULTS = os.path.join(HERE, "analysis")
VARIANTS = ("ann", "ann_int8", "qsnn", "qdsnn")


def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [finite(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write_json(path, content):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(finite(content), f, indent=1)
    print(f"wrote {path}")


def with_seed(variant, seed):
    return f"{variant}_seed{seed}" if seed else variant


def load_variant(cache_dir, arch, variant):
    stem = os.path.join(cache_dir, f"{arch}_{variant}")
    files = sorted(glob.glob(stem + ".npz") + glob.glob(stem + "__*.npz"))
    if not files:
        return None
    conditions, labels, meta = {}, None, None
    for path in files:
        z = np.load(path)
        with open(path[:-4] + ".json") as f:
            part = json.load(f)
        if labels is None:
            labels, meta = z["labels"], dict(part, conditions=[])
        elif not np.array_equal(labels, z["labels"]):
            raise RuntimeError(f"{path}: labels differ from the other parts")
        for c in part["conditions"]:
            if c["cond"] not in conditions:
                conditions[c["cond"]] = load_condition(z, c["cond"])
            if c["cond"] != "clean":
                meta["conditions"].append(c)
    return labels, meta, conditions


def load_extended(cache_dir, arch, variant, tags):
    loaded = load_variant(cache_dir, arch, variant)
    if loaded is None:
        return None
    labels, meta, conditions = loaded
    for tag in tags:
        extension = load_variant(cache_dir, arch, f"{variant}_{tag}")
        if extension is None:
            continue
        same_labels = np.array_equal(labels, extension[0])
        if not (same_labels and np.array_equal(conditions["clean"]["f_pred"], extension[2]["clean"]["f_pred"])):
            raise RuntimeError(f"{arch} {variant}_{tag} does not match the main campaign")
        for c in extension[1]["conditions"]:
            if c["cond"] not in conditions:
                conditions[c["cond"]] = extension[2][c["cond"]]
                meta["conditions"].append(c)
    return labels, meta, conditions


def fault_levels(meta):
    levels = {}
    for c in meta["conditions"]:
        if c["threat"] == "fault":
            levels.setdefault(float(c["ber"]), []).append(c["cond"])
    return dict(sorted(levels.items()))


def topology_of(arch, meta):
    return load_topology(arch, meta["variant"]) if meta["is_spiking"] else None


def outputs(rec, meta, thresholds):
    if meta["is_dynamic"]:
        r = route(rec, thresholds)
        return r["pred"], r["p1"].astype(np.float64), r["p2"].astype(np.float64), r["exit"], r["tick"]
    n = rec["f_pred"].shape[0]
    p1, p2 = rec["f_p1"].astype(np.float64), rec["f_p2"].astype(np.float64)
    return rec["f_pred"], p1, p2, np.full(n, 3), np.full(n, meta["T"])


def per_sample(clean, threat, labels):
    clean_pred, clean_p1, clean_p2, clean_exit, _ = clean
    pred, p1, p2, exit_, _ = threat
    clean_ok, ok = clean_pred == labels, pred == labels
    return dict(
        acc=100.0 * ok,
        pchange=100.0 * (pred != clean_pred),
        corr=100.0 * (~clean_ok & ok),
        U=100.0 * (exit_ != clean_exit),
        H=100.0 * (clean_ok & (exit_ < clean_exit) & ~ok),
        kept=pred == clean_pred,
        clean_margin=clean_p1 - clean_p2,
        margin=p1 - p2,
    )


def margin_change(repetitions):
    ratios = []
    for s in repetitions:
        kept = s["kept"] & np.isfinite(s["clean_margin"]) & np.isfinite(s["margin"])
        if kept.sum() >= 5 and s["clean_margin"][kept].mean() > 0:
            ratios.append(s["margin"][kept].mean() / s["clean_margin"][kept].mean())
    if not ratios:
        return np.nan, np.nan
    ratios = np.array(ratios)
    return float(np.clip(100 * (1 - ratios), 0, 100).mean()), float((100 * (ratios - 1)).mean())


def components(row):
    margin = np.nan if row["D_M"] is None else row["D_M"]
    return dict(
        D_A=row["pchange"],
        D_M=margin,
        I_E=row["I_E_realistic"],
        I_L=row["I_L_realistic"],
        U=row["U"],
        H=row["H"],
    )


def summarize(labels, meta, conditions, thresholds, n_boot=1000, topology=None):
    def costs_of(name, out):
        return sample_costs(conditions[name], topology, out[3], out[4], meta["is_dynamic"])

    clean = outputs(conditions["clean"], meta, thresholds)
    clean_acc = 100 * float((clean[0] == labels).mean())
    clean_costs = costs_of("clean", clean) if topology else None

    groups = {}
    for c in meta["conditions"]:
        key = (c["threat"], c.get("objective", ""), c.get("ber", c.get("rho")))
        groups.setdefault(key, []).append(c["cond"])

    rows = []
    for (threat, objective, level), names in sorted(groups.items()):
        outs = [outputs(conditions[name], meta, thresholds) for name in names]
        samples = [per_sample(clean, out, labels) for out in outs]
        row = dict(threat=threat, objective=objective, level=level, reps=len(names), clean_acc=clean_acc)
        row.update(I_E_realistic=0.0, I_L_realistic=0.0)
        if topology:
            base = clean_costs["realistic"]
            costs = [costs_of(name, out)["realistic"] for name, out in zip(names, outs)]
            energy = [c["energy"].mean() / base["energy"].mean() for c in costs]
            ticks = [c["ticks"].mean() / base["ticks"].mean() for c in costs]
            row["I_E_realistic"] = float(np.mean([squash(r) for r in energy]))
            row["I_L_realistic"] = float(np.mean([squash(r) for r in ticks]))
            row["E_ratio"] = float(np.mean(energy))
        for k in ("acc", "pchange", "corr", "U", "H"):
            row[k], row[k + "_lo"], row[k + "_hi"] = bootstrap_ci([s[k] for s in samples], n_boot=n_boot)
        row["dacc"] = clean_acc - row["acc"]
        row["D_M"], row["drift"] = margin_change(samples)
        row["score"] = aggregate(components(row), W_FAULT if threat == "fault" else W_ATTACK)
        rows.append(row)

    clean_cost = None
    if topology:
        clean_cost = {
            schedule: dict(
                E_uJ=float(c["energy"].mean() * 1e6),
                t_run=float(c["ticks"].mean()),
                lat_us=float(c["ticks"].mean() * T_TICK * 1e6),
            )
            for schedule, c in clean_costs.items()
        }
    return clean_acc, rows, clean_cost


def srs_levels(rows, ber_grid, rho_grid):
    levels = []
    for i, (ber, rho) in enumerate(zip(ber_grid, rho_grid), 1):
        faults = [x["score"] for x in rows if x["threat"] == "fault" and np.isclose(x["level"], ber)]
        attacks = {x["objective"]: x["score"] for x in rows if x["threat"] == "attack" and np.isclose(x["level"], rho)}
        if faults and attacks:
            r, s = faults[0], max(attacks.values())
            levels.append(dict(level=i, ber=ber, rho=rho, R=r, S=attacks, S_worst=s, SRS_worst=srs(r, s)))
    return levels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    ap.add_argument("--thresholds", type=float, nargs=2, help="exit thresholds (default: the learned ones)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    results = {}
    for v in args.variants:
        loaded = load_variant(args.cache_dir, args.arch, with_seed(v, args.seed))
        if loaded is None:
            print(f"== {args.arch} {v}: no cache")
            continue
        labels, meta, conditions = loaded
        thresholds = (args.thresholds or meta["deployed_thresholds"]) if meta["is_dynamic"] else None
        clean_acc, rows, clean_cost = summarize(
            labels, meta, conditions, thresholds, args.n_boot, topology_of(args.arch, meta)
        )
        levels = srs_levels(rows, meta["ber_grid"], meta["rho_grid"])
        results[v] = dict(
            n=len(labels),
            clean_acc=clean_acc,
            thresholds=thresholds,
            clean_cost=clean_cost,
            rows=rows,
            levels=levels,
            train_seed=args.seed,
        )
        print(f"== {args.arch} {v}  N={len(labels)}  accuracy {clean_acc:.2f}%  thresholds {thresholds}")
        for schedule, c in (clean_cost or {}).items():
            print(f"   {schedule:9s} {c['E_uJ']:9.2f} uJ  {c['t_run']:5.1f} ticks")
        for r in rows:
            print(
                f"   {r['threat']:6s} {r['objective']:9s} {r['level']:7g} x{r['reps']:<2d} "
                f"acc {r['acc']:6.2f} [{r['acc_lo']:6.2f}, {r['acc_hi']:6.2f}]  D_A {r['pchange']:6.2f}  "
                f"D_M {r['D_M']:6.2f}  I_E {r['I_E_realistic']:5.2f}  I_L {r['I_L_realistic']:5.2f}  "
                f"U {r['U']:5.2f}  H {r['H']:5.2f}  score {r['score']:6.2f}"
            )
        for x in levels:
            print(
                f"   L{x['level']} (BER {x['ber']:g}, rho {x['rho']:g})  R {x['R']:6.2f}  "
                f"S_worst {x['S_worst']:6.2f}  SRS {x['SRS_worst']:6.2f}"
            )
    if args.json_out:
        write_json(args.json_out, results)


if __name__ == "__main__":
    main()
