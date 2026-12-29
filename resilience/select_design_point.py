import argparse
import itertools
import os

import numpy as np

from analyze import CACHE, RESULTS, load_variant, srs_levels, summarize, topology_of, write_json
from metrics import phi

ACC_TOLERANCE = 0.5
GRID = np.round(np.arange(0.30, 0.951, 0.05), 4)


def evaluate(campaign, thresholds, topology):
    labels, meta, conditions = campaign
    acc, rows, cost = summarize(labels, meta, conditions, thresholds, 1, topology)
    levels = srs_levels(rows, meta["ber_grid"], meta["rho_grid"])
    scores = [x["SRS_worst"] for x in levels]
    return dict(
        thresholds=[float(t) for t in thresholds],
        acc=acc,
        E_uJ=cost["realistic"]["E_uJ"],
        t_run=cost["realistic"]["t_run"],
        E_ctrl1_uJ=cost["ctrl1"]["E_uJ"],
        R=[x["R"] for x in levels],
        S_worst=[x["S_worst"] for x in levels],
        SRS=scores,
        SRS_mean=float(np.mean(scores)),
        acc_fault=[r["acc"] for r in rows if r["threat"] == "fault"],
    )


def figure_of_merit(point, ref):
    reference = dict(acc=ref["acc"], srs=ref["SRS_mean"], energy=ref["E_uJ"], latency=ref["t_run"])
    return phi(point["acc"], point["SRS_mean"], point["E_uJ"], point["t_run"], reference)


def is_feasible(point, ref):
    return (
        point["acc"] >= ref["acc"] - ACC_TOLERANCE
        and all(a <= b + 1e-9 for a, b in zip(point["R"], ref["R"]))
        and all(a <= b + 1e-9 for a, b in zip(point["S_worst"], ref["S_worst"]))
    )


def report(name, point):
    print(
        f"  {name:13s} {point['thresholds']}  acc {point['acc']:.2f}  E {point['E_uJ']:.2f} uJ  "
        f"{point['t_run']:.2f} ticks  SRS {np.round(point['SRS'], 2).tolist()}  Phi {point['phi']:.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    val = load_variant(args.cache_dir, args.arch, "qdsnn_val")
    test = load_variant(args.cache_dir, args.arch, "qdsnn")
    if val is None or test is None:
        raise SystemExit("the validation and the test campaign of the QDSNN are needed")
    topology = topology_of(args.arch, val[1])
    learned = val[1]["deployed_thresholds"]

    ref = evaluate(val, learned, topology)
    ref["phi"] = 1.0
    candidates = []
    for thresholds in itertools.product(GRID, GRID):
        point = evaluate(val, thresholds, topology)
        point["phi"] = figure_of_merit(point, ref)
        point["feasible"] = is_feasible(point, ref)
        candidates.append(point)
    feasible = [p for p in candidates if p["feasible"] and p["phi"] > 1.0]
    selected = max(feasible, key=lambda p: p["phi"]) if feasible else ref
    unconstrained = max(candidates, key=lambda p: p["phi"])
    print(f"== {args.arch}: {len(candidates)} policies on the validation subset")
    for name, point in (("learned", ref), ("selected", selected), ("unconstrained", unconstrained)):
        report(name, point)

    on_test = dict(deployed=evaluate(test, learned, topology))
    on_test["selected"] = evaluate(test, selected["thresholds"], topology)
    for point in on_test.values():
        point["phi"] = figure_of_merit(point, on_test["deployed"])
    print("   test subset")
    for name, point in on_test.items():
        report(name, point)

    write_json(
        args.json_out or os.path.join(RESULTS, f"design_points_{args.arch}.json"),
        dict(
            val=dict(
                deployed=ref,
                selected=selected,
                unconstrained=unconstrained,
                n_candidates=len(candidates),
                n_feasible=sum(p["feasible"] for p in candidates),
                candidates=candidates,
            ),
            test=on_test,
            acc_tol=ACC_TOLERANCE,
        ),
    )


if __name__ == "__main__":
    main()
