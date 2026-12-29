import argparse
import os

import numpy as np

from analyze import CACHE, RESULTS, fault_levels, load_extended, topology_of, with_seed, write_json
from cost import sample_costs
from protocol.stats import paired_bootstrap_diff
from replay import route


def fixed_exit(rec, exit_, tick):
    n = rec["f_pred"].shape[0]
    pred = rec["f_pred"] if exit_ == 3 else rec[f"e{exit_}_pred"][tick - 1]
    return pred, np.full(n, exit_), np.full(n, tick)


def routed(rec, thresholds):
    r = route(rec, thresholds)
    return r["pred"], r["exit"], r["tick"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--thresholds", type=float, nargs=2, help="exit thresholds (default: the learned ones)")
    ap.add_argument("--extensions", nargs="*", default=["hiber", "hiber2"], help="tags of the campaigns at higher BER")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    labels, meta, conditions = load_extended(args.cache_dir, args.arch, with_seed("qdsnn", args.seed), args.extensions)
    thresholds, T = args.thresholds or meta["deployed_thresholds"], int(meta["T"])
    topology = topology_of(args.arch, meta)

    def energy(rec, policy):
        return float(sample_costs(rec, topology, policy[1], policy[2], True)["realistic"]["energy"].mean() * 1e6)

    def accuracy(policy):
        return float((policy[0] == labels).mean() * 100)

    clean = conditions["clean"]
    budget = energy(clean, routed(clean, thresholds)) * (1 + 1e-9)
    choices = [(e, t) for e in (1, 2) for t in range(1, T + 1)] + [(3, T)]
    affordable = [c for c in choices if energy(clean, fixed_exit(clean, *c)) <= budget] or [(1, 1)]
    fixed = max(affordable, key=lambda c: accuracy(fixed_exit(clean, *c)))
    print(
        f"== {args.arch} seed {args.seed}: thresholds {thresholds}, best fixed policy exit {fixed[0]} at tick {fixed[1]}"
    )

    policies = dict(
        routed=lambda rec: routed(rec, thresholds),
        final=lambda rec: fixed_exit(rec, 3, T),
        exit1=lambda rec: fixed_exit(rec, 1, T),
        fixed=lambda rec: fixed_exit(rec, *fixed),
    )
    levels = []
    for ber, names in {0.0: ["clean"], **fault_levels(meta)}.items():
        hits, energies = {}, {}
        for policy, apply in policies.items():
            decisions = [(conditions[name], apply(conditions[name])) for name in names]
            hits[policy] = np.stack([100.0 * (d[0] == labels) for _, d in decisions])
            energies[policy] = float(np.mean([energy(rec, d) for rec, d in decisions]))
        level = dict(ber=ber, acc={k: float(v.mean()) for k, v in hits.items()}, E_uJ=energies)
        for other in ("fixed", "final"):
            diff, low, high, p = paired_bootstrap_diff(hits["routed"], hits[other], n_boot=args.n_boot)
            level[f"routed_minus_{other}"] = dict(diff=diff, lo=low, hi=high, p=p)
        levels.append(level)
        gain = level["routed_minus_fixed"]
        print(
            f"   BER {ber:7.0e}  "
            + "  ".join(f"{k} {level['acc'][k]:6.2f} ({energies[k]:.1f} uJ)" for k in policies)
            + f"  routed-fixed {gain['diff']:+.2f} [{gain['lo']:+.2f}, {gain['hi']:+.2f}]"
        )
    write_json(
        args.json_out or os.path.join(RESULTS, f"adaptation_{args.arch}_seed{args.seed}.json"),
        dict(arch=args.arch, seed=args.seed, thresholds=thresholds, fixed_policy=list(fixed), levels=levels),
    )


if __name__ == "__main__":
    main()
