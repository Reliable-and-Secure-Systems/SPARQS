import argparse
import os

import numpy as np

from analyze import CACHE, RESULTS, VARIANTS, fault_levels, load_extended, outputs, with_seed, write_json

TARGETS = (5.0, 10.0, 20.0)


def expected_calibration_error(confidence, correct, bins=15):
    index = np.clip(np.digitize(confidence, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    error = 0.0
    for b in np.unique(index):
        members = index == b
        error += members.mean() * abs(correct[members].mean() - confidence[members].mean())
    return 100 * error


def auroc(score, positive):
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return 100 * (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def confidence_stats(pred, confidence, labels, threshold):
    correct = pred == labels
    known = np.isfinite(confidence)
    filled = np.where(known, confidence, 0.0)
    return dict(
        acc=100 * correct.mean(),
        conf=100 * confidence[known].mean() if known.any() else np.nan,
        ECE=expected_calibration_error(filled, correct),
        AUROC=auroc(filled, correct),
        CI09=100 * (~correct & (filled >= 0.9)).mean(),
        CIth=100 * (~correct & (filled >= threshold)).mean(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--extensions", nargs="*", default=["hiber", "hiber2"], help="tags of the campaigns at higher BER")
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    campaigns = {
        v: load_extended(args.cache_dir, args.arch, with_seed(v, args.seed), args.extensions) for v in VARIANTS
    }
    learned = campaigns["qdsnn"][1]["deployed_thresholds"]
    results = {}
    for variant, campaign in campaigns.items():
        if campaign is None:
            continue
        labels, meta, conditions = campaign
        rows = {}
        for ber, names in {0.0: ["clean"], **fault_levels(meta)}.items():
            outs = [outputs(conditions[name], meta, learned) for name in names]
            stats = [confidence_stats(out[0], out[1], labels, learned[0]) for out in outs]
            rows[ber] = {k: float(np.nanmean([s[k] for s in stats])) for k in stats[0]}
        for row in rows.values():
            row["dacc"] = rows[0.0]["acc"] - row["acc"]
        results[variant] = rows

    def report(label, row):
        print(
            f"   {label:22s} acc {row['acc']:6.2f}  conf {row['conf']:6.2f}  ECE {row['ECE']:6.2f}  "
            f"AUROC {row['AUROC']:6.2f}  wrong with conf >= 0.9 {row['CI09']:6.2f}"
        )

    print(f"== {args.arch} seed {args.seed}: common bit error rates")
    for variant, rows in results.items():
        for ber, row in rows.items():
            report(f"{variant} {ber:.0e}", row)
    print("   matched accuracy loss")
    matched = {}
    for target in TARGETS:
        for variant, rows in results.items():
            ber = min((b for b in rows if b > 0), key=lambda b: abs(rows[b]["dacc"] - target))
            reached = bool(abs(rows[ber]["dacc"] - target) <= 0.5 * target)
            matched.setdefault(str(target), {})[variant] = dict(rows[ber], ber=ber, reached=reached)
            report(f"{variant} {target:g} pp" + ("" if reached else " (n/a)"), rows[ber])
    write_json(
        args.json_out or os.path.join(RESULTS, f"confidence_{args.arch}_seed{args.seed}.json"),
        dict(arch=args.arch, seed=args.seed, qdsnn_thresholds=learned, variants=results, matched=matched),
    )


if __name__ == "__main__":
    main()
