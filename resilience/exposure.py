import argparse
import os

import numpy as np

from analyze import CACHE, RESULTS, fault_levels, load_variant, with_seed, write_json
from replay import route

PATH_WEIGHTS = {
    "mlp": (3_252_224, 13_748_224, 32_270_336),
    "lenet": (210, 2_770, 61_690),
    "alexnet": (143_040, 1_732_288, 35_917_504),
    "mnist_mobilenetv1": (140_928, 1_628_544, 3_225_472),
}
ANN_WEIGHTS = {"mlp": 32_219_136, "lenet": 61_470, "alexnet": 35_845_824, "mnist_mobilenetv1": 3_194_752}


def exposed_fraction(rec, thresholds, arch):
    exits = route(rec, thresholds)["exit"]
    weights = np.array(PATH_WEIGHTS[arch], float)
    return float(weights[exits - 1].mean() / weights[-1]), [float(np.mean(exits == k)) for k in (1, 2, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--json-out", default=os.path.join(RESULTS, "exposure.json"))
    args = ap.parse_args()
    results = {}
    for arch, path_weights in PATH_WEIGHTS.items():
        for seed in (0, 1, 2):
            campaign = load_variant(args.cache_dir, arch, with_seed("qdsnn", seed))
            if campaign is None:
                continue
            _, meta, conditions = campaign
            thresholds = meta["deployed_thresholds"]
            stored_bits, ann_bits = path_weights[-1] * 8, ANN_WEIGHTS[arch] * 32
            fraction, exits = exposed_fraction(conditions["clean"], thresholds, arch)
            under_faults = {
                f"{ber:.0e}": np.mean([exposed_fraction(conditions[c], thresholds, arch)[0] for c in names])
                for ber, names in fault_levels(meta).items()
            }
            results[f"{arch}_seed{seed}"] = dict(
                thresholds=thresholds,
                stored_bits_incl_heads=stored_bits,
                phi=fraction,
                exit_frac=exits,
                X_bits=stored_bits * fraction,
                fp32_ann_bits=ann_bits,
                reduction_vs_fp32=ann_bits / (stored_bits * fraction),
                reduction_vs_qsnn=1 / fraction,
                phi_under_faults=under_faults,
            )
            print(
                f"{arch} seed {seed}: phi {fraction:.3f}, exposed {stored_bits * fraction:,.0f} of {stored_bits:,} bits, "
                f"{ann_bits / (stored_bits * fraction):.1f}x below the FP32 ANN"
            )
    write_json(args.json_out, results)


if __name__ == "__main__":
    main()
