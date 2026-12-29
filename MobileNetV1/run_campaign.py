import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[1:1] = [os.path.join(ROOT, "resilience"), ROOT]

import config as C
import data as D
from attack import worst_of_k
from campaign import merge_batches, read_json, sha256_file, stable_seed, tick_stats, write_json
from convert import load_network
from fault_inject import fp32_weight_tensors, inject_fp32, inject_int8_simulated, restore_fp32
from protocol import splits


@torch.no_grad()
def recorded_forward(model, neurons, variant, images, labels, T, device, batch_size):
    chunks = []
    for s in range(0, labels.numel(), batch_size):
        x, y = images[s : s + batch_size].to(device), labels[s : s + batch_size]
        if variant.startswith("ann"):
            chunks.append(dict(final_logits=model(x).float().cpu()))
            continue
        for _, neuron in neurons:
            neuron.reset()
        ticks = [[out.float().cpu() for out in model.forward_all(x)] for _ in range(T)]
        rec = dict(
            spikes=torch.stack([torch.stack(neuron.trace) for _, neuron in neurons], 1),
            in_spikes=(x > 0).flatten(1).sum(1).to(torch.int32).cpu().expand(T, -1).clone(),
        )
        for e, logits in enumerate(zip(*ticks), 1):
            pred, p1, p2, acc = tick_stats(logits, C.EXIT_DECAY, 1.0)
            if e == 3:
                rec["final_logits"] = acc
            elif variant == "qdsnn":
                rec[f"e{e}_pred"], rec[f"e{e}_p1"], rec[f"e{e}_p2"] = pred, p1, p2
                rec[f"e{e}_ptrue"] = torch.softmax(acc, 1)[torch.arange(len(y)), y]
        chunks.append(rec)
    return merge_batches(chunks, labels)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["ann", "ann_int8", "qsnn", "qdsnn"])
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="training seed of the checkpoint")
    ap.add_argument(
        "--split", choices=["test", "val"], default="test", help="val: held-out images for policy selection"
    )
    ap.add_argument("--realisations", type=int, default=10, help="fault realisations per bit error rate")
    ap.add_argument("--attack-seeds", type=int, default=5)
    ap.add_argument("--attack-k", type=int, default=8, help="random masks per attack, each with two polarities")
    ap.add_argument("--parts", nargs="*", choices=["clean", "faults", "misclass", "cost", "premature"])
    ap.add_argument("--bers", type=float, nargs="*", help="bit error rates outside the default grid (needs --tag)")
    ap.add_argument("--tag", help="suffix of the cache name")
    ap.add_argument("--bs", type=int, default=250)
    ap.add_argument("--smoke", action="store_true", help="40 images and one repetition")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "resilience", "cache"))
    args = ap.parse_args()
    if args.bers is not None and not args.tag:
        ap.error("--bers needs --tag")
    return args


def main():
    args = parse_args()
    start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dynamic, spiking = args.variant == "qdsnn", args.variant in ("qsnn", "qdsnn")
    T = args.T if spiking else 1

    checkpoint = C.snn_checkpoint(args.seed) if spiking else C.ann_checkpoint(args.seed)
    model, neurons = load_network(checkpoint, "qcfs" if spiking else "relu", int8=args.variant != "ann")
    model.to(device)

    dataset = D.MNIST()
    subset_name = C.SPLIT_NAMES["test_res" if args.split == "test" else "val_cal"]
    index, subset_hash, _ = splits.load_subset(subset_name)
    all_images, all_labels, _ = dataset.arrays("test" if args.split == "test" else "train")
    images = D.to_float(torch.from_numpy(all_images[index]))
    labels = torch.from_numpy(all_labels[index])
    grids = read_json(os.path.join(ROOT, "protocol", "grids.json"))
    ber_grid, rho_grid = args.bers or grids["ber"]["mobilenetv1_mnist"], grids["rho"]
    n_faults, n_attacks = args.realisations, args.attack_seeds
    if args.smoke:
        images, labels, n_faults, n_attacks = images[:40], labels[:40], 1, 1
        ber_grid, rho_grid = ber_grid[-1:], rho_grid[-1:]
    print(f"{args.variant} T={T} N={labels.numel()} device={device} subset={subset_name}", flush=True)

    def run(x):
        return recorded_forward(model, neurons, args.variant, x, labels, T, device, args.bs)

    def wanted(part):
        return args.parts is None or part in args.parts

    store, conditions = {}, []

    def record(name, rec, **info):
        store.update({f"{name}__{k}": v for k, v in rec.items()})
        conditions.append(dict(cond=name, **info))
        print(f"  {name} final accuracy {100 * (rec['f_pred'] == labels.numpy()).mean():.2f}", flush=True)

    record("clean", run(images))

    stream = "" if args.split == "test" else "val-"
    identity = (C.PREFIX, C.ARCH, args.variant)
    weights = [p for name, p in fp32_weight_tensors(model) if dynamic or not name.startswith("exits")]
    snapshot = [(p, p.detach().clone()) for p in weights]
    inject = inject_fp32 if args.variant == "ann" else inject_int8_simulated
    for ber in ber_grid if wanted("faults") else []:
        for r in range(n_faults):
            seed = stable_seed(stream + "fault", *identity, ber, r)
            flips = inject(model, ber, np.random.default_rng(seed), snapshot)
            record(f"fault_{ber:.0e}_r{r}", run(images), threat="fault", ber=ber, rep=r, seed=seed, flips=flips)
            restore_fp32(snapshot)

    objectives = ["misclass", "cost", "premature"] if dynamic else ["misclass", "cost"] if spiking else ["misclass"]
    for objective in filter(wanted, objectives):
        for rho in rho_grid:
            for s in range(n_attacks):
                seed = stable_seed(stream + "attack", objective, *identity, rho, s)
                rng = np.random.default_rng(seed)
                adversarial = worst_of_k(images, labels, rho, rng, args.attack_k, run, objective, dynamic)
                info = dict(objective=objective, rho=rho, rep=s, seed=seed, queries=2 * args.attack_k + 1)
                record(f"attack_{objective}_{rho:g}_s{s}", run(adversarial), threat="attack", **info)

    policy = os.path.join(os.path.dirname(checkpoint), "rl_policy.json")
    n_params = sum(p.numel() for p in weights)
    meta = dict(
        arch=f"{C.PREFIX}_{C.ARCH}",
        variant=args.variant,
        train_seed=args.seed,
        split=args.split,
        T=T,
        n=labels.numel(),
        is_spiking=spiking,
        is_dynamic=dynamic,
        deployed_thresholds=read_json(policy)["thresholds"] if dynamic else None,
        encoding="direct",
        n_params=n_params,
        n_bits=n_params * (32 if args.variant == "ann" else 8),
        if_layers=[name for name, _ in neurons],
        subset=subset_name,
        subset_hash=subset_hash,
        checkpoint=os.path.relpath(checkpoint, ROOT),
        checkpoint_sha256=sha256_file(checkpoint),
        parts=args.parts,
        ber_grid=ber_grid,
        rho_grid=rho_grid,
        realisations=n_faults,
        attack_seeds=n_attacks,
        attack_k=args.attack_k,
        accum_decay=C.EXIT_DECAY,
        device=str(device),
        torch=torch.__version__,
        seconds=round(time.time() - start, 1),
        conditions=conditions,
    )
    parts = [C.PREFIX, C.ARCH, args.variant]
    parts += [f"seed{args.seed}"] if args.seed else []
    parts += ["val"] if args.split == "val" else []
    parts += [args.tag] if args.tag else []
    parts += ["smoke"] if args.smoke else []
    stem = "_".join(parts) + ("__" + "-".join(args.parts) if args.parts else "")
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, stem)
    np.savez_compressed(path + ".npz", labels=labels.numpy(), **store)
    write_json(path + ".json", meta)
    print(f"saved {path}.npz ({len(conditions)} conditions, {meta['seconds']} s)")


if __name__ == "__main__":
    main()
