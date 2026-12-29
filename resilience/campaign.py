import argparse
import hashlib
import importlib
import json
import os
import sys
import time
import zlib

import numpy as np
import snntorch as snn
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

from attack import worst_of_k
from fault_inject import (
    inject_fp32,
    inject_int8,
    inject_int8_simulated,
    quantize_weights_inplace,
    restore_fp32,
    restore_int8,
    snapshot_fp32,
    snapshot_int8,
)
from protocol import splits
from registry import entry_for, load
from replay import route

NEVER = 2.0
ENC_SEED = 12345
DATASET = {"mlp": "mnist", "lenet": "mnist", "alexnet": "cifar10"}
BER_GRID = {"mlp": "mlp8_mnist", "lenet": "lenet5_mnist", "alexnet": "alexnet_cifar10"}
FINAL_LAYER = {"mlp": "fc8", "lenet": "fc3", "alexnet": "fc3"}
FAULT_MODEL = {
    "fp32": (snapshot_fp32, inject_fp32, restore_fp32),
    "int8": (snapshot_int8, inject_int8, restore_int8),
    "int8_simulated": (snapshot_fp32, inject_int8_simulated, restore_fp32),
}


def stable_seed(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, content):
    with open(path + ".tmp", "w") as f:
        json.dump(content, f, indent=1)
    os.replace(path + ".tmp", path)


def encode(spec, images, T):
    if not spec.is_spiking:
        return images
    encoder = importlib.import_module(f"models.quantized_snn_{spec.arch}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(ENC_SEED)
        return encoder.encode_poisson(images.cpu(), T)


class Probe:
    def __init__(self, model, arch, dynamic):
        self.lifs = [m for m in model.modules() if isinstance(m, snn.Leaky)]
        self.heads = [model.exit1, model.exit2, getattr(model, FINAL_LAYER[arch])] if dynamic else []

    def __enter__(self):
        self.order = []
        self.spikes = [[] for _ in self.lifs]
        self.head_out = [[] for _ in self.heads]
        self.hooks = [m.register_forward_hook(self._spike_hook(i)) for i, m in enumerate(self.lifs)]
        self.hooks += [m.register_forward_hook(self._head_hook(i)) for i, m in enumerate(self.heads)]
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()

    def _spike_hook(self, i):
        def hook(module, inputs, out):
            s = out[0] if isinstance(out, tuple) else out
            if not self.spikes[i]:
                self.order.append(i)
            self.spikes[i].append((s > 0).flatten(1).sum(1).to(torch.int32).cpu())

        return hook

    def _head_hook(self, i):
        def hook(module, inputs, out):
            o = out.dequantize() if out.is_quantized else out
            self.head_out[i].append(o.detach().float().cpu())

        return hook


def tick_stats(logits, decay, temperature):
    acc = None
    preds, p1s, p2s = [], [], []
    for z in logits:
        acc = z.clone() if acc is None else acc * decay + z
        top = torch.softmax(acc / temperature, dim=1).topk(2, dim=1)
        preds.append(top.indices[:, 0])
        p1s.append(top.values[:, 0])
        p2s.append(top.values[:, 1])
    return torch.stack(preds).to(torch.int16), torch.stack(p1s), torch.stack(p2s), acc


def merge_batches(chunks, labels):
    def tick_major(key):
        return key in ("spikes", "in_spikes") or key.endswith(("_pred", "_p1", "_p2"))

    out = {k: torch.cat([c[k] for c in chunks], dim=-1 if tick_major(k) else 0) for k in chunks[0]}
    p = torch.softmax(out.pop("final_logits"), dim=1)
    top = p.topk(2, dim=1)
    out["f_pred"] = top.indices[:, 0].to(torch.int16)
    out["f_p1"], out["f_p2"] = top.values[:, 0], top.values[:, 1]
    out["f_ptrue"] = p[torch.arange(labels.numel()), labels]
    return {k: v.numpy() for k, v in out.items()}


@torch.no_grad()
def recorded_forward(spec, inputs, labels, device, batch_size):
    model = spec.model
    chunks = []
    for s in range(0, labels.numel(), batch_size):
        y = labels[s : s + batch_size]
        x = (inputs[:, s : s + batch_size] if spec.is_spiking else inputs[s : s + batch_size]).to(device)
        rec = {}
        with Probe(model, spec.arch, spec.is_dynamic) as probe:
            out = model(x)
        if not spec.is_dynamic:
            rec["final_logits"] = (out.sum(dim=0) if spec.is_spiking else out).float().cpu()
        if spec.is_spiking:
            if any(len(ticks) != x.shape[0] for ticks in probe.spikes):
                raise RuntimeError("a spiking layer did not run at every tick")
            rec["spikes"] = torch.stack([torch.stack(probe.spikes[i]) for i in probe.order], 1)
            rec["in_spikes"] = (x > 0).flatten(2).sum(2).to(torch.int32).cpu()
        if spec.is_dynamic:
            temperatures = [float(model.temperature1), float(model.temperature2), 1.0]
            for e, (logits, temp) in enumerate(zip(probe.head_out, temperatures), 1):
                pred, p1, p2, acc = tick_stats(logits, float(model.accum_decay), temp)
                if e == 3:
                    rec["final_logits"] = acc
                    continue
                rec[f"e{e}_pred"], rec[f"e{e}_p1"], rec[f"e{e}_p2"] = pred, p1, p2
                rec[f"e{e}_ptrue"] = torch.softmax(acc / temp, 1)[torch.arange(len(y)), y]
        chunks.append(rec)
    return merge_batches(chunks, labels)


def load_subset(arch, per_class, split="test"):
    from data_loader import get_data_loaders

    dataset, exclude, seed = DATASET[arch], [], 0
    _, loader, test_loader = get_data_loaders(augment=False)
    if split == "val" and arch != "alexnet":
        name = f"{dataset}_val_res{per_class}pc_seed0"
        order = "validation_loader order (MNIST train, seed-42 permutation, first 10%)"
    else:
        loader = test_loader
        name, order = f"{dataset}_test_res{per_class}pc_seed0", "test_loader order"
        if split == "val":
            test_name = f"{dataset}_test_res100pc_seed0"
            exclude, seed = splits.load_subset(test_name)[0], 1
            name = f"{dataset}_heldout{per_class}pc_disjoint_from_res100pc_seed1"
            order += f"; disjoint from {test_name}"
    xs, ys = zip(*loader)
    images, labels = torch.cat(xs), torch.cat(ys)
    if not splits.exists(name):
        pool = np.setdiff1d(np.arange(len(labels)), exclude)
        picked = pool[splits.stratified_pick(labels.numpy()[pool], per_class, seed)]
        meta = dict(dataset=dataset, indexes=order, per_class=per_class, n_test=len(labels))
        splits.save_subset(name, picked, meta)
    indices, digest, _ = splits.load_subset(name)
    indices = torch.as_tensor(indices)
    return images[indices], labels[indices], name, digest


class ConditionCache:
    def __init__(self, folder, signature):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "_signature.json")
        if not os.path.exists(path):
            write_json(path, signature)
        elif read_json(path) != json.loads(json.dumps(signature)):
            raise SystemExit(f"{folder} holds conditions from a run with different settings")

    def get(self, name):
        path = os.path.join(self.folder, name)
        if not (os.path.exists(path + ".npz") and os.path.exists(path + ".json")):
            return None
        with np.load(path + ".npz") as z:
            return {k: z[k] for k in z.files}, read_json(path + ".json")

    def put(self, name, rec, info):
        path = os.path.join(self.folder, name)
        np.savez(path + ".tmp.npz", **rec)
        os.replace(path + ".tmp.npz", path + ".npz")
        write_json(path + ".json", info)


def routed_logits(exits, final, taken):
    logits = final.clone()
    for k, out in enumerate(exits, 1):
        selected = (taken == k).to(logits.device)
        logits[selected] = out[selected]
    return logits


@torch.no_grad()
def routing_agreement(spec, spikes, clean, thresholds, device, batch_size):
    online = dict(exit=[], tick=[], pred=[])
    for s in range(0, spikes.shape[1], batch_size):
        exits, final, taken = spec.model(spikes[:, s : s + batch_size].to(device))
        online["exit"].append(taken.cpu())
        online["tick"].append(spec.model.last_exit_timesteps.cpu())
        online["pred"].append(routed_logits(exits, final, taken).argmax(1).cpu())
    replayed = route(clean, thresholds)
    return {k: float((replayed[k] == torch.cat(v).numpy()).mean()) for k, v in online.items()}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["mlp", "lenet", "alexnet"])
    ap.add_argument("--variant", required=True, choices=["ann", "ann_int8", "qsnn", "qdsnn"])
    ap.add_argument("--seed", type=int, default=0, help="training seed of the checkpoint")
    ap.add_argument(
        "--split", choices=["test", "val"], default="test", help="val: held-out images for policy selection"
    )
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--realisations", type=int, default=10, help="fault realisations per bit error rate")
    ap.add_argument("--attack-seeds", type=int, default=5)
    ap.add_argument("--attack-k", type=int, default=8, help="random masks per attack, each with two polarities")
    ap.add_argument("--parts", nargs="*", choices=["clean", "faults", "misclass", "cost", "premature"])
    ap.add_argument("--bers", type=float, nargs="*", help="bit error rates outside the default grid (needs --tag)")
    ap.add_argument("--tag", help="suffix of the cache name")
    ap.add_argument("--bs", type=int, default=250)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "cache"))
    ap.add_argument("--smoke", action="store_true", help="40 images and one repetition")
    ap.add_argument("--force", action="store_true", help="recompute an existing cache")
    args = ap.parse_args()
    if args.bers is not None and not args.tag:
        ap.error("--bers needs --tag")
    args.out_dir = os.path.abspath(args.out_dir)
    return args


def cache_name(args):
    parts = [args.arch, args.variant]
    if args.seed:
        parts.append(f"seed{args.seed}")
    if args.split == "val":
        parts.append("val")
    if args.tag:
        parts.append(args.tag)
    if args.smoke:
        parts.append("smoke")
    return "_".join(parts) + ("__" + "-".join(args.parts) if args.parts else "")


def main():
    args = parse_args()
    start = time.time()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    base = "ann" if args.variant == "ann_int8" else args.variant
    spec = load(args.arch, base, seed=args.seed)
    if args.variant == "ann_int8":
        quantize_weights_inplace(spec.model)
        spec.weights = "int8_simulated"
    use_gpu = torch.cuda.is_available() and spec.weights != "int8"
    device = torch.device("cuda" if use_gpu else "cpu")
    spec.model.to(device).eval()
    deployed, T = spec.thresholds, spec.T or 1

    grids = read_json(os.path.join(ROOT, "protocol", "grids.json"))
    ber_grid = args.bers if args.bers is not None else grids["ber"][BER_GRID[args.arch]]
    rho_grid = grids["rho"]
    n_faults, n_attacks = args.realisations, args.attack_seeds
    images, labels, subset_name, subset_hash = load_subset(args.arch, args.per_class, args.split)
    if args.smoke:
        images, labels, n_faults, n_attacks = images[:40], labels[:40], 1, 1
        ber_grid, rho_grid = ber_grid[-1:], rho_grid[-1:]
    print(f"{spec} variant={args.variant} device={device} N={labels.numel()} subset={subset_name}", flush=True)

    def run(x):
        return recorded_forward(spec, encode(spec, x, T), labels, device, args.bs)

    def wanted(part):
        return args.parts is None or part in args.parts

    stem = cache_name(args)
    final = os.path.join(args.out_dir, stem)
    ckpt = entry_for(args.arch, base, args.seed)["ckpt"]
    settings = dict(
        checkpoint_sha256=sha256_file(ckpt),
        subset_hash=subset_hash,
        realisations=n_faults,
        attack_seeds=n_attacks,
        attack_k=args.attack_k,
        parts=args.parts,
    )
    if os.path.exists(final + ".json") and os.path.exists(final + ".npz") and not args.force:
        previous = read_json(final + ".json")
        if any(previous.get(k) != v for k, v in settings.items()):
            raise SystemExit(f"{final}.json was made with different settings; move it away or pass --force")
        print(f"{stem} is already complete")
        return
    signature = dict(
        settings,
        arch=args.arch,
        variant=args.variant,
        subset=subset_name,
        smoke=args.smoke,
        T=T,
        ber_grid=ber_grid,
        rho_grid=rho_grid,
    )
    cache = ConditionCache(os.path.join(args.out_dir, "partial", stem), signature)
    store, conditions = {}, []

    def record(name, compute, **info):
        cached = cache.get(name)
        if cached is None:
            rec, extra = compute()
            info.update(extra)
            cache.put(name, rec, info)
        else:
            rec, info = cached
        store.update({f"{name}__{k}": v for k, v in rec.items()})
        conditions.append(dict(cond=name, **info))
        accuracy = "" if spec.is_dynamic else f" acc {100 * (rec['f_pred'] == labels.numpy()).mean():.2f}"
        print(f"  {name}{accuracy}{' (resumed)' if cached else ''}", flush=True)

    if spec.is_dynamic:
        spec.model.prepare_for_inference(confidence_thresholds=[NEVER, NEVER])
    clean = run(images)
    previous = cache.get("clean")
    if previous is not None:
        predictions = ("f_pred", "e1_pred", "e2_pred") if spec.is_dynamic else ("f_pred",)
        same = all(np.array_equal(previous[0][k], clean[k]) for k in predictions)
        if not (same and np.allclose(previous[0]["f_p1"], clean["f_p1"], atol=1e-6)):
            raise SystemExit(f"the clean run differs from the one stored in {cache.folder}")
    record("clean", lambda: (clean, {}))

    agreement = None
    if spec.is_dynamic:
        spec.model.prepare_for_inference(confidence_thresholds=deployed)
        agreement = routing_agreement(spec, encode(spec, images, T), clean, deployed, device, args.bs)
        if min(agreement.values()) < 0.999:
            raise SystemExit(f"offline replay does not reproduce online routing: {agreement}")
        spec.model.prepare_for_inference(confidence_thresholds=[NEVER, NEVER])

    stream = "" if args.split == "test" else "val-"
    take_snapshot, inject, restore = FAULT_MODEL[spec.weights]
    snapshot = take_snapshot(spec.model)
    for ber in ber_grid if wanted("faults") else []:
        for r in range(n_faults):
            seed = stable_seed(stream + "fault", args.arch, args.variant, ber, r)

            def faulty(ber=ber, seed=seed):
                flips = inject(spec.model, ber, np.random.default_rng(seed), snapshot)
                try:
                    return run(images), dict(flips=int(flips))
                finally:
                    restore(snapshot)

            record(f"fault_{ber:.0e}_r{r}", faulty, threat="fault", ber=ber, rep=r, seed=seed)

    objectives = ["misclass", "cost", "premature"] if spec.is_dynamic else ["misclass", "cost"]
    objectives = [o for o in (objectives if spec.is_spiking else ["misclass"]) if wanted(o)]
    for objective in objectives:
        for rho in rho_grid:
            for s in range(n_attacks):
                seed = stable_seed(stream + "attack", objective, args.arch, args.variant, rho, s)

                def attacked(objective=objective, rho=rho, seed=seed):
                    rng = np.random.default_rng(seed)
                    adversarial = worst_of_k(images, labels, rho, rng, args.attack_k, run, objective, spec.is_dynamic)
                    return run(adversarial), {}

                record(
                    f"attack_{objective}_{rho:g}_s{s}",
                    attacked,
                    threat="attack",
                    objective=objective,
                    rho=rho,
                    rep=s,
                    seed=seed,
                    queries=2 * args.attack_k + 1,
                )

    np.savez_compressed(final + ".tmp.npz", labels=labels.numpy(), **store)
    os.replace(final + ".tmp.npz", final + ".npz")
    meta = dict(
        signature,
        train_seed=args.seed,
        n=int(labels.numel()),
        is_spiking=spec.is_spiking,
        is_dynamic=spec.is_dynamic,
        deployed_thresholds=deployed,
        replay_check=agreement,
        n_params=spec.n_params,
        n_bits=spec.n_bits,
        checkpoint=ckpt,
        objectives=objectives,
        enc_seed=ENC_SEED,
        accum_decay=float(spec.model.accum_decay) if spec.is_dynamic else None,
        device=str(device),
        torch=torch.__version__,
        seconds=round(time.time() - start, 1),
        conditions=conditions,
    )
    write_json(final + ".json", meta)
    print(f"saved {final}.npz ({len(conditions)} conditions, {meta['seconds']} s)")


if __name__ == "__main__":
    main()
