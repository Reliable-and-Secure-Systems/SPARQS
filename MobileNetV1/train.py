import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
import data as D
import models as M


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, dataset, part, device, all_exits, max_batches=None):
    model.eval()
    hits, n = 0, 0
    for x, y in D.batches(dataset, part, 500, device, max_batches=max_batches):
        outs = model.forward_all(x) if all_exits else [model(x)]
        hits = hits + np.array([(o.argmax(1) == y).sum().item() for o in outs])
        n += y.numel()
    return (100.0 * hits / n).tolist()


def build_optimizer(model, hp):
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    weights = [p for name, p in trainable if not name.endswith("lambda_param")]
    thresholds = [p for name, p in trainable if name.endswith("lambda_param")]
    groups = [dict(params=weights)]
    if thresholds:
        groups.append(dict(params=thresholds, weight_decay=0.0))
    optimizer = torch.optim.SGD(
        groups, lr=hp["lr"], momentum=C.MOMENTUM, weight_decay=hp["weight_decay"], nesterov=True
    )
    warmup = hp["warmup"]
    cosine_epochs = max(1, hp["epochs"] - warmup)
    if not warmup:
        return optimizer, CosineAnnealingLR(optimizer, T_max=cosine_epochs)
    ramp = LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
    cosine = CosineAnnealingLR(optimizer, T_max=cosine_epochs)
    return optimizer, SequentialLR(optimizer, [ramp, cosine], milestones=[warmup])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", choices=["relu", "qcfs"], required=True)
    ap.add_argument("--stage", choices=["backbone", "exits"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="one epoch with three batches")
    args = ap.parse_args()
    hp = dict(C.TRAIN[args.stage])
    if args.epochs:
        hp["epochs"] = args.epochs
    max_batches = None
    if args.smoke:
        hp.update(epochs=1, batch_size=32)
        max_batches = 3

    seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suffix = "_smoke" if args.smoke else ""
    out = C.run_dir(args.act, args.stage, args.seed) + suffix
    os.makedirs(out, exist_ok=True)
    best_path, last_path = os.path.join(out, "best.pth"), os.path.join(out, "last.pth")

    dataset = D.MNIST()
    model = M.MobileNetV1(args.act).to(device)
    exits_only = args.stage == "exits"
    if exits_only:
        source = os.path.join(C.run_dir(args.act, "backbone", args.seed) + suffix, "best.pth")
        trained = torch.load(source, map_location="cpu", weights_only=False)["model"]
        prefix = "backbone."
        model.backbone.load_state_dict({k[len(prefix) :]: v for k, v in trained.items() if k.startswith(prefix)})
        model.freeze_backbone()
    else:
        for p in model.exits.parameters():
            p.requires_grad_(False)
    optimizer, scheduler = build_optimizer(model, hp)

    first_epoch, best = 0, -1.0
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["sched"])
        first_epoch, best = ck["epoch"] + 1, ck["best"]

    meta = dict(hp=hp, dataset_hash=dataset.dataset_hash, split_hash=dataset.split_hash, torch=torch.__version__)
    log_path = os.path.join(out, "log.csv")
    if first_epoch == 0:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_acc", "seconds"])
    for epoch in range(first_epoch, hp["epochs"]):
        model.train()
        start, loss_sum, hits, n = time.time(), 0.0, 0, 0
        stream = D.batches(dataset, "train", hp["batch_size"], device, args.seed, epoch, max_batches)
        for x, y in stream:
            x = D.random_shift(x, C.SHIFT_PAD)
            outs = model.forward_all(x)[:-1] if exits_only else [model(x)]
            loss = sum(F.cross_entropy(o, y) for o in outs)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.numel()
            hits += (outs[-1].argmax(1) == y).sum().item()
            n += y.numel()
        scheduler.step()

        val = evaluate(model, dataset, "val", device, exits_only, max_batches)
        score = float(np.mean(val[:-1])) if exits_only else val[-1]
        row = [epoch, f"{loss_sum / n:.4f}", f"{100 * hits / n:.2f}", " ".join(f"{v:.2f}" for v in val)]
        row.append(f"{time.time() - start:.0f}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print("epoch", *row, flush=True)
        ck = dict(
            model=model.state_dict(),
            opt=optimizer.state_dict(),
            sched=scheduler.state_dict(),
            epoch=epoch,
            best=max(best, score),
            args=vars(args),
            meta=meta,
        )
        if score > best:
            best = score
            torch.save(ck, best_path)
        torch.save(ck, last_path)

    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    summary = dict(
        meta,
        args=vars(args),
        best_epoch=ck["epoch"],
        val_acc=evaluate(model, dataset, "val", device, exits_only, max_batches),
        test_acc=evaluate(model, dataset, "test", device, exits_only, max_batches),
    )
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"best epoch {ck['epoch']}: val {summary['val_acc']}, test {summary['test_acc']}")


if __name__ == "__main__":
    main()
