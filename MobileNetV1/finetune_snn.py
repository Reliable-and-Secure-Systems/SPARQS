import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
import data as D
import models as M
from train import seed_all


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u):
        ctx.save_for_backward(u)
        return (u >= 0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad):
        (u,) = ctx.saved_tensors
        return grad * (1.0 - u.abs()).clamp(min=0.0)


class TrainableIF(M.QCFS):
    def forward(self, z):
        z = z.view(self.T, -1, *z.shape[1:])
        threshold = self.threshold
        v, out = (threshold / 2).expand_as(z[0]), []
        for x in z:
            v = v + x
            spikes = Spike.apply(v / threshold - 1.0)
            v = v - spikes * threshold
            out.append(spikes * threshold)
        return torch.cat(out)


def leaky_readout(logits, T):
    acc, out = 0.0, []
    for z in logits.view(T, -1, logits.shape[-1]):
        acc = C.EXIT_DECAY * acc + z
        out.append(acc)
    return torch.stack(out)


def spiking_forward(model, x, T, final_only):
    repeated = x.repeat(T, 1, 1, 1)
    outs = [model(repeated)] if final_only else model.forward_all(repeated)
    return [leaky_readout(o, T) for o in outs]


@torch.no_grad()
def evaluate(model, dataset, part, T, device, final_only, max_batches=None):
    model.eval()
    hits, n = None, 0
    for x, y in D.batches(dataset, part, 250, device, max_batches=max_batches):
        batch = [(a[-1].argmax(1) == y).sum().item() for a in spiking_forward(model, x, T, final_only)]
        hits = batch if hits is None else [a + b for a, b in zip(hits, batch)]
        n += len(y)
    return [100.0 * h / n for h in hits]


@torch.no_grad()
def reset_heads(model, dataset, T, seed, device, max_batches):
    for head in model.exits:
        head.bn.reset_parameters()
        head.bn.momentum = None
        torch.nn.init.normal_(head.fc.weight, 0, 0.01)
        torch.nn.init.zeros_(head.fc.bias)
    model.train()
    for x, _ in D.batches(dataset, "train", 250, device, seed, max_batches=max_batches or 40):
        spiking_forward(model, x, T, False)
    for head in model.exits:
        head.bn.running_var.clamp_(min=float(head.bn.running_var.mean()))


def train_stage(model, dataset, stage, params, epochs, args, device, max_batches):
    final_only = stage == "backbone"
    optimizer = torch.optim.Adam(params, lr=C.FINETUNE["lr"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    best, best_state, history = -1.0, None, []
    for epoch in range(epochs):
        model.train()
        if not final_only:
            for head in model.exits:
                head.bn.eval()
        start, loss_sum, n = time.time(), 0.0, 0
        for x, y in D.batches(dataset, "train", args.bs, device, args.seed, epoch, max_batches):
            x = D.random_shift(x, C.SHIFT_PAD)
            outs = spiking_forward(model, x, args.T, final_only)
            outs = outs if final_only else outs[:-1]
            targets = y.repeat(args.T)
            loss = sum(F.cross_entropy(o.flatten(0, 1), targets) for o in outs)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss in epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        scheduler.step()
        val = evaluate(model, dataset, "val", args.T, device, final_only, max_batches)
        score = val[-1] if final_only else sum(val[:-1]) / len(val[:-1])
        row = dict(stage=stage, epoch=epoch, loss=round(loss_sum / n, 4), val=[round(v, 2) for v in val])
        row["seconds"] = round(time.time() - start)
        history.append(row)
        print(json.dumps(row), flush=True)
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=C.FINETUNE["T"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=C.FINETUNE["backbone_epochs"])
    ap.add_argument("--exit-epochs", type=int, default=C.FINETUNE["exit_epochs"])
    ap.add_argument("--bs", type=int, default=C.FINETUNE["batch_size"])
    ap.add_argument("--smoke", action="store_true", help="one epoch with two batches per stage")
    args = ap.parse_args()
    max_batches = None
    if args.smoke:
        args.epochs = args.exit_epochs = 1
        args.bs, max_batches = 16, 2
    suffix = "_smoke" if args.smoke else ""

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = os.path.join(C.run_dir("qcfs", "exits", args.seed) + suffix, "best.pth")
    ck = torch.load(source, map_location="cpu", weights_only=False)
    dataset = D.MNIST()
    if ck["meta"]["split_hash"] != dataset.split_hash:
        raise SystemExit(f"{source} was trained with a different split")
    model = M.MobileNetV1("qcfs")
    model.load_state_dict(ck["model"])
    for m in model.modules():
        if isinstance(m, M.QCFS):
            m.__class__, m.T = TrainableIF, args.T
    model.to(device)

    history = train_stage(
        model, dataset, "backbone", list(model.backbone.parameters()), args.epochs, args, device, max_batches
    )
    model.freeze_backbone()
    reset_heads(model, dataset, args.T, args.seed, device, max_batches)
    history += train_stage(
        model, dataset, "exits", list(model.exits.parameters()), args.exit_epochs, args, device, max_batches
    )

    val = evaluate(model, dataset, "val", args.T, device, False, max_batches)
    meta = dict(split_hash=dataset.split_hash, dataset_hash=dataset.dataset_hash, history=history, val_acc=val)
    out = C.run_dir(f"snnT{args.T}", "exits", args.seed) + suffix
    os.makedirs(out, exist_ok=True)
    torch.save(dict(model=model.state_dict(), args=vars(args), meta=meta), os.path.join(out, "best.pth"))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(dict(meta, args=vars(args)), f, indent=1)
    print(f"T={args.T}: val accuracy of exit 1, exit 2, final {[round(v, 2) for v in val]}")


if __name__ == "__main__":
    main()
