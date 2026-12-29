import argparse
from itertools import islice

import torch
from torch.nn.modules.batchnorm import _BatchNorm

from config import config
from data_loader import get_data_loaders
from models import branchy_quantized_snn, quantized_snn_alexnet

CALIBRATION_BATCHES = 30
MIN_BN_SCALE = 1e-3
CHECKPOINT = {
    "qsnn": "results/quantized_snn_alexnet_qat",
    "qdsnn": "results/branchy_quantized_snn_qat",
}


def build(name):
    options = (config["num_classes"], config["beta"], config["num_steps"])
    if name == "qsnn":
        return quantized_snn_alexnet.prepare_for_qat(quantized_snn_alexnet.QuantizedSNNAlexNet(*options))
    return branchy_quantized_snn.prepare_for_qat(branchy_quantized_snn.BranchyQuantizedSNN(*options))


def is_finite(tensor):
    return bool(torch.isfinite(tensor).all())


@torch.no_grad()
def reset_non_finite_state(model):
    for p in model.parameters():
        p.copy_(torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0))
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            if not (is_finite(module.running_mean) and is_finite(module.running_var)):
                module.reset_running_stats()
            module.weight[module.weight.abs() < MIN_BN_SCALE] = MIN_BN_SCALE
        elif hasattr(module, "reset_min_max_vals"):
            if not (is_finite(module.min_val) and is_finite(module.max_val)):
                module.reset_min_max_vals()


@torch.no_grad()
def recalibrate(model, device):
    train_loader = get_data_loaders(augment=False)[0]
    model.to(device).train()
    for images, _ in islice(train_loader, CALIBRATION_BATCHES):
        model(images.to(device))


def main():
    ap = argparse.ArgumentParser(description="Remove non-finite values from a spiking AlexNet checkpoint")
    ap.add_argument("--model", required=True, choices=sorted(CHECKPOINT))
    args = ap.parse_args()
    path = CHECKPOINT[args.model]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build(args.model)
    model.load_state_dict(torch.load(f"{path}.pth", map_location="cpu"))
    reset_non_finite_state(model)
    recalibrate(model, device)
    if args.model == "qdsnn":
        model.temperature1.data.fill_(1.0)
        model.temperature2.data.fill_(1.0)

    state = model.eval().cpu().state_dict()
    broken = [name for name, value in state.items() if not is_finite(value)]
    if broken:
        raise RuntimeError(f"non-finite values remain in {broken}")
    torch.save(state, f"{path}_clean.pth")
    print(f"saved {path}_clean.pth")


if __name__ == "__main__":
    main()
