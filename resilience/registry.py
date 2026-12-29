import importlib
import os
import sys
from dataclasses import dataclass

import torch
from torch.ao.quantization import convert

from fault_inject import fp32_weight_tensors, quantize_weights_inplace, quantized_weight_modules

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH_DIR = {"mlp": "5-layer-MLP", "lenet": "LeNet-Clean", "alexnet": "AlexNet"}
ANN_CLASS = {
    "mlp": ("models.mlp", "MLP"),
    "lenet": ("models.lenet", "LeNet"),
    "alexnet": ("models.alexnet", "AlexNet"),
}

CATALOG = {
    "mlp": {
        "ann": dict(ckpt="results/standard_mlp.pth"),
        "qsnn": dict(ckpt="results/quantized_snn_mlp.pth", T=4),
        "qdsnn": dict(
            ckpt="results/branchy_quantized_snn_mlp.pth",
            agent="results/branchy_quantized_snn_mlp_agent.pkl",
            T=4,
        ),
    },
    "lenet": {
        "ann": dict(ckpt="results/standard_lenet.pth"),
        "qsnn": dict(
            ckpt="results/quantized_snn_lenet_delay_valsel_int8.pth",
            T=16,
        ),
        "qdsnn": dict(
            ckpt="results/branchy_quantized_snn_delay_hr_int8.pth",
            agent="results/branchy_quantized_snn_delay_hr_int8_agent.pkl",
            T=16,
        ),
    },
    "alexnet": {
        "ann": dict(ckpt="results/standard_alexnet.pth"),
        "qsnn": dict(ckpt="results/quantized_snn_alexnet_qat_clean.pth", T=32),
        "qdsnn": dict(
            ckpt="results/branchy_quantized_snn_qat_clean.pth",
            agent="results/rl_agent_qat.pkl",
            T=32,
        ),
    },
}


@dataclass
class Spec:
    model: torch.nn.Module
    arch: str
    variant: str
    weights: str
    T: int
    n_params: int
    thresholds: list = None

    @property
    def is_spiking(self):
        return self.variant in ("qsnn", "qdsnn")

    @property
    def is_dynamic(self):
        return self.variant == "qdsnn"

    @property
    def n_bits(self):
        return self.n_params * (32 if self.weights == "fp32" else 8)

    def __str__(self):
        return f"{self.arch}/{self.variant} T={self.T} {self.weights} {self.n_params:,} weights"


def use_module(arch):
    folder = os.path.join(ROOT, ARCH_DIR[arch])
    os.chdir(folder)
    if folder not in sys.path:
        sys.path.insert(0, folder)


def entry_for(arch, variant, seed=0):
    entry = dict(CATALOG[arch][variant])
    if seed:
        root, ext = os.path.splitext(entry["ckpt"])
        entry["ckpt"] = f"{root}_seed{seed}{ext}"
        if "agent" in entry:
            entry["agent"] = f"{root}_seed{seed}_agent.pkl"
    return entry


def _build_ann(arch):
    module, name = ANN_CLASS[arch]
    return getattr(importlib.import_module(module), name)(num_classes=10)


def _build_mlp(variant, options):
    from models.branchy_quantized_snn_mlp import BranchyQuantizedSNNMLP
    from models.quantized_snn_mlp import QuantizedSNNMLP, prepare_for_qat

    network = QuantizedSNNMLP if variant == "qsnn" else BranchyQuantizedSNNMLP
    return convert(prepare_for_qat(network(**options)).eval())


def _build_lenet(variant, options):
    from models.branchy_quantized_snn import BranchyQuantizedSNN
    from models.quantized_snn_lenet import QuantizedSNNLeNet, prepare_for_qat

    network = QuantizedSNNLeNet if variant == "qsnn" else BranchyQuantizedSNN
    return convert(prepare_for_qat(network(**options)).eval())


def _build_alexnet(variant, options):
    from models import branchy_quantized_snn, quantized_snn_alexnet

    if variant == "qsnn":
        return quantized_snn_alexnet.prepare_for_qat(quantized_snn_alexnet.QuantizedSNNAlexNet(**options))
    return branchy_quantized_snn.prepare_for_qat(branchy_quantized_snn.BranchyQuantizedSNN(**options))


def _build_spiking(arch, variant, T):
    from config import config

    build = {"mlp": _build_mlp, "lenet": _build_lenet, "alexnet": _build_alexnet}[arch]
    return build(variant, dict(num_classes=config["num_classes"], beta=config["beta"], time_steps=T))


def load(arch, variant, seed=0, **overrides):
    use_module(arch)
    entry = dict(entry_for(arch, variant, seed), **overrides)
    ckpt, T = entry["ckpt"], entry.get("T")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"{arch}/{variant}: missing checkpoint {ckpt}")
    model = _build_ann(arch) if variant == "ann" else _build_spiking(arch, variant, T)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    thresholds = None
    if variant == "qdsnn":
        from models.rl_environment import QLearningAgent

        agent = QLearningAgent(n_exits=model.n_exits)
        agent.load(entry["agent"])
        model.prepare_for_inference(rl_agent=agent)
        thresholds = list(model.confidence_thresholds)

    if variant == "ann":
        weights = "fp32"
    elif arch == "alexnet":
        weights = "int8_simulated"
        quantize_weights_inplace(model)
    else:
        weights = "int8"
    if weights == "int8":
        n_params = sum(m.weight().numel() for _, m in quantized_weight_modules(model))
    else:
        n_params = sum(p.numel() for _, p in fp32_weight_tensors(model))
    return Spec(model, arch, variant, weights, T, n_params, thresholds)
