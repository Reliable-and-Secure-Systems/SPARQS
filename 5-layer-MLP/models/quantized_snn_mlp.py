import copy

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate
from torch.ao.quantization import (
    DeQuantStub,
    MinMaxObserver,
    QConfig,
    QuantStub,
    convert,
    fuse_modules_qat,
    prepare_qat,
)


def get_quant_engine():
    supported = torch.backends.quantized.supported_engines
    return next(engine for engine in ("onednn", "qnnpack", "fbgemm") if engine in supported)


def encode_poisson(x, num_steps):
    x = torch.flatten(x, 1)
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)
    p = torch.clamp(x_norm, 0, 1)
    p = p.unsqueeze(0).expand(num_steps, *x.shape)
    return (torch.rand_like(p) < p).float()


def dequantize(x):
    return x.dequantize() if x.is_quantized else x


class QuantizedSNNMLP(nn.Module):
    def __init__(self, num_classes=10, beta=0.95, time_steps=4):
        super().__init__()
        self.time_steps = time_steps
        spike_grad = surrogate.atan()

        def lif():
            return snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False, reset_mechanism="subtract")

        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        self.features_seq = nn.ModuleList(
            [
                nn.Linear(28 * 28, 4096),
                nn.BatchNorm1d(4096),
                lif(),
                nn.Dropout(0.25),
                QuantStub(),
                nn.Linear(4096, 2048),
                nn.BatchNorm1d(2048),
                lif(),
                nn.Dropout(0.25),
                QuantStub(),
                nn.Linear(2048, 1024),
                nn.BatchNorm1d(1024),
                lif(),
                QuantStub(),
                nn.Linear(1024, 512),
                nn.BatchNorm1d(512),
                lif(),
                QuantStub(),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                lif(),
                nn.Dropout(0.25),
                QuantStub(),
            ]
        )
        self.classifier_seq = nn.ModuleList(
            [
                nn.Linear(256, 4096),
                nn.BatchNorm1d(4096),
                lif(),
                QuantStub(),
                nn.Linear(4096, 4096),
                nn.BatchNorm1d(4096),
                lif(),
                QuantStub(),
                nn.Linear(4096, num_classes),
            ]
        )

    def fuse_model(self):
        pairs = [[f"features_seq.{i}", f"features_seq.{i + 1}"] for i in (0, 5, 10, 14, 18)]
        pairs += [[f"classifier_seq.{i}", f"classifier_seq.{i + 1}"] for i in (0, 4)]
        fuse_modules_qat(self, pairs, inplace=True)

    def forward(self, x):
        spike_train = x if x.dim() == 3 else encode_poisson(x, self.time_steps)
        layers = [*self.features_seq, *self.classifier_seq]
        membranes = {}
        outputs = []
        for x in spike_train:
            x = self.quant(x)
            for i, layer in enumerate(layers):
                if isinstance(layer, snn.Leaky):
                    x, mem = dequantize(x), membranes.get(i)
                    x, membranes[i] = layer(x, torch.zeros_like(x) if mem is None else mem)
                else:
                    x = layer(x)
            outputs.append(self.dequant(x))
        return torch.stack(outputs, dim=0)


def prepare_for_qat(model):
    model.train()
    torch.backends.quantized.engine = get_quant_engine()
    model.fuse_model()
    model.qconfig = QConfig(
        activation=MinMaxObserver.with_args(dtype=torch.qint8),
        weight=MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric),
    )
    for module in model.modules():
        if isinstance(module, snn.Leaky):
            module.qconfig = None
    return prepare_qat(model, inplace=True)


def convert_to_int8(model):
    for module in model.modules():
        if isinstance(module, snn.Leaky):
            module.mem = module.mem.detach()
    return convert(copy.deepcopy(model).eval().cpu(), inplace=False)
