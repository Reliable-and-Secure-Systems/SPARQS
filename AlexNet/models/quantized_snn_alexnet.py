import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate
from torch.ao.quantization import (
    DeQuantStub,
    MinMaxObserver,
    PerChannelMinMaxObserver,
    QConfig,
    QuantStub,
    fuse_modules_qat,
    prepare_qat,
)

MEMBRANE_CLAMP = 8.0


def clamp_membrane(mem):
    mem = torch.nan_to_num(mem, nan=0.0, posinf=MEMBRANE_CLAMP, neginf=-MEMBRANE_CLAMP)
    return torch.clamp(mem, -MEMBRANE_CLAMP, MEMBRANE_CLAMP)


def get_quant_engine():
    supported = torch.backends.quantized.supported_engines
    return next(engine for engine in ("fbgemm", "qnnpack", "onednn") if engine in supported)


def encode_poisson(x, num_steps):
    x = x.float()
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)
    p = torch.clamp(x_norm, 0, 1)
    p = p.unsqueeze(0).expand(num_steps, *x.shape)
    return (torch.rand_like(p) < p).float()


class QuantizedSNNAlexNet(nn.Module):
    def __init__(self, num_classes=10, beta=0.95, time_steps=32):
        super().__init__()
        self.time_steps = time_steps
        spike_grad = surrogate.atan()

        def lif():
            return snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False, reset_mechanism="subtract")

        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        self.features_seq = nn.ModuleList(
            [
                nn.Conv2d(3, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                lif(),
                nn.MaxPool2d(2),
                QuantStub(),
                nn.Conv2d(64, 192, kernel_size=3, padding=1),
                nn.BatchNorm2d(192),
                lif(),
                nn.MaxPool2d(2),
                QuantStub(),
                nn.Conv2d(192, 384, kernel_size=3, padding=1),
                nn.BatchNorm2d(384),
                lif(),
                QuantStub(),
                nn.Conv2d(384, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                lif(),
                QuantStub(),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                lif(),
                nn.MaxPool2d(2),
                QuantStub(),
            ]
        )
        self.classifier_seq = nn.ModuleList(
            [
                nn.Flatten(),
                nn.Linear(256 * 4 * 4, 4096),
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

    @staticmethod
    def _run_tick(x, layers, membranes):
        for i, layer in enumerate(layers):
            if isinstance(layer, snn.Leaky):
                mem = membranes.get(i)
                x, mem = layer(x, torch.zeros_like(x) if mem is None else mem)
                membranes[i] = clamp_membrane(mem)
            else:
                x = layer(x)
        return x

    def forward(self, x):
        if x.dim() == 4:
            x = encode_poisson(x, self.time_steps)
        feature_membranes, classifier_membranes = {}, {}
        outputs = []
        for t in range(self.time_steps):
            features = self._run_tick(self.quant(x[t]), self.features_seq, feature_membranes)
            outputs.append(self._run_tick(features, self.classifier_seq, classifier_membranes))
        return self.dequant(torch.stack(outputs, dim=0))


def prepare_for_qat(model):
    model.train()
    torch.backends.quantized.engine = get_quant_engine()
    model.qconfig = QConfig(
        activation=MinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine),
        weight=PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric),
    )
    for module in model.modules():
        if isinstance(module, snn.Leaky):
            module.qconfig = None
    pairs = [[f"features_seq.{i}", f"features_seq.{i + 1}"] for i in (0, 5, 10, 14, 18)]
    pairs += [[f"classifier_seq.{i}", f"classifier_seq.{i + 1}"] for i in (1, 5)]
    fuse_modules_qat(model, pairs, inplace=True)
    return prepare_qat(model, inplace=True)
