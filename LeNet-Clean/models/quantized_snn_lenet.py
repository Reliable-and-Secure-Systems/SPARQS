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
    return next(engine for engine in ("fbgemm", "qnnpack", "onednn") if engine in supported)


def encode_poisson(x, num_steps):
    x = x.float()
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-8)
    p = torch.clamp(x_norm, 0, 1)
    p = p.unsqueeze(0).expand(num_steps, *x.shape)
    return (torch.rand_like(p) < p).float()


def dequantize(x):
    return x.dequantize() if x.is_quantized else x


class QuantizedSNNLeNet(nn.Module):
    def __init__(self, num_classes=10, beta=0.95, time_steps=16):
        super().__init__()
        self.num_classes = num_classes
        self.time_steps = time_steps
        spike_grad = surrogate.atan()

        def lif():
            return snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False, reset_mechanism="subtract")

        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        self.features_seq = nn.ModuleList(
            [
                nn.Conv2d(1, 6, kernel_size=5, padding=2),
                nn.BatchNorm2d(6),
                lif(),
                nn.AvgPool2d(2),
                QuantStub(),
                nn.Conv2d(6, 16, kernel_size=5),
                nn.BatchNorm2d(16),
                lif(),
                nn.AvgPool2d(2),
                QuantStub(),
            ]
        )
        self.classifier_seq = nn.ModuleList(
            [
                nn.Flatten(),
                nn.Linear(16 * 5 * 5, 120),
                nn.BatchNorm1d(120),
                lif(),
                QuantStub(),
                nn.Linear(120, 84),
                nn.BatchNorm1d(84),
                lif(),
                QuantStub(),
                nn.Linear(84, num_classes),
            ]
        )

    def fuse_model(self):
        pairs = [[f"features_seq.{i}", f"features_seq.{i + 1}"] for i in (0, 5)]
        pairs += [[f"classifier_seq.{i}", f"classifier_seq.{i + 1}"] for i in (1, 5)]
        fuse_modules_qat(self, pairs, inplace=True)

    def _stages(self):
        stages = [[]]
        for layer in [*self.features_seq, *self.classifier_seq]:
            stages[-1].append(layer)
            if isinstance(layer, snn.Leaky):
                stages.append([])
        return stages

    @staticmethod
    def _run_stage(x, layers, membranes, k):
        for layer in layers:
            if isinstance(layer, snn.Leaky):
                x = dequantize(x)
                x, membranes[k] = layer(x, torch.zeros_like(x) if membranes[k] is None else membranes[k])
            else:
                x = layer(x)
        return x

    def forward(self, x):
        spike_train = encode_poisson(x, self.time_steps) if x.dim() == 4 else x
        stages = self._stages()
        membranes = [None] * len(stages)
        outputs = []
        for x in spike_train:
            x = self.quant(x)
            for k, layers in enumerate(stages):
                x = self._run_stage(x, layers, membranes, k)
            outputs.append(self.dequant(x))
        return torch.stack(outputs, dim=0)

    def forward_pipeline(self, x):
        spike_train = encode_poisson(x, self.time_steps) if x.dim() == 4 else x
        stages = self._stages()
        membranes = [None] * len(stages)
        delayed = [None] * len(stages)
        no_output = spike_train.new_zeros(spike_train.size(1), self.num_classes)
        logits = []
        for x in spike_train:
            outputs = [
                None if stage_input is None else self._run_stage(stage_input, layers, membranes, k)
                for k, (layers, stage_input) in enumerate(zip(stages, delayed))
            ]
            logits.append(no_output if outputs[-1] is None else self.dequant(outputs[-1]))
            delayed = [self.quant(x), *outputs[:-1]]
        return torch.stack(logits, dim=0)


def prepare_for_qat(model):
    model.train()
    torch.backends.quantized.engine = get_quant_engine()
    model.fuse_model()
    model.qconfig = QConfig(
        activation=MinMaxObserver.with_args(dtype=torch.quint8),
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
