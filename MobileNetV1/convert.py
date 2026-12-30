import torch
import torch.nn as nn

import config as C
import models as M


def _bn_affine(bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    scale = torch.where(bn.running_var < C.DEAD_CHANNEL_VAR, torch.zeros_like(scale), scale)
    return scale, bn.bias - bn.running_mean * scale


@torch.no_grad()
def fold_batchnorm(model):
    for module in list(model.modules()):
        if isinstance(module, nn.Sequential):
            for i in range(len(module) - 1):
                conv, bn = module[i], module[i + 1]
                if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                    scale, shift = _bn_affine(bn)
                    conv.weight.mul_(scale.view(-1, 1, 1, 1))
                    conv.bias = nn.Parameter(shift)
                    module[i + 1] = nn.Identity()
        elif isinstance(module, M.ExitHead):
            scale, shift = _bn_affine(module.bn)
            module.fc.bias.add_(module.fc.weight @ shift)
            module.fc.weight.mul_(scale.view(1, -1))
            module.bn = nn.Identity()


@torch.no_grad()
def quantize_weights(model):
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            w = module.weight
            scale = w.abs().max().clamp(min=1e-12) / 127.0
            w.copy_(torch.clamp(torch.round(w / scale), -127, 127) * scale)


class IFNeuron(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.v = None
        self.trace = []

    def forward(self, x):
        if self.v is None:
            self.v = torch.full_like(x, self.threshold / 2.0)
        self.v = self.v + x
        spikes = (self.v >= self.threshold).to(x.dtype)
        self.v = self.v - spikes * self.threshold
        self.trace.append((spikes > 0).flatten(1).sum(1).to(torch.int32).cpu())
        return spikes * self.threshold


def to_spiking(model):
    neurons = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, M.QCFS):
                neuron = IFNeuron(float(child.threshold))
                module[int(child_name)] = neuron
                neurons.append((f"{name}.{child_name}", neuron))
    return neurons


def load_network(checkpoint, act, int8=True):
    model = M.MobileNetV1(act)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    model.eval()
    fold_batchnorm(model)
    if int8:
        quantize_weights(model)
    return model, to_spiking(model) if act == "qcfs" else []
