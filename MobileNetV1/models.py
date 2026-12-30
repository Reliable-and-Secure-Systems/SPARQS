import torch
import torch.nn as nn

import config as C


class FloorSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.floor(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


class QCFS(nn.Module):
    def __init__(self, levels=C.QCFS_LEVELS, lambda_init=C.QCFS_LAMBDA_INIT):
        super().__init__()
        self.levels = levels
        self.lambda_param = nn.Parameter(torch.tensor(float(lambda_init)))

    @property
    def threshold(self):
        return self.lambda_param.clamp(min=1e-3)

    def forward(self, z):
        quantized = FloorSTE.apply(z * self.levels / self.threshold + 0.5)
        return self.threshold * torch.clamp(quantized / self.levels, 0.0, 1.0)


def activation(kind):
    return nn.ReLU() if kind == "relu" else QCFS()


class ExitHead(nn.Module):
    def __init__(self, channels, pool=2):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(pool)
        self.bn = nn.BatchNorm1d(channels * pool * pool)
        self.fc = nn.Linear(channels * pool * pool, C.NUM_CLASSES)

    def forward(self, x):
        return self.fc(self.bn(torch.flatten(self.pool(x), 1)))


def separable_conv(c_in, c_out, stride, act):
    return nn.Sequential(
        nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in, bias=False),
        nn.BatchNorm2d(c_in),
        activation(act),
        nn.Conv2d(c_in, c_out, 1, 1, 0, bias=False),
        nn.BatchNorm2d(c_out),
        activation(act),
    )


class MobileNetV1(nn.Module):
    exit_after = (3, 4)
    exit_channels = (256, 512)

    def __init__(self, act):
        super().__init__()

        def stage(*blocks):
            return nn.Sequential(*[separable_conv(c_in, c_out, stride, act) for c_in, c_out, stride in blocks])

        stem = nn.Sequential(
            nn.Conv2d(C.IN_CHANNELS, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), activation(act), nn.AvgPool2d(2)
        )
        stages = nn.ModuleList(
            [
                stem,
                stage((32, 64, 1)),
                stage((64, 128, 2), (128, 128, 1)),
                stage((128, 256, 2), (256, 256, 1)),
                stage((256, 512, 2), *[(512, 512, 1)] * 5),
                stage((512, 1024, 2), (1024, 1024, 1)),
            ]
        )
        head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1024, C.NUM_CLASSES))
        self.backbone = nn.ModuleDict(dict(stages=stages, head=head))
        self.exits = nn.ModuleList(ExitHead(c) for c in self.exit_channels)
        self._initialize()

    def _initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        for stage in self.backbone["stages"]:
            x = stage(x)
        return self.backbone["head"](x)

    def forward_all(self, x):
        outs = []
        for i, stage in enumerate(self.backbone["stages"]):
            x = stage(x)
            if i in self.exit_after:
                outs.append(self.exits[self.exit_after.index(i)](x))
        return outs + [self.backbone["head"](x)]

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if mode and not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        return self
