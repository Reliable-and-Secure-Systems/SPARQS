import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate
from torch.ao.quantization import (
    DeQuantStub,
    MinMaxObserver,
    QConfig,
    QuantStub,
    fuse_modules_qat,
    prepare_qat,
)

from models.quantized_snn_alexnet import clamp_membrane, encode_poisson, get_quant_engine


class ExitClassifier(nn.Module):
    def __init__(self, in_channels, num_classes, pool=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((pool, pool))
        self.flatten = nn.Flatten()
        self.norm = nn.BatchNorm1d(in_channels * pool * pool)
        self.fc = nn.Linear(in_channels * pool * pool, num_classes)
        self.norm.qconfig = None
        self.fc.qconfig = None

    def forward(self, x):
        return self.fc(self.norm(self.flatten(self.pool(x))))


class BranchyQuantizedSNN(nn.Module):
    def __init__(self, num_classes=10, beta=0.95, time_steps=32):
        super().__init__()
        self.num_classes = num_classes
        self.time_steps = time_steps
        self.n_exits = 2
        self.exit_loss_weights = [0.5, 0.5, 1.0]
        self.accum_decay = 0.9
        self.confidence_thresholds = [0.9, 0.9]
        self.temperature1 = nn.Parameter(torch.ones(1))
        self.temperature2 = nn.Parameter(torch.ones(1))
        spike_grad = surrogate.atan()

        def lif():
            return snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False, reset_mechanism="subtract")

        self.quant = QuantStub()
        self.q1 = QuantStub()
        self.q2 = QuantStub()
        self.q3 = QuantStub()
        self.q4 = QuantStub()
        self.q5 = QuantStub()
        self.q6 = QuantStub()
        self.q7 = QuantStub()
        self.dequant_exit1 = DeQuantStub()
        self.dequant_exit2 = DeQuantStub()
        self.dequant_final = DeQuantStub()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.lif1 = lif()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(64, 192, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(192)
        self.lif2 = lif()
        self.exit1 = ExitClassifier(192, num_classes)
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(192, 384, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(384)
        self.lif3 = lif()

        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.lif4 = lif()
        self.exit2 = ExitClassifier(256, num_classes)

        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.lif5 = lif()
        self.pool5 = nn.MaxPool2d(2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(256 * 4 * 4, 4096)
        self.bn6 = nn.BatchNorm1d(4096)
        self.lif6 = lif()

        self.fc2 = nn.Linear(4096, 4096)
        self.bn7 = nn.BatchNorm1d(4096)
        self.lif7 = lif()

        self.fc3 = nn.Linear(4096, num_classes)
        self.last_exit_timesteps = None

    def fuse_model(self):
        pairs = [[f"conv{i}", f"bn{i}"] for i in range(1, 6)] + [["fc1", "bn6"], ["fc2", "bn7"]]
        fuse_modules_qat(self, pairs, inplace=True)

    def prepare_for_inference(self, confidence_thresholds=None, rl_agent=None):
        thresholds = confidence_thresholds or rl_agent.get_confidence_thresholds()
        self.confidence_thresholds = list(thresholds)
        return self

    def forward(self, x):
        spike_train = encode_poisson(x, self.time_steps) if x.dim() == 4 else x
        return self._forward_all_exits(spike_train) if self.training else self._forward_inference(spike_train)

    @staticmethod
    def _spiking_layer(x, weights, norm, lif, membranes, k):
        x = norm(weights(x))
        mem = torch.zeros_like(x) if membranes[k] is None else membranes[k]
        spikes, mem = lif(x, mem)
        membranes[k] = clamp_membrane(mem)
        return spikes

    def _until_exit1(self, x, membranes):
        spk1 = self._spiking_layer(self.quant(x), self.conv1, self.bn1, self.lif1, membranes, 0)
        return self._spiking_layer(self.q1(self.pool1(spk1)), self.conv2, self.bn2, self.lif2, membranes, 1)

    def _until_exit2(self, spk2, membranes):
        spk3 = self._spiking_layer(self.q2(self.pool2(spk2)), self.conv3, self.bn3, self.lif3, membranes, 2)
        return self._spiking_layer(self.q3(spk3), self.conv4, self.bn4, self.lif4, membranes, 3)

    def _until_final(self, spk4, membranes):
        spk5 = self._spiking_layer(self.q4(spk4), self.conv5, self.bn5, self.lif5, membranes, 4)
        features = self.q5(self.flatten(self.pool5(spk5)))
        spk6 = self._spiking_layer(features, self.fc1, self.bn6, self.lif6, membranes, 5)
        spk7 = self._spiking_layer(self.q6(spk6), self.fc2, self.bn7, self.lif7, membranes, 6)
        return self.fc3(self.q7(spk7))

    def _forward_all_exits(self, spike_train):
        membranes, decay = [None] * 7, self.accum_decay
        acc1 = acc2 = acc3 = 0.0
        for x in spike_train:
            spk2 = self._until_exit1(x, membranes)
            acc1 = acc1 * decay + self.exit1(spk2)
            spk4 = self._until_exit2(spk2, membranes)
            acc2 = acc2 * decay + self.exit2(spk4)
            acc3 = acc3 * decay + self._until_final(spk4, membranes)
        return [self.dequant_exit1(acc1), self.dequant_exit2(acc2)], self.dequant_final(acc3), None

    def _forward_inference(self, spike_train):
        T, n = spike_train.shape[:2]
        device = spike_train.device
        membranes, decay = [None] * 7, self.accum_decay
        acc1, acc2, acc3 = (torch.zeros(n, self.num_classes, device=device) for _ in range(3))
        active = torch.ones(n, dtype=torch.bool, device=device)
        exit_points = torch.full((n,), 3, dtype=torch.long, device=device)
        exit_ticks = torch.full((n,), T, dtype=torch.long, device=device)

        def gate(x):
            return x * active.float().view(-1, *[1] * (x.dim() - 1))

        def still_active(acc, temperature, k, t):
            confidence = torch.softmax(acc / temperature, dim=1).max(dim=1).values
            leaving = (confidence > self.confidence_thresholds[k]) & active
            exit_points[leaving] = k + 1
            exit_ticks[leaving] = t + 1
            return active & ~leaving

        for t in range(T):
            spk2 = self._until_exit1(gate(spike_train[t]), membranes)
            acc1 = torch.where(active[:, None], acc1 * decay + self.exit1(spk2), acc1)
            active = still_active(acc1, self.temperature1, 0, t)
            if not active.any():
                break
            spk4 = self._until_exit2(gate(spk2), membranes)
            acc2 = torch.where(active[:, None], acc2 * decay + self.exit2(spk4), acc2)
            active = still_active(acc2, self.temperature2, 1, t)
            if not active.any():
                break
            acc3 = torch.where(active[:, None], acc3 * decay + self._until_final(gate(spk4), membranes), acc3)

        self.last_exit_timesteps = exit_ticks.cpu()
        return [self.dequant_exit1(acc1), self.dequant_exit2(acc2)], self.dequant_final(acc3), exit_points.cpu()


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
