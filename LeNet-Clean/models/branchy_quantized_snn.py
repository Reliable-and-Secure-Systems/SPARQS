import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate
from torch.ao.quantization import DeQuantStub, QuantStub, fuse_modules_qat

from models.quantized_snn_lenet import dequantize, encode_poisson


class ExitClassifier(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(in_channels, num_classes)
        self.fc.qconfig = None

    def forward(self, x):
        return self.fc(self.flatten(self.pool(x)))


class BranchyQuantizedSNN(nn.Module):
    def __init__(self, num_classes=10, beta=0.95, time_steps=16, reset_mechanism="zero"):
        super().__init__()
        self.num_classes = num_classes
        self.time_steps = time_steps
        self.n_exits = 2
        self.exit_loss_weights = [0.3, 0.3, 1.0]
        self.accum_decay = 0.9
        self.confidence_thresholds = [0.9, 0.9]
        self.temperature1 = nn.Parameter(torch.ones(1))
        self.temperature2 = nn.Parameter(torch.ones(1))
        spike_grad = surrogate.atan()

        def lif():
            return snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False, reset_mechanism=reset_mechanism)

        self.quant = QuantStub()
        self.q1 = QuantStub()
        self.q2 = QuantStub()
        self.q3 = QuantStub()
        self.q4 = QuantStub()
        self.dequant_exit1 = DeQuantStub()
        self.dequant_exit2 = DeQuantStub()
        self.dequant_final = DeQuantStub()

        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(6)
        self.lif1 = lif()
        self.pool1 = nn.AvgPool2d(2)
        self.exit1 = ExitClassifier(6, num_classes)

        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.bn2 = nn.BatchNorm2d(16)
        self.lif2 = lif()
        self.pool2 = nn.AvgPool2d(2)
        self.exit2 = ExitClassifier(16, num_classes)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.bn_fc1 = nn.BatchNorm1d(120)
        self.lif_fc1 = lif()

        self.fc2 = nn.Linear(120, 84)
        self.bn_fc2 = nn.BatchNorm1d(84)
        self.lif_fc2 = lif()

        self.fc3 = nn.Linear(84, num_classes)
        self.last_exit_timesteps = None

    def fuse_model(self):
        pairs = [["conv1", "bn1"], ["conv2", "bn2"], ["fc1", "bn_fc1"], ["fc2", "bn_fc2"]]
        fuse_modules_qat(self, pairs, inplace=True)

    def prepare_for_inference(self, confidence_thresholds=None, rl_agent=None):
        thresholds = confidence_thresholds or rl_agent.get_confidence_thresholds()
        self.confidence_thresholds = list(thresholds)
        return self

    @staticmethod
    def _spiking_layer(x, weights, norm, lif, membranes, k):
        x = dequantize(norm(weights(x)))
        spikes, membranes[k] = lif(x, torch.zeros_like(x) if membranes[k] is None else membranes[k])
        return spikes

    def _stage1(self, x, membranes):
        return self.pool1(self._spiking_layer(self.quant(x), self.conv1, self.bn1, self.lif1, membranes, 0))

    def _stage2(self, x, membranes):
        return self.pool2(self._spiking_layer(self.q1(x), self.conv2, self.bn2, self.lif2, membranes, 1))

    def _stage3(self, x, membranes):
        x = self.q2(self.flatten(x))
        return self._spiking_layer(x, self.fc1, self.bn_fc1, self.lif_fc1, membranes, 2)

    def _stage4(self, x, membranes):
        return self._spiking_layer(self.q3(x), self.fc2, self.bn_fc2, self.lif_fc2, membranes, 3)

    def _readout(self, x):
        return dequantize(self.fc3(self.q4(x)))

    def forward_pipeline(self, x):
        spike_train = encode_poisson(x, self.time_steps) if x.dim() == 4 else x
        stages = (self._stage1, self._stage2, self._stage3, self._stage4)
        membranes, decay = [None] * 4, self.accum_decay
        acc1 = acc2 = acc3 = spike_train.new_zeros(spike_train.size(1), self.num_classes)
        delayed = [None] * 5
        for x in spike_train:
            outputs = [
                None if stage_input is None else stage(stage_input, membranes)
                for stage, stage_input in zip(stages, delayed)
            ]
            if delayed[1] is not None:
                acc1 = acc1 * decay + self.exit1(delayed[1])
            if delayed[2] is not None:
                acc2 = acc2 * decay + self.exit2(delayed[2])
            if delayed[4] is not None:
                acc3 = acc3 * decay + self._readout(delayed[4])
            delayed = [x, *outputs]
        return [acc1, acc2, acc3]

    def forward(self, x):
        spike_train = encode_poisson(x, self.time_steps) if x.dim() == 4 else x
        T, n = spike_train.shape[:2]
        device = spike_train.device
        membranes, decay = [None] * 4, self.accum_decay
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
            p1 = self._stage1(gate(spike_train[t]), membranes)
            acc1 = torch.where(active[:, None], acc1 * decay + self.exit1(p1), acc1)
            active = still_active(acc1, self.temperature1, 0, t)
            if not active.any():
                break
            p2 = self._stage2(gate(p1), membranes)
            acc2 = torch.where(active[:, None], acc2 * decay + self.exit2(p2), acc2)
            active = still_active(acc2, self.temperature2, 1, t)
            if not active.any():
                break
            final = self._readout(self._stage4(self._stage3(gate(p2), membranes), membranes))
            acc3 = torch.where(active[:, None], acc3 * decay + final, acc3)

        self.last_exit_timesteps = exit_ticks.cpu()
        return [self.dequant_exit1(acc1), self.dequant_exit2(acc2)], self.dequant_final(acc3), exit_points.cpu()
