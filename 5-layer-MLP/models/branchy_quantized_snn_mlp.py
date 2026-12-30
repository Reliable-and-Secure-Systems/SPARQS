import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate
from torch.ao.quantization import DeQuantStub, QuantStub, fuse_modules_qat

from models.quantized_snn_mlp import dequantize, encode_poisson


class ExitClassifier(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)
        self.fc.qconfig = None

    def forward(self, x):
        return self.fc(x)


class BranchyQuantizedSNNMLP(nn.Module):
    def __init__(self, num_classes=10, beta=0.95, time_steps=4):
        super().__init__()
        self.num_classes = num_classes
        self.time_steps = time_steps
        self.n_exits = 2
        self.exit_loss_weights = [0.3, 0.3, 0.4]
        self.accum_decay = 0.9
        self.confidence_thresholds = [0.7, 0.7]
        self.temperature1 = nn.Parameter(torch.ones(1))
        self.temperature2 = nn.Parameter(torch.ones(1))
        spike_grad = surrogate.atan()

        def lif():
            return snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False, reset_mechanism="subtract")

        self.quant = QuantStub()
        self.dequant_exit1 = DeQuantStub()
        self.dequant_exit2 = DeQuantStub()
        self.dequant_final = DeQuantStub()

        self.fc1 = nn.Linear(28 * 28, 4096)
        self.bn1 = nn.BatchNorm1d(4096)
        self.lif1 = lif()
        self.drop1 = nn.Dropout(0.25)
        self.q1 = QuantStub()
        self.exit1 = ExitClassifier(4096, num_classes)

        self.fc2 = nn.Linear(4096, 2048)
        self.bn2 = nn.BatchNorm1d(2048)
        self.lif2 = lif()
        self.drop2 = nn.Dropout(0.25)
        self.q2 = QuantStub()

        self.fc3 = nn.Linear(2048, 1024)
        self.bn3 = nn.BatchNorm1d(1024)
        self.lif3 = lif()
        self.q3 = QuantStub()
        self.exit2 = ExitClassifier(1024, num_classes)

        self.fc4 = nn.Linear(1024, 512)
        self.bn4 = nn.BatchNorm1d(512)
        self.lif4 = lif()
        self.q4 = QuantStub()

        self.fc5 = nn.Linear(512, 256)
        self.bn5 = nn.BatchNorm1d(256)
        self.lif5 = lif()
        self.drop5 = nn.Dropout(0.25)
        self.q5 = QuantStub()

        self.fc6 = nn.Linear(256, 4096)
        self.bn6 = nn.BatchNorm1d(4096)
        self.lif6 = lif()
        self.q6 = QuantStub()

        self.fc7 = nn.Linear(4096, 4096)
        self.bn7 = nn.BatchNorm1d(4096)
        self.lif7 = lif()
        self.q7 = QuantStub()

        self.fc8 = nn.Linear(4096, num_classes)
        self.last_exit_timesteps = None
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def fuse_model(self):
        fuse_modules_qat(self, [[f"fc{i}", f"bn{i}"] for i in range(1, 8)], inplace=True)

    def prepare_for_inference(self, confidence_thresholds=None, rl_agent=None):
        thresholds = confidence_thresholds or rl_agent.get_confidence_thresholds()
        self.confidence_thresholds = list(thresholds)
        return self

    def forward(self, x):
        spike_train = x if x.dim() == 3 else encode_poisson(x, self.time_steps)
        return self._forward_all_exits(spike_train) if self.training else self._forward_inference(spike_train)

    @staticmethod
    def _spiking_layer(x, weights, norm, lif, membranes, k):
        x = dequantize(norm(weights(x)))
        spikes, membranes[k] = lif(x, torch.zeros_like(x) if membranes[k] is None else membranes[k])
        return spikes

    def _until_exit1(self, x, membranes):
        return self.drop1(self._spiking_layer(self.quant(x), self.fc1, self.bn1, self.lif1, membranes, 0))

    def _until_exit2(self, spk1, membranes):
        spk2 = self.drop2(self._spiking_layer(self.q1(spk1), self.fc2, self.bn2, self.lif2, membranes, 1))
        return self._spiking_layer(self.q2(spk2), self.fc3, self.bn3, self.lif3, membranes, 2)

    def _until_final(self, spk3, membranes):
        spk4 = self._spiking_layer(self.q3(spk3), self.fc4, self.bn4, self.lif4, membranes, 3)
        spk5 = self.drop5(self._spiking_layer(self.q4(spk4), self.fc5, self.bn5, self.lif5, membranes, 4))
        spk6 = self._spiking_layer(self.q5(spk5), self.fc6, self.bn6, self.lif6, membranes, 5)
        spk7 = self._spiking_layer(self.q6(spk6), self.fc7, self.bn7, self.lif7, membranes, 6)
        return dequantize(self.fc8(self.q7(spk7)))

    def _forward_all_exits(self, spike_train):
        membranes, decay = [None] * 7, self.accum_decay
        acc1 = acc2 = acc3 = 0.0
        for x in spike_train:
            spk1 = self._until_exit1(x, membranes)
            acc1 = acc1 * decay + self.exit1(spk1)
            spk3 = self._until_exit2(spk1, membranes)
            acc2 = acc2 * decay + self.exit2(spk3)
            acc3 = acc3 * decay + self._until_final(spk3, membranes)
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
            return x * active.float().unsqueeze(1)

        def still_active(acc, temperature, k, t):
            confidence = torch.softmax(acc / temperature, dim=1).max(dim=1).values
            leaving = (confidence > self.confidence_thresholds[k]) & active
            exit_points[leaving] = k + 1
            exit_ticks[leaving] = t + 1
            return active & ~leaving

        for t in range(T):
            spk1 = self._until_exit1(gate(spike_train[t]), membranes)
            acc1 = torch.where(active[:, None], acc1 * decay + self.exit1(spk1), acc1)
            active = still_active(acc1, self.temperature1, 0, t)
            if not active.any():
                break
            spk3 = self._until_exit2(gate(spk1), membranes)
            acc2 = torch.where(active[:, None], acc2 * decay + self.exit2(spk3), acc2)
            active = still_active(acc2, self.temperature2, 1, t)
            if not active.any():
                break
            acc3 = torch.where(active[:, None], acc3 * decay + self._until_final(gate(spk3), membranes), acc3)

        self.last_exit_timesteps = exit_ticks.cpu()
        return [self.dequant_exit1(acc1), self.dequant_exit2(acc2)], self.dequant_final(acc3), exit_points.cpu()
