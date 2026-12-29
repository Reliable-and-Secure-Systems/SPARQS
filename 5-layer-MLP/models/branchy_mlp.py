import torch
import torch.nn as nn


class EarlyExitBlock(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(in_features, in_features // 2),
            nn.BatchNorm1d(in_features // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(in_features // 2, num_classes),
        )

    def forward(self, x):
        return self.classifier(x)


class BranchyMLP(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        self.n_exits = 2
        self.training_mode = True
        self.exit_loss_weights = [0.3, 0.3, 1.0]
        self.confidence_thresholds = [0.9, 0.8]

        self.features1 = nn.Sequential(
            nn.Linear(28 * 28, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )
        self.exit1 = EarlyExitBlock(4096, num_classes)
        self.features2 = nn.Sequential(
            nn.Linear(4096, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
        )
        self.exit2 = EarlyExitBlock(1024, num_classes)
        self.final_features = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
        )
        self.output_layer = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = torch.flatten(x, 1)
        return self._forward_all_exits(x) if self.training_mode else self._forward_inference(x)

    def _final_exit(self, x):
        return self.output_layer(self.final_features(x))

    def _forward_all_exits(self, x):
        x1 = self.features1(x)
        out1 = self.exit1(x1)
        x2 = self.features2(x1)
        out2 = self.exit2(x2)
        return [out1, out2, self._final_exit(x2)]

    def _forward_inference(self, x):
        n = x.size(0)
        logits = torch.zeros(n, self.num_classes, device=x.device)
        exit_points = torch.full((n,), 3, dtype=torch.int, device=x.device)
        active = torch.arange(n, device=x.device)
        stages = ((self.features1, self.exit1), (self.features2, self.exit2))
        for k, (features, exit_head) in enumerate(stages):
            x = features(x)
            out = exit_head(x)
            confident = torch.softmax(out, dim=1).max(dim=1).values >= self.confidence_thresholds[k]
            logits[active[confident]] = out[confident]
            exit_points[active[confident]] = k + 1
            x, active = x[~confident], active[~confident]
            if active.numel() == 0:
                return logits, exit_points
        logits[active] = self._final_exit(x)
        return logits, exit_points
