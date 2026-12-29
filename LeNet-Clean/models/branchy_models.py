import torch
import torch.nn as nn


class EarlyExitBlock(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.shared_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear((in_channels // 2) * 4 * 4, 84),
            nn.BatchNorm1d(84),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.shared_conv(x))


class BranchyLeNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        self.training_mode = True
        self.exit_loss_weights = [0.15, 0.15, 0.70]
        self.confidence_thresholds = [0.9, 0.9]

        self.features1 = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.BatchNorm2d(6),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.exit1 = EarlyExitBlock(6, num_classes)
        self.features2 = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=5),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.exit2 = EarlyExitBlock(16, num_classes)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((5, 5))
        self.output_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.BatchNorm1d(120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),
            nn.BatchNorm1d(84),
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self._forward_all_exits(x) if self.training_mode else self._forward_inference(x)

    def _final_exit(self, x):
        return self.output_layer(self.adaptive_pool(x))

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
