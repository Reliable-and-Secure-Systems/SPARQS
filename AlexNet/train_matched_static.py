import argparse
import json
import os

import torch
import torch.nn as nn

from config import config
from data_loader import get_data_loaders
from models.branchy_models import BranchyAlexNet
from train import accuracy, train_ann


class MatchedStaticAlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        branchy = BranchyAlexNet(num_classes=num_classes)
        self.features1, self.features2 = branchy.features1, branchy.features2
        self.final_features, self.adaptive_pool = branchy.final_features, branchy.adaptive_pool
        self.output_layer = branchy.output_layer

    def forward(self, x):
        x = self.final_features(self.features2(self.features1(x)))
        return self.output_layer(torch.flatten(self.adaptive_pool(x), 1))


def main():
    ap = argparse.ArgumentParser(description="Train the backbone of the dynamic AlexNet without its exits")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=config["batch_size"])
    ap.add_argument("--lr", type=float, default=config["learning_rate"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output_model", default="results/matched_static_alexnet.pth")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = get_data_loaders(args.batch_size)
    model = MatchedStaticAlexNet(num_classes=config["num_classes"]).to(device)
    best_val = train_ann(model, train_loader, val_loader, device, args.lr, args.epochs, args.output_model)
    model.load_state_dict(torch.load(args.output_model, map_location=device))
    test_acc = accuracy(model.eval(), test_loader, device)
    summary = dict(val_acc=best_val, test_acc=test_acc, n_params=sum(p.numel() for p in model.parameters()))
    with open(os.path.splitext(args.output_model)[0] + "_summary.json", "w") as f:
        json.dump(dict(summary, args=vars(args)), f, indent=1)
    print(f"best val accuracy {best_val:.2f}%, test accuracy {test_acc:.2f}%")


if __name__ == "__main__":
    main()
