import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import config
from data_loader import get_data_loaders
from models.quantized_snn_alexnet import QuantizedSNNAlexNet, prepare_for_qat
from train import Checkpoint, accuracy, clipped_step, mixup_data


def main():
    ap = argparse.ArgumentParser(description="Train the static spiking AlexNet (QSNN) on CIFAR-10")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=config["batch_size"])
    ap.add_argument("--lr", type=float, default=config["learning_rate"])
    ap.add_argument("--time_steps", type=int, default=config["num_steps"])
    ap.add_argument("--output_model", default="results/quantized_snn_alexnet_qat.pth")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    train_loader, val_loader, _ = get_data_loaders(args.batch_size)

    model = QuantizedSNNAlexNet(config["num_classes"], config["beta"], args.time_steps)
    model = prepare_for_qat(model).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    checkpoint = Checkpoint(args.output_model)

    for epoch in range(args.epochs):
        model.train()
        for images, labels in tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}"):
            images, labels = images.to(device), labels.to(device)
            mixed, y_a, y_b, lam = mixup_data(images, labels, config["mixup_alpha"])
            optimizer.zero_grad()
            logits = model(mixed).mean(dim=0)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            loss.backward()
            clipped_step(model, optimizer, loss)

        model.eval()
        val_acc = accuracy(lambda x: model(x).mean(dim=0), val_loader, device)
        scheduler.step()
        checkpoint.update(val_acc, model.state_dict)
        print(f"epoch {epoch + 1}: val accuracy {val_acc:.2f}%, best {checkpoint.best:.2f}%")
        if checkpoint.should_stop:
            break


if __name__ == "__main__":
    main()
