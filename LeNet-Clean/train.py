import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import config
from data_loader import get_data_loaders
from models.branchy_models import BranchyLeNet
from models.branchy_quantized_snn import BranchyQuantizedSNN
from models.lenet import LeNet
from models.quantized_snn_lenet import QuantizedSNNLeNet, convert_to_int8, prepare_for_qat
from models.rl_environment import QLearningAgent

OUTPUT = {
    "standard_lenet": "results/standard_lenet.pth",
    "branchy_lenet": "results/branchy_lenet.pth",
    "quantized_snn_lenet": "results/quantized_snn_lenet_delay_valsel_int8.pth",
    "quantized_snn_lenet_no_delay": "results/quantized_snn_lenet_int8.pth",
    "branchy_quantized_snn": "results/branchy_quantized_snn_delay_hr_int8.pth",
    "branchy_quantized_snn_subtract": "results/branchy_quantized_snn_delay_int8.pth",
}


class Checkpoint:
    def __init__(self, path):
        self.path = path
        self.best = 0.0
        self.epochs_without_gain = 0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def update(self, accuracy, state_dict):
        improved = accuracy > self.best
        if improved:
            self.best = accuracy
            self.epochs_without_gain = 0
            torch.save(state_dict(), self.path)
        else:
            self.epochs_without_gain += 1
        return improved

    @property
    def should_stop(self):
        return self.epochs_without_gain >= config["early_stopping_patience"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def accuracy(predict, loader, device):
    correct = total = 0
    for images, labels in loader:
        correct += (predict(images.to(device)).argmax(1) == labels.to(device)).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def mixup_data(x, y, alpha):
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0)).to(x.device)
    return lam * x + (1 - lam) * x[index], y, y[index], lam


def weighted_exit_loss(criterion, outputs, labels, weights):
    return sum(w * criterion(out, labels) for w, out in zip(weights, outputs))


def clipped_step(model, optimizer, loss):
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if torch.isfinite(loss) and torch.isfinite(grad_norm):
        optimizer.step()


@torch.no_grad()
def update_agent(agent, outputs, labels):
    *exit_outputs, final_output = outputs
    n_exits = len(exit_outputs)
    n_stages = n_exits + 1
    confidence = [torch.softmax(out, dim=1).max(dim=1).values.tolist() for out in exit_outputs]
    correct = [(out.argmax(1) == labels).tolist() for out in exit_outputs]
    final_correct = (final_output.argmax(1) == labels).tolist()
    for b in range(labels.size(0)):
        for i in range(n_exits):
            state = agent.get_state(i, confidence[i][b])
            if agent.select_action(state) == 1:
                saving = (n_stages - (i + 1)) / n_stages
                reward = 1.0 + config["exit_reward_scale"] * saving if correct[i][b] else -1.0
                agent.update(state, 1, reward, done=True)
                break
            if i == n_exits - 1:
                agent.update(state, 0, 1.0 if final_correct[b] else -1.0, done=True)
            else:
                agent.update(state, 0, 0.0, next_state=agent.get_state(i + 1, confidence[i + 1][b]))
    agent.end_episode()


def train_ann(model, train_loader, val_loader, device, lr, num_epochs, output):
    branchy = isinstance(model, BranchyLeNet)
    exit_weights = model.exit_loss_weights if branchy else [1.0]
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    checkpoint = Checkpoint(output)

    for epoch in range(num_epochs):
        model.train()
        if branchy:
            model.training_mode = True
        for images, labels in tqdm(train_loader, desc=f"epoch {epoch + 1}/{num_epochs}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images) if branchy else [model(images)]
            weighted_exit_loss(criterion, outputs, labels, exit_weights).backward()
            optimizer.step()

        model.eval()
        if branchy:
            model.training_mode = False
        val_acc = accuracy((lambda x: model(x)[0]) if branchy else model, val_loader, device)
        scheduler.step()
        checkpoint.update(val_acc, model.state_dict)
        print(f"epoch {epoch + 1}: val accuracy {val_acc:.2f}%, best {checkpoint.best:.2f}%")
        if checkpoint.should_stop:
            break


def train_snn(model, forward, train_loader, val_loader, device, lr, num_epochs, output, agent=None, mixup=True):
    exit_weights = getattr(model, "exit_loss_weights", [1.0])
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    checkpoint = Checkpoint(output)

    for epoch in range(num_epochs):
        model.train()
        for images, labels in tqdm(train_loader, desc=f"epoch {epoch + 1}/{num_epochs}"):
            images, labels = images.to(device), labels.to(device)
            inputs, y_a, y_b, lam = images, labels, labels, 1.0
            if mixup:
                inputs, y_a, y_b, lam = mixup_data(images, labels, config["mixup_alpha"])
            optimizer.zero_grad()
            outputs = forward(inputs)
            loss_a = weighted_exit_loss(criterion, outputs, y_a, exit_weights)
            loss_b = weighted_exit_loss(criterion, outputs, y_b, exit_weights)
            loss = lam * loss_a + (1 - lam) * loss_b
            loss.backward()
            clipped_step(model, optimizer, loss)
            if agent is not None:
                with torch.no_grad():
                    outputs = forward(images)
                update_agent(agent, outputs, labels)

        model.eval()
        val_acc = accuracy(lambda x: forward(x)[-1], val_loader, device)
        scheduler.step()
        improved = checkpoint.update(val_acc, lambda: convert_to_int8(model).state_dict())
        if improved and agent is not None:
            agent.save(output.replace(".pth", "_agent.pkl"))
        print(f"epoch {epoch + 1}: val accuracy {val_acc:.2f}%, best {checkpoint.best:.2f}%")
        if checkpoint.should_stop:
            break


def main():
    ap = argparse.ArgumentParser(description="Train the LeNet-5 networks on MNIST")
    ap.add_argument("--model", required=True, choices=list(OUTPUT))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=config["batch_size"])
    ap.add_argument("--lr", type=float, default=config["learning_rate"])
    ap.add_argument("--time_steps", type=int, default=config["num_steps"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output_model", help="default: the checkpoint name used by resilience/registry.py")
    args = ap.parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = get_data_loaders(args.batch_size)
    options = (train_loader, val_loader, device, args.lr, args.epochs, args.output_model or OUTPUT[args.model])

    if args.model.startswith("quantized_snn_lenet"):
        no_delay = args.model.endswith("no_delay")
        model = QuantizedSNNLeNet(config["num_classes"], config["beta"], args.time_steps)
        model = prepare_for_qat(model).to(device)
        run = model if no_delay else model.forward_pipeline
        train_snn(model, lambda x: [run(x).sum(dim=0)], *options, mixup=no_delay)
    elif args.model.startswith("branchy_quantized_snn"):
        reset = "subtract" if args.model.endswith("subtract") else "zero"
        model = BranchyQuantizedSNN(config["num_classes"], config["beta"], args.time_steps, reset)
        model = prepare_for_qat(model).to(device)
        agent = QLearningAgent(n_exits=model.n_exits, **config["rl"])
        train_snn(model, model.forward_pipeline, *options, agent=agent)
    else:
        network = LeNet if args.model == "standard_lenet" else BranchyLeNet
        train_ann(network(config["num_classes"]).to(device), *options)


if __name__ == "__main__":
    main()
