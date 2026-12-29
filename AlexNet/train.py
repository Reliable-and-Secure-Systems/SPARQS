import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import config
from data_loader import get_data_loaders
from models.alexnet import AlexNet
from models.branchy_models import BranchyAlexNet
from models.branchy_quantized_snn import BranchyQuantizedSNN, prepare_for_qat
from models.rl_environment import QLearningAgent

OUTPUT = {
    "standard_alexnet": "results/standard_alexnet.pth",
    "branchy_alexnet": "results/branchy_alexnet.pth",
    "branchy_quantized_snn": "results/branchy_quantized_snn_qat.pth",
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


def routed_logits(exit_outputs, final_output, exit_points):
    logits = final_output.clone()
    exit_points = exit_points.to(logits.device)
    for k, out in enumerate(exit_outputs, 1):
        logits[exit_points == k] = out[exit_points == k]
    return logits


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


def train_ann(model, train_loader, val_loader, device, lr, num_epochs, save_path):
    branchy = isinstance(model, BranchyAlexNet)
    exit_weights = model.exit_loss_weights if branchy else [1.0]
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    checkpoint = Checkpoint(save_path)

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
    return checkpoint.best


def train_qdsnn(model, agent, train_loader, val_loader, device, lr, num_epochs, save_path, agent_path):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    checkpoint = Checkpoint(save_path)

    for epoch in range(num_epochs):
        model.train()
        for images, labels in tqdm(train_loader, desc=f"epoch {epoch + 1}/{num_epochs}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            mixed, y_a, y_b, lam = mixup_data(images, labels, config["mixup_alpha"])
            exit_outputs, final_output, _ = model(mixed)
            outputs = exit_outputs + [final_output]
            loss_a = weighted_exit_loss(criterion, outputs, y_a, model.exit_loss_weights)
            loss_b = weighted_exit_loss(criterion, outputs, y_b, model.exit_loss_weights)
            loss = lam * loss_a + (1 - lam) * loss_b
            loss.backward()
            clipped_step(model, optimizer, loss)
            with torch.no_grad():
                exit_outputs, final_output, _ = model(images)
            update_agent(agent, exit_outputs + [final_output], labels)
        model.confidence_thresholds = agent.get_confidence_thresholds()

        model.eval()
        val_acc = accuracy(lambda x: routed_logits(*model(x)), val_loader, device)
        scheduler.step()
        if checkpoint.update(val_acc, model.state_dict):
            agent.save(agent_path)
        print(
            f"epoch {epoch + 1}: val accuracy {val_acc:.2f}%, best {checkpoint.best:.2f}%, "
            f"thresholds {model.confidence_thresholds}"
        )
        if checkpoint.should_stop:
            break


def main():
    ap = argparse.ArgumentParser(description="Train the AlexNet ANNs and the QDSNN on CIFAR-10")
    ap.add_argument("--model", required=True, choices=sorted(OUTPUT))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=config["batch_size"])
    ap.add_argument("--lr", type=float, default=config["learning_rate"])
    ap.add_argument("--output_model", help="default: the checkpoint name used by resilience/registry.py")
    ap.add_argument("--agent_output", default="results/rl_agent_qat.pkl")
    args = ap.parse_args()
    output = args.output_model or OUTPUT[args.model]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    train_loader, val_loader, _ = get_data_loaders(args.batch_size)

    if args.model == "branchy_quantized_snn":
        model = BranchyQuantizedSNN(config["num_classes"], config["beta"], config["num_steps"])
        model = prepare_for_qat(model).to(device)
        agent = QLearningAgent(n_exits=model.n_exits, **config["rl"])
        train_qdsnn(model, agent, train_loader, val_loader, device, args.lr, args.epochs, output, args.agent_output)
    else:
        network = AlexNet if args.model == "standard_alexnet" else BranchyAlexNet
        model = network(num_classes=config["num_classes"]).to(device)
        train_ann(model, train_loader, val_loader, device, args.lr, args.epochs, output)


if __name__ == "__main__":
    main()
