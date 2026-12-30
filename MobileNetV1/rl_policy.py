import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
import data as D
from convert import load_network

AGENT = dict(
    n_confidence_bins=10,
    learning_rate=0.1,
    discount_factor=0.9,
    exploration_rate=0.5,
    exploration_decay=0.995,
    min_exploration_rate=0.01,
)
ALPHA, N_EXITS, N_STAGES = 0.3, 2, 3


def q_learning_agent():
    path = os.path.join(C.ROOT, "LeNet-Clean", "models", "rl_environment.py")
    spec = importlib.util.spec_from_file_location("rl_environment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.QLearningAgent(n_exits=N_EXITS, **AGENT)


def update(agent, confidence, pred, labels):
    steps = [(t, e) for t in range(confidence.shape[1]) for e in range(N_EXITS)]
    for i, label in enumerate(labels):
        for k, (t, e) in enumerate(steps):
            state = agent.get_state(e, confidence[i, t, e])
            if agent.select_action(state) == 1:
                saving = (N_STAGES - (e + 1)) / N_STAGES
                agent.update(state, 1, 1.0 + ALPHA * saving if pred[i, t, e] == label else -1.0, done=True)
                break
            if k == len(steps) - 1:
                agent.update(state, 0, 1.0 if pred[i, t, 2] == label else -1.0, done=True)
            else:
                t_next, e_next = steps[k + 1]
                next_state = agent.get_state(e_next, confidence[i, t_next, e_next])
                agent.update(state, 0, 0.0, next_state=next_state, done=False)
    agent.end_episode()


@torch.no_grad()
def record_exits(model, neurons, T, device):
    confidence, pred, labels = [], [], []
    for x, y in D.batches(D.MNIST(), "train", 500, device):
        for _, neuron in neurons:
            neuron.reset()
        acc, per_tick = [0.0] * N_STAGES, []
        for _ in range(T):
            acc = [C.EXIT_DECAY * a + o for a, o in zip(acc, model.forward_all(x))]
            per_tick.append(torch.stack([torch.softmax(a, 1) for a in acc], 1).max(2))
        confidence.append(torch.stack([p.values for p in per_tick], 1).cpu())
        pred.append(torch.stack([p.indices for p in per_tick], 1).cpu())
        labels.append(y.cpu())
    return [torch.cat(v).numpy() for v in (confidence, pred, labels)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = C.snn_checkpoint(args.seed)
    model, neurons = load_network(checkpoint, "qcfs")
    confidence, pred, labels = record_exits(model.to(device), neurons, args.T, device)

    np.random.seed(args.seed)
    agent = q_learning_agent()
    for epoch in range(args.epochs):
        order = np.random.permutation(len(labels))
        for s in range(0, len(labels), args.bs):
            batch = order[s : s + args.bs]
            update(agent, confidence[batch], pred[batch], labels[batch])
        print("epoch", epoch + 1, "thresholds", agent.confidence_thresholds, flush=True)
    policy = dict(
        thresholds=[float(t) for t in agent.confidence_thresholds],
        T=args.T,
        seed=args.seed,
        episodes=agent.episode,
        agent=AGENT,
        alpha=ALPHA,
        visits=agent.visit_counts.tolist(),
        q_table=agent.q_table.tolist(),
    )
    with open(os.path.join(os.path.dirname(checkpoint), "rl_policy.json"), "w") as f:
        json.dump(policy, f, indent=1)


if __name__ == "__main__":
    main()
