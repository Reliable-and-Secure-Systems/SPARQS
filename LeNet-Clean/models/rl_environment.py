import os
import pickle

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        n_exits=2,
        n_confidence_bins=10,
        learning_rate=0.1,
        discount_factor=0.95,
        exploration_rate=0.5,
        exploration_decay=0.995,
        min_exploration_rate=0.01,
    ):
        self.n_exits = n_exits
        self.n_confidence_bins = n_confidence_bins
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration_rate = min_exploration_rate
        self.q_table = np.zeros((n_exits, n_confidence_bins, 2))
        self.visit_counts = np.zeros((n_exits, n_confidence_bins), dtype=np.int64)
        self.confidence_thresholds = [0.9] * n_exits
        self.episode = 0

    def get_state(self, exit_idx, confidence):
        confidence = float(np.clip(confidence, 0.0, 1.0))
        return exit_idx, min(int(confidence * self.n_confidence_bins), self.n_confidence_bins - 1)

    def select_action(self, state):
        if np.random.random() < self.exploration_rate:
            return np.random.randint(0, 2)
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state=None, done=False):
        self.visit_counts[state] += 1
        target = reward
        if not done and next_state is not None:
            target = reward + self.discount_factor * np.max(self.q_table[next_state])
        self.q_table[state][action] += self.learning_rate * (target - self.q_table[state][action])

    def end_episode(self):
        self.episode += 1
        self.exploration_rate = max(self.min_exploration_rate, self.exploration_rate * self.exploration_decay)
        self.confidence_thresholds = [self._threshold(i) for i in range(self.n_exits)]

    def _threshold(self, exit_idx):
        for b in range(self.n_confidence_bins):
            keep_going, leave = self.q_table[exit_idx, b]
            if self.visit_counts[exit_idx, b] and leave > keep_going:
                return b / self.n_confidence_bins
        return 0.9

    def get_confidence_thresholds(self):
        return self.confidence_thresholds

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(vars(self), f)

    def load(self, path):
        with open(path, "rb") as f:
            vars(self).update(pickle.load(f))
