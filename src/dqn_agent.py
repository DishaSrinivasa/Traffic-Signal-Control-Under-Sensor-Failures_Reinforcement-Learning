"""
Deep Q-Network agent with experience replay and target network.
"""

import numpy as np
from collections import deque
import random
from typing import Optional


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (np.array(s, dtype=np.float32),
                np.array(a),
                np.array(r, dtype=np.float32),
                np.array(s2, dtype=np.float32),
                np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


class MLP:
    """Pure-numpy two-layer MLP to avoid torch/tf dependency."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / in_dim)
        scale2 = np.sqrt(2.0 / hidden)
        self.W1 = rng.standard_normal((in_dim, hidden)).astype(np.float32) * scale1
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.standard_normal((hidden, out_dim)).astype(np.float32) * scale2
        self.b2 = np.zeros(out_dim, dtype=np.float32)
        # Adam state
        self._init_adam()

    def _init_adam(self):
        self.m = [np.zeros_like(p) for p in self._params()]
        self.v = [np.zeros_like(p) for p in self._params()]
        self.t = 0

    def _params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._h = np.maximum(0, x @ self.W1 + self.b1)
        return self._h @ self.W2 + self.b2

    def copy_weights_from(self, other: "MLP"):
        self.W1[:] = other.W1
        self.b1[:] = other.b1
        self.W2[:] = other.W2
        self.b2[:] = other.b2

    def backward_and_update(
        self,
        x: np.ndarray,
        targets: np.ndarray,
        actions: np.ndarray,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        """Compute TD loss gradient for chosen actions and Adam-step."""
        q = self.forward(x)                        # (B, A)
        preds = q[np.arange(len(actions)), actions] # (B,)
        err = preds - targets                       # (B,)
        loss = np.mean(err ** 2)

        # output layer grad
        dout = np.zeros_like(q)
        dout[np.arange(len(actions)), actions] = 2 * err / len(actions)

        dW2 = self._h.T @ dout                     # (H, A)
        db2 = dout.sum(0)
        dh = dout @ self.W2.T                      # (B, H)
        dh_relu = dh * (self._h > 0)
        dW1 = x.T @ dh_relu
        db1 = dh_relu.sum(0)

        grads = [dW1, db1, dW2, db2]
        self.t += 1
        for i, (p, g) in enumerate(zip(self._params(), grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * g ** 2
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return loss


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 50_000,
        target_update_freq: int = 500,
        batch_size: int = 64,
        warmup: int = 1000,
        seed: int = 0,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = (eps_start - eps_end) / eps_decay_steps
        self.target_update_freq = target_update_freq
        self.batch_size = batch_size
        self.warmup = warmup
        self.lr = lr
        self.steps = 0

        self.online = MLP(obs_dim, hidden, n_actions, seed)
        self.target = MLP(obs_dim, hidden, n_actions, seed)
        self.target.copy_weights_from(self.online)
        self.buf = ReplayBuffer()

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        if not greedy and np.random.random() < self.eps:
            return np.random.randint(self.n_actions)
        q = self.online.forward(obs.reshape(1, -1))
        return int(np.argmax(q))

    def push(self, s, a, r, s2, done):
        self.buf.push(s, a, r, s2, done)

    def update(self) -> Optional[float]:
        if len(self.buf) < self.warmup:
            return None
        s, a, r, s2, d = self.buf.sample(self.batch_size)
        q_next = self.target.forward(s2).max(axis=1)
        targets = r + self.gamma * q_next * (1 - d)
        loss = self.online.backward_and_update(s, targets, a, lr=self.lr)
        self.steps += 1
        self.eps = max(self.eps_end, self.eps - self.eps_decay)
        if self.steps % self.target_update_freq == 0:
            self.target.copy_weights_from(self.online)
        return loss
