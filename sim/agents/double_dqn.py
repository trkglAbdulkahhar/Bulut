"""Lightweight Double DQN implementation with optional Safe-RL action masking.

Designed for fast CPU training and seamless inference loading inside the Layer 2
Docker DRL Scheduler (`cluster/scheduler`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim.agents.safe_shield import SafeSLAShield, ShieldResult


@dataclass
class DDQNConfig:
    state_dim: int = 22
    action_dim: int = 8
    hidden_dim: int = 128
    gamma: float = 0.95
    lr: float = 1e-3
    lr_min: float = 1.5e-4
    batch_size: int = 128
    buffer_capacity: int = 60_000
    min_buffer_size: int = 1_500
    tau: float = 0.005
    update_every: int = 4
    grad_clip_norm: float = 5.0
    eps_start: float = 1.0
    eps_end: float = 0.03
    eps_decay_steps: int = 65_000
    use_safe_shield: bool = True
    seed: int = 42


class QNetwork(nn.Module):
    """Lightweight 2-hidden-layer MLP mapping 22-dim state -> 8 discrete Q-values."""

    def __init__(self, state_dim: int = 22, action_dim: int = 8, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-size NumPy circular replay buffer storing action masks for Safe Double DQN."""

    def __init__(self, capacity: int, state_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_masks = np.ones((capacity, action_dim), dtype=bool)
        self.ptr = 0
        self.size = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = float(done)
        self.next_masks[self.ptr] = next_mask
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
            self.next_masks[idx],
        )

    def __len__(self) -> int:
        return self.size


class DoubleDQNAgent:
    """Double DQN with Polyak target updates and optional Safe-RL action masking."""

    def __init__(self, cfg: DDQNConfig, device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(cfg.seed)

        torch.manual_seed(cfg.seed)
        self.online_net = QNetwork(cfg.state_dim, cfg.action_dim, cfg.hidden_dim).to(self.device)
        self.target_net = QNetwork(cfg.state_dim, cfg.action_dim, cfg.hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_capacity, cfg.state_dim, cfg.action_dim)
        self.total_steps = 0

    def epsilon(self) -> float:
        frac = min(1.0, self.total_steps / max(1, self.cfg.eps_decay_steps))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    @torch.no_grad()
    def predict_q(self, state: np.ndarray) -> np.ndarray:
        s_t = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        q_t = self.online_net(s_t).squeeze(0).cpu().numpy()
        return q_t

    def select_action(
        self,
        state: np.ndarray,
        shield: Optional[SafeSLAShield] = None,
        shield_result: Optional[ShieldResult] = None,
        training: bool = False,
    ) -> Tuple[int, bool]:
        """Select action with optional Safe-RL masking. Returns (action, shield_intervened)."""
        q_vals = self.predict_q(state)
        explore = training and (self.rng.random() < self.epsilon())

        if explore:
            raw_action = int(self.rng.integers(0, self.cfg.action_dim))
        else:
            raw_action = int(np.argmax(q_vals))

        if self.cfg.use_safe_shield and shield is not None and shield_result is not None:
            return shield.filter_action(
                proposed_action=raw_action,
                q_values=q_vals,
                shield_result=shield_result,
                rng=self.rng,
                explore=explore,
            )

        return raw_action, False

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        self.buffer.push(state, action, reward, next_state, done, next_mask)
        self.total_steps += 1

    def update(self, progress_frac: float = 0.0) -> Optional[float]:
        if len(self.buffer) < self.cfg.min_buffer_size:
            return None
        if self.total_steps % self.cfg.update_every != 0:
            return None

        # Cosine LR annealing for smooth late-training convergence
        cos_lr = self.cfg.lr_min + 0.5 * (self.cfg.lr - self.cfg.lr_min) * (
            1.0 + np.cos(np.pi * min(1.0, progress_frac))
        )
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(cos_lr)

        s, a, r, ns, d, nmask = self.buffer.sample(self.cfg.batch_size, self.rng)

        s_t = torch.from_numpy(s).to(self.device)
        a_t = torch.from_numpy(a).unsqueeze(1).to(self.device)
        r_t = torch.from_numpy(r).unsqueeze(1).to(self.device)
        ns_t = torch.from_numpy(ns).to(self.device)
        d_t = torch.from_numpy(d).unsqueeze(1).to(self.device)

        q_pred = self.online_net(s_t).gather(1, a_t)

        with torch.no_grad():
            next_q_online = self.online_net(ns_t)
            if self.cfg.use_safe_shield:
                nmask_t = torch.from_numpy(nmask).to(self.device)
                has_safe = nmask_t.any(dim=1, keepdim=True)
                masked_next_q = next_q_online.masked_fill(~nmask_t, -1e9)
                # Where no action is safe, fall back to unmasked argmax
                eff_next_q = torch.where(has_safe, masked_next_q, next_q_online)
                next_actions = eff_next_q.argmax(dim=1, keepdim=True)
            else:
                next_actions = next_q_online.argmax(dim=1, keepdim=True)

            next_q_target = self.target_net(ns_t).gather(1, next_actions)
            target = r_t + self.cfg.gamma * (1.0 - d_t) * next_q_target

        loss = F.smooth_l1_loss(q_pred, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.cfg.grad_clip_norm)
        self.optimizer.step()

        # Soft Polyak target update
        tau = self.cfg.tau
        with torch.no_grad():
            for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
                tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)

        return float(loss.item())

    def save(self, path: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.online_net.state_dict(),
            "ddqn_config": asdict(self.cfg),
            "meta": extra_meta or {},
        }
        torch.save(payload, out)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "DoubleDQNAgent":
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        cfg = DDQNConfig(**ckpt["ddqn_config"])
        agent = cls(cfg, device=device)
        agent.online_net.load_state_dict(ckpt["state_dict"])
        agent.target_net.load_state_dict(ckpt["state_dict"])
        agent.online_net.eval()
        agent.target_net.eval()
        return agent
