"""Discrete Soft Actor-Critic in PyTorch (categorical policy, twin Q networks)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def get_device() -> torch.device:
    return torch.device('cpu')


def build_mlp(obs_dim: int, act_dim: int, num_cells: int = 128) -> nn.Sequential:
    return nn.Sequential(nn.Linear(obs_dim, num_cells), nn.ReLU(),
                         nn.Linear(num_cells, num_cells), nn.ReLU(),
                         nn.Linear(num_cells, act_dim))


class ReplayBuffer:
    """Fixed-size circular buffer; sample transitions uniformly with replacement."""
    def __init__(self, obs_dim: int, capacity: int, seed: int):
        if capacity < 1:
            raise ValueError('capacity must be positive')
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.rng = np.random.default_rng(seed)
        self.obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.float32)

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, terminated
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size: int, device: torch.device):
        if not self.size:
            raise ValueError('Cannot sample an empty replay buffer')
        i = self.rng.integers(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(a[i], device=device) for a in
                     (self.obs, self.actions, self.rewards, self.next_obs, self.terminated))


def soft_value(logits, q1, q2, alpha):
    """Exact discrete expectation, no sampled action or reparameterization needed."""
    log_p = F.log_softmax(logits, dim=-1)
    return (log_p.exp() * (torch.minimum(q1, q2) - alpha * log_p)).sum(dim=-1)


class SACAgent:
    def __init__(self, obs_dim: int, act_dim: int, gamma: float, lr: float,
                 num_cells: int = 128, tau: float = 0.005, alpha: float = 0.2,
                 target_entropy_ratio: float = 0.5, auto_alpha: bool = True,
                 obs_loc=None, obs_scale=None, device='cpu'):
        self.device = torch.device(device)
        self.obs_dim, self.act_dim, self.num_cells = obs_dim, act_dim, num_cells
        self.gamma, self.lr, self.tau, self.auto_alpha = gamma, lr, tau, auto_alpha
        self.target_entropy = target_entropy_ratio * math.log(act_dim)
        self.obs_loc = torch.as_tensor(np.zeros(obs_dim) if obs_loc is None else obs_loc,
                                       dtype=torch.float32, device=self.device)
        self.obs_scale = torch.as_tensor(np.ones(obs_dim) if obs_scale is None else obs_scale,
                                         dtype=torch.float32, device=self.device).clamp_min(1e-6)
        self.actor = build_mlp(obs_dim, act_dim, num_cells).to(self.device)
        self.q1 = build_mlp(obs_dim, act_dim, num_cells).to(self.device)
        self.q2 = build_mlp(obs_dim, act_dim, num_cells).to(self.device)
        self.target_q1 = copy.deepcopy(self.q1).requires_grad_(False)
        self.target_q2 = copy.deepcopy(self.q2).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=lr)
        self.log_alpha = torch.tensor(math.log(alpha), device=self.device, requires_grad=auto_alpha)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr) if auto_alpha else None

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def normalize(self, obs):
        return ((obs - self.obs_loc) / self.obs_scale).clamp(-10, 10)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False) -> int:
        x = self.normalize(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        logits = self.actor(x)
        if deterministic:
            return int(logits.argmax(dim=-1).item())
        return int(torch.distributions.Categorical(logits=logits).sample().item())

    def update(self, batch) -> dict[str, float]:
        obs, action, reward, next_obs, terminated = batch
        obs, next_obs = self.normalize(obs), self.normalize(next_obs)
        alpha = self.alpha.detach()
        # Bootstrap on time-limit truncation, but NOT on true termination.
        with torch.no_grad():
            target = reward + self.gamma * (1.0 - terminated) * soft_value(
                self.actor(next_obs), self.target_q1(next_obs), self.target_q2(next_obs), alpha)
        q1 = self.q1(obs).gather(1, action[:, None]).squeeze(1)
        q2 = self.q2(obs).gather(1, action[:, None]).squeeze(1)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_([*self.q1.parameters(), *self.q2.parameters()], 10.0)
        self.critic_opt.step()

        with torch.no_grad():
            min_q = torch.minimum(self.q1(obs), self.q2(obs))
        log_p = F.log_softmax(self.actor(obs), dim=-1)
        p = log_p.exp()
        actor_loss = (p * (alpha * log_p - min_q)).sum(-1).mean()
        entropy = -(p * log_p).sum(-1).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        alpha_loss = torch.zeros((), device=self.device)
        if self.alpha_opt is not None:
            alpha_loss = self.log_alpha * (entropy.detach() - self.target_entropy)
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                self.log_alpha.clamp_(-12, 5)

        with torch.no_grad():
            for target_net, online in ((self.target_q1, self.q1), (self.target_q2, self.q2)):
                for t, q in zip(target_net.parameters(), online.parameters()):
                    t.lerp_(q, self.tau)
        return {'actor_loss': float(actor_loss.detach()), 'critic_loss': float(critic_loss.detach()),
                'alpha_loss': float(alpha_loss.detach()), 'alpha': float(self.alpha.detach()),
                'entropy': float(entropy.detach()), 'mean_target_q': float(target.mean())}

    def save(self, path: Path | str, meta: dict) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'actor_state_dict': self.actor.state_dict(),
                    'q1_state_dict': self.q1.state_dict(), 'q2_state_dict': self.q2.state_dict(),
                    'target_q1_state_dict': self.target_q1.state_dict(),
                    'target_q2_state_dict': self.target_q2.state_dict(),
                    'log_alpha': self.log_alpha.detach().cpu(),
                    'obs_loc': self.obs_loc.cpu(), 'obs_scale': self.obs_scale.cpu(),
                    'meta': {**meta, 'algo': 'sac', 'obs_dim': self.obs_dim,
                             'act_dim': self.act_dim, 'num_cells': self.num_cells,
                             'gamma': self.gamma, 'lr': self.lr}}, path)
        return path


def load_policy_fn(path: Path | str, device='cpu') -> Callable[[np.ndarray], int]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    meta = ckpt['meta']
    actor = build_mlp(meta['obs_dim'], meta['act_dim'], meta['num_cells']).to(device)
    actor.load_state_dict(ckpt['actor_state_dict'])
    actor.eval()
    loc, scale = ckpt['obs_loc'].to(device), ckpt['obs_scale'].to(device).clamp_min(1e-6)

    @torch.no_grad()
    def policy_fn(obs):
        x = ((torch.as_tensor(obs, dtype=torch.float32, device=device) - loc) / scale).clamp(-10, 10)
        return int(actor(x).argmax(dim=-1).item())
    return policy_fn
