"""Deterministic seeding and Gymnasium environment construction helpers."""

from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_env(
    env_id: str, seed: int | None = None, render_mode: str | None = None
) -> gym.Env:
    """Create a Gymnasium environment and optionally seed its action/observation spaces."""
    env = gym.make(env_id, render_mode=render_mode)
    if seed is not None:
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
    return env
