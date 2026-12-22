"""Pure PyTorch PPO networks and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def get_device() -> torch.device:
    """Select CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_actor_mlp(
    obs_dim: int,
    act_dim: int,
    num_cells: int = 128,
    device: torch.device | str = "cpu",
) -> nn.Sequential:
    """Build a 2-hidden-layer ReLU actor MLP outputting discrete action logits."""
    return nn.Sequential(
        nn.Linear(obs_dim, num_cells, device=device),
        nn.ReLU(),
        nn.Linear(num_cells, num_cells, device=device),
        nn.ReLU(),
        nn.Linear(num_cells, act_dim, device=device),
    )


def build_critic_mlp(
    obs_dim: int,
    num_cells: int = 128,
    device: torch.device | str = "cpu",
) -> nn.Sequential:
    """Build a 2-hidden-layer ReLU critic MLP outputting scalar state value V(s)."""
    return nn.Sequential(
        nn.Linear(obs_dim, num_cells, device=device),
        nn.ReLU(),
        nn.Linear(num_cells, num_cells, device=device),
        nn.ReLU(),
        nn.Linear(num_cells, 1, device=device),
    )


def build_ppo_networks(
    obs_dim: int,
    act_dim: int,
    num_cells: int = 128,
    device: torch.device | str = "cpu",
) -> tuple[nn.Sequential, nn.Sequential]:
    """Build separate actor and critic MLPs for vanilla discrete PPO."""
    actor = build_actor_mlp(obs_dim, act_dim, num_cells=num_cells, device=device)
    critic = build_critic_mlp(obs_dim, num_cells=num_cells, device=device)
    return actor, critic


class CategoricalActor(nn.Module):
    """Spinning Up-style categorical policy module wrapping the discrete actor MLP."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_cells: int = 128,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.net = build_actor_mlp(obs_dim, act_dim, num_cells=num_cells, device=device)

    def forward(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor | None]:
        """Return (Categorical distribution, optional log_prob(act))."""
        dist = Categorical(logits=self.net(obs))
        logp_a = dist.log_prob(act) if act is not None else None
        return dist, logp_a


class Critic(nn.Module):
    """Spinning Up-style state-value module outputting flattened V(s)."""

    def __init__(
        self,
        obs_dim: int,
        num_cells: int = 128,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.net = build_critic_mlp(obs_dim, num_cells=num_cells, device=device)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return V(s) with trailing singleton dimension squeezed (preserves batch dim)."""
        return torch.squeeze(self.net(obs), -1)


class MLPActorCritic(nn.Module):
    """Spinning Up-style discrete Actor-Critic container for PPO-Clip."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_cells: int = 128,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.pi = CategoricalActor(obs_dim, act_dim, num_cells=num_cells, device=device)
        self.v = Critic(obs_dim, num_cells=num_cells, device=device)

    def step(self, obs: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample action and return NumPy arrays (a, v, logp_a) without tracking grads."""
        with torch.no_grad():
            pi, _ = self.pi(obs)
            a = pi.sample()
            logp_a = pi.log_prob(a)
            v = self.v(obs)
        return a.cpu().numpy(), v.cpu().numpy(), logp_a.cpu().numpy()

    def act(self, obs: torch.Tensor) -> np.ndarray:
        """Sample and return NumPy action array for the given observation tensor."""
        return self.step(obs)[0]

    def act_deterministic(self, obs: torch.Tensor) -> int:
        """Return the greedy discrete action index for evaluation."""
        with torch.no_grad():
            return int(torch.argmax(self.pi.net(obs), dim=-1).item())


def save_checkpoint(
    path: Path | str,
    actor: nn.Module,
    critic: nn.Module,
    meta: dict[str, Any],
) -> Path:
    """Persist PPO actor/critic weights and run metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "meta": meta,
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_policy_fn(
    path: Path | str,
    device: torch.device | str = "cpu",
) -> Callable[[np.ndarray], int]:
    """Load a saved PPO checkpoint into a standalone deterministic policy_fn(obs) -> int."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "obs_loc" in ckpt or "obs_scale" in ckpt:
        raise ValueError(
            f"Checkpoint '{path}' was saved by the legacy TorchRL PPO implementation "
            "(contains ObservationNorm stats 'obs_loc'/'obs_scale' and a 3-layer Tanh "
            "network) and is incompatible with pure-PyTorch ppo/model.py. "
            "Retrain with `python -m ppo.train` to generate a compatible checkpoint."
        )
    meta = ckpt["meta"]
    actor = build_actor_mlp(
        obs_dim=int(meta["obs_dim"]),
        act_dim=int(meta["act_dim"]),
        num_cells=int(meta["num_cells"]),
        device=device,
    )
    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()

    def policy_fn(obs: np.ndarray) -> int:
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            if obs_t.ndim == 1:
                obs_t = obs_t.unsqueeze(0)
            logits = actor(obs_t)
            return int(torch.argmax(logits, dim=-1).item())

    return policy_fn
