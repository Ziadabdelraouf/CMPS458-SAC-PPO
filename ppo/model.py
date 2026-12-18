"""TorchRL PPO networks, environment transforms, objectives, and checkpoint helpers."""

from __future__ import annotations

import inspect
import multiprocessing
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn


def get_device() -> torch.device:
    """Select CUDA device when available and safe, otherwise CPU."""
    is_fork = multiprocessing.get_start_method() == "fork"
    return (
        torch.device(0)
        if torch.cuda.is_available() and not is_fork
        else torch.device("cpu")
    )


def build_actor_mlp(
    obs_dim: int,
    act_dim: int,
    num_cells: int = 256,
    device: torch.device | str = "cpu",
) -> nn.Sequential:
    """Build the 3-hidden-layer Tanh actor MLP outputting discrete action logits."""
    return nn.Sequential(
        nn.Linear(obs_dim, num_cells, device=device),
        nn.Tanh(),
        nn.Linear(num_cells, num_cells, device=device),
        nn.Tanh(),
        nn.Linear(num_cells, num_cells, device=device),
        nn.Tanh(),
        nn.Linear(num_cells, act_dim, device=device),
    )


def make_torchrl_env(
    env_id: str,
    device: torch.device,
    seed: int,
    init_norm_steps: int = 1000,
    obs_loc: torch.Tensor | None = None,
    obs_scale: torch.Tensor | None = None,
    check_specs: bool = True,
) -> tuple[Any, Any]:
    """Create a transformed TorchRL GymEnv with ObservationNorm, StepCounter, and RewardSum."""
    from torchrl.envs import (
        Compose,
        DoubleToFloat,
        ObservationNorm,
        RewardSum,
        StepCounter,
        TransformedEnv,
    )
    from torchrl.envs.libs.gym import GymEnv
    from torchrl.envs.utils import check_env_specs

    base_env = GymEnv(env_id, device=device, categorical_action_encoding=True)
    if obs_loc is not None and obs_scale is not None:
        obs_norm = ObservationNorm(
            in_keys=["observation"],
            loc=obs_loc.detach().clone().to(device),
            scale=obs_scale.detach().clone().to(device),
            standard_normal=True,
        )
    else:
        obs_norm = ObservationNorm(in_keys=["observation"], standard_normal=True)

    env = TransformedEnv(
        base_env,
        Compose(
            DoubleToFloat(),
            obs_norm,
            StepCounter(),
            RewardSum(),
        ),
    )
    env.set_seed(seed)

    if obs_loc is None or obs_scale is None:
        obs_norm.init_stats(num_iter=init_norm_steps, reduce_dim=0, cat_dim=0)

    if check_specs:
        check_env_specs(env)

    return env, obs_norm


def _extract_dims(env: Any) -> tuple[int, int]:
    """Extract observation dimension and discrete action count from TorchRL specs."""
    obs_dim = int(env.observation_spec["observation"].shape[-1])
    space = getattr(env.action_spec, "space", None)
    act_dim = int(space.n if hasattr(space, "n") else env.action_spec.n)
    return obs_dim, act_dim


def build_ppo_modules(
    env: Any,
    num_cells: int = 256,
    device: torch.device | str = "cpu",
) -> tuple[Any, Any]:
    """Build TorchRL Categorical ProbabilisticActor and ValueOperator modules."""
    from tensordict.nn import TensorDictModule
    from torchrl.modules import ProbabilisticActor, ValueOperator

    obs_dim, act_dim = _extract_dims(env)
    actor_net = build_actor_mlp(obs_dim, act_dim, num_cells=num_cells, device=device)
    actor_td = TensorDictModule(
        actor_net, in_keys=["observation"], out_keys=["logits"]
    )
    policy_module = ProbabilisticActor(
        module=actor_td,
        spec=env.action_spec,
        in_keys=["logits"],
        distribution_class=torch.distributions.Categorical,
        return_log_prob=True,
    )

    value_net = nn.Sequential(
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(1, device=device),
    )
    value_module = ValueOperator(module=value_net, in_keys=["observation"])

    with torch.no_grad():
        init_td = env.reset()
        policy_module(init_td)
        value_module(init_td)

    return policy_module, value_module


def build_ppo_objectives(
    policy_module: Any,
    value_module: Any,
    gamma: float,
    lmbda: float = 0.95,
    clip_epsilon: float = 0.2,
    entropy_eps: float = 1e-2,
    critic_coeff: float = 1.0,
    device: torch.device | str = "cpu",
) -> tuple[Any, Any]:
    """Build TorchRL GAE advantage module and ClipPPOLoss objective."""
    from torchrl.objectives import ClipPPOLoss
    from torchrl.objectives.value import GAE

    advantage_module = GAE(
        gamma=gamma,
        lmbda=lmbda,
        value_network=value_module,
        average_gae=True,
        device=device,
    )

    sig_params = inspect.signature(ClipPPOLoss.__init__).parameters
    critic_key = "critic_coeff" if "critic_coeff" in sig_params else "critic_coef"
    entropy_key = "entropy_coeff" if "entropy_coeff" in sig_params else "entropy_coef"

    loss_kwargs: dict[str, Any] = {
        "actor_network": policy_module,
        "critic_network": value_module,
        "clip_epsilon": clip_epsilon,
        "entropy_bonus": bool(entropy_eps),
        critic_key: critic_coeff,
        entropy_key: entropy_eps,
        "loss_critic_type": "smooth_l1",
    }
    loss_module = ClipPPOLoss(**loss_kwargs)
    return advantage_module, loss_module


def save_checkpoint(
    path: Path | str,
    policy_module: Any,
    value_module: Any,
    obs_norm: Any,
    meta: dict[str, Any],
) -> Path:
    """Persist PPO actor/critic weights, ObservationNorm stats, and run metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "actor_state_dict": policy_module[0].module.state_dict(),
        "critic_state_dict": value_module.module.state_dict(),
        "obs_loc": obs_norm.loc.detach().cpu(),
        "obs_scale": obs_norm.scale.detach().cpu(),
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
    meta = ckpt["meta"]
    actor_net = build_actor_mlp(
        obs_dim=int(meta["obs_dim"]),
        act_dim=int(meta["act_dim"]),
        num_cells=int(meta["num_cells"]),
        device=device,
    )
    actor_net.load_state_dict(ckpt["actor_state_dict"])
    actor_net.eval()

    obs_loc = ckpt["obs_loc"].to(device=device, dtype=torch.float32)
    obs_scale = ckpt["obs_scale"].to(device=device, dtype=torch.float32).clamp_min(1e-6)

    def policy_fn(obs: np.ndarray) -> int:
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            if obs_t.ndim == 1:
                obs_t = obs_t.unsqueeze(0)
            normed = (obs_t - obs_loc) / obs_scale
            logits = actor_net(normed)
            return int(torch.argmax(logits, dim=-1).item())

    return policy_fn
