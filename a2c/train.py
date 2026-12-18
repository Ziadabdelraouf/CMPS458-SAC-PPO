"""Standalone TorchRL A2C training, sweep, and evaluation entrypoint."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
import torch

import config
from a2c.model import (
    build_a2c_modules,
    build_a2c_objectives,
    get_device,
    load_policy_fn,
    make_torchrl_env,
    save_checkpoint,
)
from utils.seeding import set_seed
from utils.wandb_logger import WandbLogger


def evaluate_policy(
    eval_env: Any,
    policy_module: Any,
    num_episodes: int = config.EVAL_EPISODES_PERIODIC,
    max_steps: int = 1000,
    seed_offset: int = 2000,
) -> tuple[float, float]:
    """Run deterministic TorchRL rollouts and return (mean_reward, mean_duration)."""
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    rewards: list[float] = []
    durations: list[int] = []
    with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
        for ep in range(num_episodes):
            eval_env.set_seed(seed_offset + ep)
            rollout = eval_env.rollout(max_steps, policy_module, break_when_any_done=True)
            rewards.append(float(rollout["next", "reward"].sum().item()))
            durations.append(int(rollout.batch_size[0]))

    return float(np.mean(rewards)), float(np.mean(durations))


def _extract_completed_episodes(tensordict_data: Any) -> list[tuple[float, int]]:
    """Extract (episode_reward, episode_length) pairs from a collected TorchRL batch."""
    done_mask = tensordict_data["next", "done"].squeeze(-1).bool()
    done_indices = torch.nonzero(done_mask, as_tuple=False).reshape(-1).tolist()
    if not done_indices:
        return []

    ep_rewards = tensordict_data["next", "episode_reward"].reshape(-1)
    ep_lengths = tensordict_data["next", "step_count"].reshape(-1)
    return [
        (float(ep_rewards[idx].item()), int(ep_lengths[idx].item()))
        for idx in done_indices
    ]


def train_single(
    env_id: str,
    gamma: float,
    lr: float,
    seed: int,
    total_frames: int,
    frames_per_batch: int = 50,
    num_cells: int = 256,
    lmbda: float = 0.95,
    entropy_coef: float = 1e-2,
    critic_coef: float = 1.0,
    max_grad_norm: float = 1.0,
    no_lr_decay: bool = False,
    tags: list[str] | None = None,
    use_wandb: bool = True,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train a single TorchRL A2C agent and return its run summary."""
    try:
        from torchrl.collectors import Collector
    except ImportError:
        from torchrl.collectors import SyncDataCollector as Collector
    from tqdm import tqdm

    warnings.filterwarnings("ignore")
    config.ensure_dirs()
    set_seed(seed)
    device = device or get_device()

    env, obs_norm = make_torchrl_env(env_id=env_id, device=device, seed=seed)
    eval_env, _ = make_torchrl_env(
        env_id=env_id,
        device=device,
        seed=seed + 1000,
        obs_loc=obs_norm.loc,
        obs_scale=obs_norm.scale,
        check_specs=False,
    )

    policy_module, value_module = build_a2c_modules(
        env, num_cells=num_cells, device=device
    )
    advantage_module, loss_module = build_a2c_objectives(
        policy_module=policy_module,
        value_module=value_module,
        gamma=gamma,
        lmbda=lmbda,
        entropy_eps=entropy_coef,
        critic_coeff=critic_coef,
        device=device,
    )

    obs_dim = int(env.observation_spec["observation"].shape[-1])
    space = getattr(env.action_spec, "space", None)
    act_dim = int(space.n if hasattr(space, "n") else env.action_spec.n)

    collector = Collector(
        env,
        policy_module,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        split_trajs=False,
        device=device,
    )

    optim = torch.optim.Adam(loss_module.parameters(), lr=lr)
    num_batches = max(1, total_frames // frames_per_batch)
    scheduler = (
        None
        if no_lr_decay
        else torch.optim.lr_scheduler.CosineAnnealingLR(optim, num_batches, 0.0)
    )

    logger = WandbLogger(
        algo="a2c",
        env_id=env_id,
        gamma=gamma,
        lr=lr,
        seed=seed,
        tags=tags,
        extra_config={
            "total_frames": total_frames,
            "frames_per_batch": frames_per_batch,
            "num_cells": num_cells,
            "lmbda": lmbda,
            "entropy_coef": entropy_coef,
            "critic_coef": critic_coef,
            "max_grad_norm": max_grad_norm,
            "lr_decay": not no_lr_decay,
        },
        enabled=use_wandb,
    )

    best_eval_reward = float("-inf")
    best_ckpt_path = config.checkpoint_path("a2c", env_id, gamma, lr, tag="best")
    saved_ckpt_path: Path | None = None
    recent_rewards: deque[float] = deque(maxlen=20)
    actor_losses: list[float] = []
    critic_losses: list[float] = []
    entropy_losses: list[float] = []
    episode_count = 0
    total_steps = 0
    log_interval_steps = 1000
    next_log_step = min(log_interval_steps, total_frames)
    next_eval_step = min(config.EVAL_INTERVAL_STEPS, total_frames)
    start_time = time.perf_counter()

    pbar = tqdm(total=total_frames, desc=f"A2C {env_id} g={gamma} lr={config.format_lr(lr)}")
    try:
        for tensordict_data in collector:
            with torch.no_grad():
                advantage_module(tensordict_data)

            loss_vals = loss_module(tensordict_data)
            loss_value = loss_vals["loss_objective"] + loss_vals["loss_critic"]
            has_entropy = "loss_entropy" in loss_vals.keys()
            if has_entropy:
                loss_value = loss_value + loss_vals["loss_entropy"]

            optim.zero_grad()
            loss_value.backward()
            torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
            optim.step()

            actor_losses.append(float(loss_vals["loss_objective"].detach().item()))
            critic_losses.append(float(loss_vals["loss_critic"].detach().item()))
            entropy_losses.append(
                float(loss_vals["loss_entropy"].detach().item()) if has_entropy else 0.0
            )

            batch_steps = int(tensordict_data.numel())
            total_steps += batch_steps
            pbar.update(batch_steps)
            wall_time_sec = time.perf_counter() - start_time

            for ep_reward, ep_length in _extract_completed_episodes(tensordict_data):
                episode_count += 1
                recent_rewards.append(ep_reward)
                moving_avg_20 = float(np.mean(recent_rewards))
                logger.log_episode(
                    episode=episode_count,
                    reward=ep_reward,
                    length=ep_length,
                    moving_avg_20=moving_avg_20,
                    total_steps=total_steps,
                    wall_time_sec=wall_time_sec,
                )

            if total_steps >= next_log_step or total_steps >= total_frames:
                logger.log_update(
                    {
                        "actor_loss": float(np.mean(actor_losses)),
                        "critic_loss": float(np.mean(critic_losses)),
                        "entropy_loss": float(np.mean(entropy_losses)),
                        "lr": float(optim.param_groups[0]["lr"]),
                    },
                    total_steps=total_steps,
                )
                actor_losses.clear()
                critic_losses.clear()
                entropy_losses.clear()
                while next_log_step <= total_steps:
                    next_log_step += log_interval_steps

            if total_steps >= next_eval_step or total_steps >= total_frames:
                mean_eval_reward, mean_eval_duration = evaluate_policy(
                    eval_env=eval_env,
                    policy_module=policy_module,
                )
                logger.log_eval(
                    mean_reward=mean_eval_reward,
                    mean_duration=mean_eval_duration,
                    total_steps=total_steps,
                )
                if mean_eval_reward >= best_eval_reward:
                    best_eval_reward = mean_eval_reward
                    saved_ckpt_path = save_checkpoint(
                        best_ckpt_path,
                        policy_module=policy_module,
                        value_module=value_module,
                        obs_norm=obs_norm,
                        meta={
                            "algo": "a2c",
                            "env_id": env_id,
                            "obs_dim": obs_dim,
                            "act_dim": act_dim,
                            "num_cells": num_cells,
                            "gamma": gamma,
                            "lr": lr,
                            "seed": seed,
                            "total_steps": total_steps,
                            "best_eval_reward": best_eval_reward,
                        },
                    )
                while next_eval_step <= total_steps:
                    next_eval_step += config.EVAL_INTERVAL_STEPS

                pbar.set_postfix(
                    eval_rew=f"{mean_eval_reward:.1f}",
                    best=f"{best_eval_reward:.1f}",
                )

            if scheduler is not None:
                scheduler.step()
    finally:
        pbar.close()
        collector.shutdown()
        eval_env.close()
        env.close()

    total_wall_time = time.perf_counter() - start_time
    mean_last_20 = float(np.mean(recent_rewards)) if recent_rewards else float("nan")
    logger.finish(
        wall_time_sec=total_wall_time,
        best_eval_reward=best_eval_reward,
        mean_last_20_reward=mean_last_20,
        checkpoint_path=saved_ckpt_path,
    )

    summary = {
        "env_id": env_id,
        "gamma": gamma,
        "lr": lr,
        "best_eval_reward": best_eval_reward,
        "mean_last_20_reward": mean_last_20,
        "wall_time_sec": total_wall_time,
        "checkpoint": str(saved_ckpt_path) if saved_ckpt_path else "",
    }
    print(
        f"[A2C] env={env_id} gamma={gamma} lr={config.format_lr(lr)} "
        f"best_eval={best_eval_reward:.2f} time={total_wall_time:.1f}s "
        f"ckpt={summary['checkpoint']}"
    )
    return summary


def run_eval_only(env_id: str, checkpoint: str, device: torch.device) -> None:
    """Evaluate a saved A2C checkpoint for 100 episodes and record video."""
    try:
        from utils.eval_video import record_agent_video, run_100_tests
    except ImportError as exc:
        raise ImportError(
            "utils/eval_video.py is not present yet. Merge Person 2's "
            "feat/sac-eval-video branch first before running --eval-only."
        ) from exc

    policy_fn = load_policy_fn(checkpoint, device=device)
    run_100_tests(policy_fn=policy_fn, env_id=env_id, algo_name="a2c")
    record_agent_video(policy_fn=policy_fn, env_id=env_id, algo_name="a2c")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for TorchRL A2C training and evaluation."""
    parser = argparse.ArgumentParser(description="Standalone TorchRL A2C runner")
    parser.add_argument("--env", default="CartPole-v1", choices=config.ENVS)
    parser.add_argument("--all-envs", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--frames-per-batch", type=int, default=50)
    parser.add_argument("--num-cells", type=int, default=256)
    parser.add_argument("--lmbda", type=float, default=0.95)
    parser.add_argument("--entropy-coef", type=float, default=1e-2)
    parser.add_argument("--critic-coef", type=float, default=1.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--no-lr-decay", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    """Run A2C training, sweeps, or evaluation from CLI arguments."""
    args = parse_args()
    device = get_device()

    if args.eval_only:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required when --eval-only is set.")
        run_eval_only(env_id=args.env, checkpoint=args.checkpoint, device=device)
        return

    target_envs = config.ENVS if args.all_envs else [args.env]
    hp_pairs = config.HP_GRID if args.sweep else [(args.gamma, args.lr)]
    tags = [args.tag] if args.tag else None

    results: list[dict[str, Any]] = []
    for env_id in target_envs:
        total_frames = args.steps or config.STEP_BUDGETS[env_id]
        for gamma, lr in hp_pairs:
            summary = train_single(
                env_id=env_id,
                gamma=gamma,
                lr=lr,
                seed=args.seed,
                total_frames=total_frames,
                frames_per_batch=args.frames_per_batch,
                num_cells=args.num_cells,
                lmbda=args.lmbda,
                entropy_coef=args.entropy_coef,
                critic_coef=args.critic_coef,
                max_grad_norm=args.max_grad_norm,
                no_lr_decay=args.no_lr_decay,
                tags=tags,
                use_wandb=not args.no_wandb,
                device=device,
            )
            results.append(summary)

    if len(results) > 1:
        print("\n=== A2C Summary ===")
        for row in results:
            print(
                f"{row['env_id']:15s} | g={row['gamma']} | lr={config.format_lr(row['lr']):5s} "
                f"| best_eval={row['best_eval_reward']:7.2f} | time={row['wall_time_sec']:6.1f}s"
            )


if __name__ == "__main__":
    main()
