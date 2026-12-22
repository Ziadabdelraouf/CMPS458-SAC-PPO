"""Standalone vanilla pure-PyTorch A2C training, sweep, and evaluation entrypoint."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

import config
from a2c.model import (
    build_a2c_networks,
    get_device,
    load_policy_fn,
    save_checkpoint,
)
from utils.seeding import make_env, set_seed
from utils.wandb_logger import WandbLogger


def evaluate_policy(
    env_id: str,
    actor: nn.Module,
    device: torch.device,
    num_episodes: int = config.EVAL_EPISODES_PERIODIC,
    seed_offset: int = 2000,
) -> tuple[float, float]:
    """Run deterministic Gymnasium rollouts and return (mean_reward, mean_duration)."""
    eval_env = make_env(env_id)
    was_training = actor.training
    actor.eval()
    rewards: list[float] = []
    durations: list[int] = []
    try:
        with torch.no_grad():
            for ep in range(num_episodes):
                obs, _ = eval_env.reset(seed=seed_offset + ep)
                ep_reward = 0.0
                ep_steps = 0
                done = False
                while not done:
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    action = int(torch.argmax(actor(obs_t), dim=-1).item())
                    obs, reward, terminated, truncated, _ = eval_env.step(action)
                    ep_reward += float(reward)
                    ep_steps += 1
                    done = terminated or truncated
                rewards.append(ep_reward)
                durations.append(ep_steps)
    finally:
        actor.train(was_training)
        eval_env.close()

    return float(np.mean(rewards)), float(np.mean(durations))


def train_single(
    env_id: str,
    gamma: float,
    lr: float,
    seed: int,
    total_frames: int,
    frames_per_batch: int = 16,
    num_cells: int = 128,
    entropy_coef: float = 1e-2,
    max_grad_norm: float = 0.5,
    tags: list[str] | None = None,
    use_wandb: bool = True,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train a single vanilla discrete A2C agent (1-step TD advantage, separate actor/critic optimizers)."""
    from tqdm import tqdm

    config.ensure_dirs()
    set_seed(seed)
    device = device or get_device()

    env = make_env(env_id, seed=seed)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.n)

    actor, critic = build_a2c_networks(
        obs_dim=obs_dim, act_dim=act_dim, num_cells=num_cells, device=device
    )
    actor_optim = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_optim = torch.optim.Adam(critic.parameters(), lr=lr)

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
            "entropy_coef": entropy_coef,
            "max_grad_norm": max_grad_norm,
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
    ep_reward = 0.0
    ep_length = 0
    log_interval_steps = 1000
    next_log_step = min(log_interval_steps, total_frames)
    next_eval_step = min(config.EVAL_INTERVAL_STEPS, total_frames)
    start_time = time.perf_counter()

    obs, _ = env.reset(seed=seed)
    pbar = tqdm(
        total=total_frames, desc=f"A2C {env_id} g={gamma} lr={config.format_lr(lr)}"
    )
    try:
        while total_steps < total_frames:
            batch_limit = min(frames_per_batch, total_frames - total_steps)
            obs_list: list[np.ndarray] = []
            actions_list: list[int] = []
            next_obs_list: list[np.ndarray] = []
            rewards_list: list[float] = []
            terminateds_list: list[float] = []

            with torch.no_grad():
                for _ in range(batch_limit):
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    dist = Categorical(logits=actor(obs_t))
                    action = int(dist.sample().item())

                    next_obs, reward, terminated, truncated, _ = env.step(action)

                    obs_list.append(np.array(obs, dtype=np.float32, copy=True))
                    actions_list.append(action)
                    next_obs_list.append(np.array(next_obs, dtype=np.float32, copy=True))
                    rewards_list.append(float(reward))
                    terminateds_list.append(1.0 if terminated else 0.0)

                    total_steps += 1
                    ep_reward += float(reward)
                    ep_length += 1
                    obs = next_obs

                    if terminated or truncated:
                        episode_count += 1
                        recent_rewards.append(ep_reward)
                        moving_avg_20 = float(np.mean(recent_rewards))
                        wall_time_sec = time.perf_counter() - start_time
                        logger.log_episode(
                            episode=episode_count,
                            reward=ep_reward,
                            length=ep_length,
                            moving_avg_20=moving_avg_20,
                            total_steps=total_steps,
                            wall_time_sec=wall_time_sec,
                        )
                        ep_reward = 0.0
                        ep_length = 0
                        obs, _ = env.reset()

            obs_batch = torch.as_tensor(
                np.asarray(obs_list, dtype=np.float32), device=device
            )
            actions_t = torch.as_tensor(actions_list, dtype=torch.long, device=device)
            next_obs_batch = torch.as_tensor(
                np.asarray(next_obs_list, dtype=np.float32), device=device
            )
            rewards_t = torch.as_tensor(
                rewards_list, dtype=torch.float32, device=device
            )
            terminateds_t = torch.as_tensor(
                terminateds_list, dtype=torch.float32, device=device
            )

            # 1-step TD advantage: A(s, a) = r + gamma * (1 - terminated) * V(s') - V(s)
            # Bootstraps across time-limit truncations, zeros only on true terminations.
            values_t = critic(obs_batch).squeeze(-1)
            with torch.no_grad():
                next_values = critic(next_obs_batch).squeeze(-1)
                td_target = rewards_t + gamma * (1.0 - terminateds_t) * next_values

            advantage = td_target - values_t

            # Critic update (CMP615 Slides 15-16): L_critic = 0.5 * E[A^2]
            critic_loss = 0.5 * advantage.pow(2).mean()
            critic_optim.zero_grad()
            critic_loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            critic_optim.step()

            # Actor update (CMP615 Slides 15-16 & refs.md): L_actor = -E[log pi(a|s) * stop_grad(A)]
            dist = Categorical(logits=actor(obs_batch))
            log_probs_t = dist.log_prob(actions_t)
            entropies_t = dist.entropy()
            actor_loss = -(log_probs_t * advantage.detach()).mean()
            entropy_loss = -entropies_t.mean()
            actor_total_loss = (
                actor_loss + entropy_coef * entropy_loss
                if entropy_coef != 0.0
                else actor_loss
            )
            actor_optim.zero_grad()
            actor_total_loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            actor_optim.step()

            actor_losses.append(float(actor_loss.detach().item()))
            critic_losses.append(float(critic_loss.detach().item()))
            entropy_losses.append(float(entropy_loss.detach().item()))
            pbar.update(batch_limit)

            if total_steps >= next_log_step or total_steps >= total_frames:
                logger.log_update(
                    {
                        "actor_loss": float(np.mean(actor_losses)),
                        "critic_loss": float(np.mean(critic_losses)),
                        "entropy_loss": float(np.mean(entropy_losses)),
                        "lr": float(actor_optim.param_groups[0]["lr"]),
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
                    env_id=env_id,
                    actor=actor,
                    device=device,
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
                        actor=actor,
                        critic=critic,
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
    finally:
        pbar.close()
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
    """Parse CLI arguments for vanilla pure-PyTorch A2C training and evaluation."""
    parser = argparse.ArgumentParser(description="Standalone vanilla PyTorch A2C runner")
    parser.add_argument("--env", default="CartPole-v1", choices=config.ENVS)
    parser.add_argument("--all-envs", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--frames-per-batch", type=int, default=16)
    parser.add_argument("--num-cells", type=int, default=128)
    parser.add_argument("--entropy-coef", type=float, default=1e-2)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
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
                entropy_coef=args.entropy_coef,
                max_grad_norm=args.max_grad_norm,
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
