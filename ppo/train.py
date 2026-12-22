"""Standalone vanilla pure-PyTorch PPO-Clip training, sweep, and evaluation entrypoint."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn

import config
from ppo.model import (
    MLPActorCritic,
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


def compute_gae_and_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminateds: torch.Tensor,
    truncateds: torch.Tensor,
    gamma: float,
    lmbda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE-Lambda advantages and discounted rewards-to-go targets.

    Matches Algorithm 1 Steps 4-5 in refs.md / ppo.pdf (Slide 61):
    - Bootstraps V(s_{t+1}) across time-limit truncations and batch cutoffs.
    - Zeros bootstrap only on true environment terminations.
    - Resets both GAE and rewards-to-go recursions at any episode boundary.
    """
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    returns = torch.zeros_like(rewards)
    gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    running_return = torch.zeros((), dtype=rewards.dtype, device=rewards.device)

    for t in reversed(range(num_steps)):
        # Bootstrap across time-limit truncations, but never across real terminations
        td_delta = (
            rewards[t] + gamma * (1.0 - terminateds[t]) * next_values[t] - values[t]
        )
        # Cut recursion at any episode boundary (terminated or truncated)
        done_t = torch.maximum(terminateds[t], truncateds[t])
        non_terminal = 1.0 - done_t
        gae = td_delta + gamma * lmbda * non_terminal * gae
        advantages[t] = gae

        if t == num_steps - 1 or done_t.item() > 0.5:
            next_return = (1.0 - terminateds[t]) * next_values[t]
        else:
            next_return = running_return
        running_return = rewards[t] + gamma * next_return
        returns[t] = running_return

    return advantages, returns


def compute_ppo_clip_loss(
    ac: MLPActorCritic,
    obs_t: torch.Tensor,
    actions_t: torch.Tensor,
    old_log_probs_t: torch.Tensor,
    advantages_t: torch.Tensor,
    clip_ratio: float,
    entropy_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the PPO-Clip policy loss and KL/clip diagnostics."""
    dist, new_log_probs = ac.pi(obs_t, actions_t)
    log_ratio = new_log_probs - old_log_probs_t
    ratio = torch.exp(log_ratio)
    surr1 = ratio * advantages_t
    surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages_t
    actor_loss = -torch.min(surr1, surr2).mean()
    entropy = dist.entropy().mean()
    actor_total_loss = (
        actor_loss - entropy_coef * entropy if entropy_coef != 0.0 else actor_loss
    )

    with torch.no_grad():
        # Unbiased, strictly non-negative Schulman KL estimator
        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
        clip_frac = float((torch.abs(ratio - 1.0) > clip_ratio).float().mean().item())
        info = {
            "actor_loss": float(actor_loss.item()),
            "approx_kl": approx_kl,
            "clip_frac": clip_frac,
            "entropy": float(entropy.item()),
        }

    return actor_total_loss, info


def train_single(
    env_id: str,
    gamma: float,
    lr: float,
    seed: int,
    total_frames: int,
    frames_per_batch: int = 1000,
    num_cells: int = 128,
    clip_ratio: float = 0.2,
    lam: float = 0.97,
    vf_lr: float | None = None,
    train_pi_iters: int = 80,
    train_v_iters: int = 80,
    target_kl: float = 0.01,
    entropy_coef: float = 0.0,
    max_grad_norm: float = 0.5,
    tags: list[str] | None = None,
    use_wandb: bool = True,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train a single pure-PyTorch PPO-Clip agent matching Spinning Up & lecture slides."""
    from tqdm import tqdm

    config.ensure_dirs()
    set_seed(seed)
    device = device or get_device()
    effective_vf_lr = lr if vf_lr is None else vf_lr

    env = make_env(env_id, seed=seed)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.n)

    ac = MLPActorCritic(
        obs_dim=obs_dim, act_dim=act_dim, num_cells=num_cells, device=device
    )
    pi_optim = torch.optim.Adam(ac.pi.parameters(), lr=lr)
    vf_optim = torch.optim.Adam(ac.v.parameters(), lr=effective_vf_lr)

    logger = WandbLogger(
        algo="ppo",
        env_id=env_id,
        gamma=gamma,
        lr=lr,
        seed=seed,
        tags=tags,
        extra_config={
            "total_frames": total_frames,
            "frames_per_batch": frames_per_batch,
            "num_cells": num_cells,
            "clip_ratio": clip_ratio,
            "lam": lam,
            "vf_lr": effective_vf_lr,
            "train_pi_iters": train_pi_iters,
            "train_v_iters": train_v_iters,
            "target_kl": target_kl,
            "entropy_coef": entropy_coef,
            "max_grad_norm": max_grad_norm,
        },
        enabled=use_wandb,
    )

    best_eval_reward = float("-inf")
    best_ckpt_path = config.checkpoint_path("ppo", env_id, gamma, lr, tag="best")
    saved_ckpt_path: Path | None = None
    recent_rewards: deque[float] = deque(maxlen=20)
    episode_count = 0
    total_steps = 0
    ep_reward = 0.0
    ep_length = 0
    next_eval_step = min(config.EVAL_INTERVAL_STEPS, total_frames)
    start_time = time.perf_counter()

    obs, _ = env.reset(seed=seed)
    pbar = tqdm(
        total=total_frames, desc=f"PPO {env_id} g={gamma} lr={config.format_lr(lr)}"
    )
    try:
        while total_steps < total_frames:
            batch_limit = min(frames_per_batch, total_frames - total_steps)
            obs_list: list[np.ndarray] = []
            next_obs_list: list[np.ndarray] = []
            actions_list: list[int] = []
            old_log_probs_list: list[float] = []
            rewards_list: list[float] = []
            values_list: list[float] = []
            terminateds_list: list[float] = []
            truncateds_list: list[float] = []

            for _ in range(batch_limit):
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                action, value, log_prob = ac.step(obs_t)

                act_int = int(action.item())
                next_obs, reward, terminated, truncated, _ = env.step(act_int)

                obs_list.append(np.array(obs, dtype=np.float32, copy=True))
                next_obs_list.append(np.array(next_obs, dtype=np.float32, copy=True))
                actions_list.append(act_int)
                old_log_probs_list.append(float(log_prob.item()))
                rewards_list.append(float(reward))
                values_list.append(float(value.item()))
                terminateds_list.append(1.0 if terminated else 0.0)
                truncateds_list.append(1.0 if truncated else 0.0)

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

            obs_t = torch.as_tensor(
                np.asarray(obs_list, dtype=np.float32), device=device
            )
            next_obs_t = torch.as_tensor(
                np.asarray(next_obs_list, dtype=np.float32), device=device
            )
            actions_t = torch.as_tensor(actions_list, dtype=torch.long, device=device)
            old_log_probs_t = torch.as_tensor(
                old_log_probs_list, dtype=torch.float32, device=device
            )
            rewards_t = torch.as_tensor(
                rewards_list, dtype=torch.float32, device=device
            )
            values_t = torch.as_tensor(values_list, dtype=torch.float32, device=device)
            terminateds_t = torch.as_tensor(
                terminateds_list, dtype=torch.float32, device=device
            )
            truncateds_t = torch.as_tensor(
                truncateds_list, dtype=torch.float32, device=device
            )

            with torch.no_grad():
                next_values_t = ac.v(next_obs_t)
                advantages_t, returns_t = compute_gae_and_returns(
                    rewards=rewards_t,
                    values=values_t,
                    next_values=next_values_t,
                    terminateds=terminateds_t,
                    truncateds=truncateds_t,
                    gamma=gamma,
                    lmbda=lam,
                )
                # Normalize advantages per Spinning Up PPOBuffer.get()
                if advantages_t.numel() > 1:
                    advantages_t = (advantages_t - advantages_t.mean()) / (
                        advantages_t.std(unbiased=False) + 1e-8
                    )

            # Independent policy update loop (Algorithm 1 Step 6) with KL early stopping
            pi_iters_taken = 0
            pi_info: dict[str, float] = {
                "actor_loss": 0.0,
                "approx_kl": 0.0,
                "clip_frac": 0.0,
                "entropy": 0.0,
            }
            for i in range(train_pi_iters):
                pi_optim.zero_grad()
                actor_total_loss, step_info = compute_ppo_clip_loss(
                    ac=ac,
                    obs_t=obs_t,
                    actions_t=actions_t,
                    old_log_probs_t=old_log_probs_t,
                    advantages_t=advantages_t,
                    clip_ratio=clip_ratio,
                    entropy_coef=entropy_coef,
                )
                pi_info = step_info
                if target_kl > 0 and step_info["approx_kl"] > 1.5 * target_kl:
                    break
                actor_total_loss.backward()
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(ac.pi.parameters(), max_grad_norm)
                pi_optim.step()
                pi_iters_taken = i + 1

            # Independent value function update loop (Algorithm 1 Step 7)
            critic_loss_val = 0.0
            for _ in range(train_v_iters):
                vf_optim.zero_grad()
                critic_loss = (ac.v(obs_t) - returns_t).pow(2).mean()
                critic_loss.backward()
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(ac.v.parameters(), max_grad_norm)
                vf_optim.step()
                critic_loss_val = float(critic_loss.detach().item())

            pbar.update(batch_limit)
            logger.log_update(
                {
                    "actor_loss": pi_info["actor_loss"],
                    "critic_loss": critic_loss_val,
                    "approx_kl": pi_info["approx_kl"],
                    "clip_frac": pi_info["clip_frac"],
                    "entropy": pi_info["entropy"],
                    "pi_iters": float(pi_iters_taken),
                    "lr": float(pi_optim.param_groups[0]["lr"]),
                    "vf_lr": float(vf_optim.param_groups[0]["lr"]),
                },
                total_steps=total_steps,
            )

            if total_steps >= next_eval_step or total_steps >= total_frames:
                mean_eval_reward, mean_eval_duration = evaluate_policy(
                    env_id=env_id,
                    actor=ac.pi.net,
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
                        actor=ac.pi.net,
                        critic=ac.v.net,
                        meta={
                            "algo": "ppo",
                            "env_id": env_id,
                            "obs_dim": obs_dim,
                            "act_dim": act_dim,
                            "num_cells": num_cells,
                            "gamma": gamma,
                            "lr": lr,
                            "vf_lr": effective_vf_lr,
                            "clip_ratio": clip_ratio,
                            "lam": lam,
                            "train_pi_iters": train_pi_iters,
                            "train_v_iters": train_v_iters,
                            "target_kl": target_kl,
                            "entropy_coef": entropy_coef,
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
        f"[PPO] env={env_id} gamma={gamma} lr={config.format_lr(lr)} "
        f"best_eval={best_eval_reward:.2f} time={total_wall_time:.1f}s "
        f"ckpt={summary['checkpoint']}"
    )
    return summary


def run_eval_only(env_id: str, checkpoint: str, device: torch.device) -> None:
    """Evaluate a saved PPO checkpoint for 100 episodes and record video."""
    try:
        from utils.eval_video import record_agent_video, run_100_tests
    except ImportError as exc:
        raise ImportError(
            "utils/eval_video.py is not present yet. Merge Person 2's "
            "feat/sac-eval-video branch first before running --eval-only."
        ) from exc

    policy_fn = load_policy_fn(checkpoint, device=device)
    run_100_tests(policy_fn=policy_fn, env_id=env_id, algo_name="ppo")
    record_agent_video(policy_fn=policy_fn, env_id=env_id, algo_name="ppo")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for pure-PyTorch PPO-Clip training and evaluation."""
    parser = argparse.ArgumentParser(description="Standalone vanilla PyTorch PPO runner")
    parser.add_argument("--env", default="CartPole-v1", choices=config.ENVS)
    parser.add_argument("--all-envs", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--vf-lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument(
        "--frames-per-batch",
        "--steps-per-epoch",
        dest="frames_per_batch",
        type=int,
        default=1000,
    )
    parser.add_argument("--num-cells", type=int, default=128)
    parser.add_argument(
        "--clip-ratio",
        "--clip-epsilon",
        dest="clip_ratio",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--lam",
        "--lmbda",
        dest="lam",
        type=float,
        default=0.97,
    )
    parser.add_argument("--train-pi-iters", type=int, default=80)
    parser.add_argument("--train-v-iters", type=int, default=80)
    parser.add_argument("--target-kl", type=float, default=0.01)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    """Run PPO training, sweeps, or evaluation from CLI arguments."""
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
                clip_ratio=args.clip_ratio,
                lam=args.lam,
                vf_lr=args.vf_lr,
                train_pi_iters=args.train_pi_iters,
                train_v_iters=args.train_v_iters,
                target_kl=args.target_kl,
                entropy_coef=args.entropy_coef,
                max_grad_norm=args.max_grad_norm,
                tags=tags,
                use_wandb=not args.no_wandb,
                device=device,
            )
            results.append(summary)

    if len(results) > 1:
        print("\n=== PPO Summary ===")
        for row in results:
            print(
                f"{row['env_id']:15s} | g={row['gamma']} | lr={config.format_lr(row['lr']):5s} "
                f"| best_eval={row['best_eval_reward']:7.2f} | time={row['wall_time_sec']:6.1f}s"
            )


if __name__ == "__main__":
    main()
