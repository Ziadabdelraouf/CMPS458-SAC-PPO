"""Train, tune and evaluate Discrete SAC using the shared Assignment 4 settings."""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

import config
from sac.model import ReplayBuffer, SACAgent, load_policy_fn
from utils.seeding import make_env, set_seed
from utils.wandb_logger import WandbLogger
from utils.eval_video import evaluate_episodes, summarize, run_100_tests, record_agent_video


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def observation_stats(env_id, seed, steps=1000):
    """Estimate fixed normalization from random training-only observations."""
    env = make_env(env_id, seed=seed + 3000)
    samples = []
    try:
        obs, _ = env.reset(seed=seed + 3000)
        for _ in range(steps):
            samples.append(obs.copy())
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            if term or trunc:
                obs, _ = env.reset()
    finally:
        env.close()
    x = np.asarray(samples, dtype=np.float32)
    return x.mean(axis=0), np.maximum(x.std(axis=0), 1e-3)


def train_single(env_id, gamma, lr, seed, total_frames, *, num_cells=128,
                 batch_size=128, buffer_size=100000, warmup=1000, update_every=4,
                 gradient_steps=1, tau=0.005, alpha=0.2, target_entropy_ratio=0.5,
                 fixed_alpha=False, use_wandb=True, wandb_mode=None, tags=None,
                 device='cpu'):
    config.ensure_dirs()
    set_seed(seed)
    env = make_env(env_id, seed=seed)
    eval_env = make_env(env_id, seed=seed + 1000)
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise ValueError('Discrete SAC requires a discrete action space')
    obs_dim, act_dim = int(env.observation_space.shape[0]), int(env.action_space.n)
    name = config.wandb_run_name('sac', env_id, gamma, lr, seed)
    history_dir = config.RESULTS_DIR / 'sac' / name
    history_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(total_frames=total_frames, num_cells=num_cells, batch_size=batch_size,
                    buffer_size=buffer_size, warmup=warmup, update_every=update_every,
                    gradient_steps=gradient_steps, tau=tau, initial_alpha=alpha,
                    target_entropy_ratio=target_entropy_ratio, auto_alpha=not fixed_alpha,
                    device=str(device), normalization_steps=1000)
    loc, scale = observation_stats(env_id, seed)
    agent = SACAgent(obs_dim, act_dim, gamma, lr, num_cells, tau, alpha,
                     target_entropy_ratio, not fixed_alpha, loc, scale, device)
    replay = ReplayBuffer(obs_dim, buffer_size, seed)
    logger = WandbLogger('sac', env_id, gamma, lr, seed, tags=tags,
                         extra_config=settings, enabled=use_wandb, mode=wandb_mode)
    best_path = config.checkpoint_path('sac', env_id, gamma, lr)
    # Checkpoint naming
    if seed != config.DEFAULT_SEED:
        best_path = config.checkpoint_path('sac', env_id, gamma, lr, tag=f's{seed}_best')
    best_reward, best_step = -float('inf'), 0
    recent = deque(maxlen=20)
    episode_rows, eval_rows, update_rows = [], [], []
    update_metrics = []
    episode, ep_reward, ep_len = 0, 0.0, 0
    obs, _ = env.reset(seed=seed)
    start = time.perf_counter()
    pbar = tqdm(range(1, total_frames + 1), desc=name, mininterval=1)
    try:
        for step in pbar:
            action = env.action_space.sample() if step <= warmup else agent.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            replay.add(obs, action, reward, next_obs, terminated)
            obs = next_obs
            ep_reward += float(reward)
            ep_len += 1
            if step >= warmup and len(replay) >= batch_size and step % update_every == 0:
                for _ in range(gradient_steps):
                    metrics = agent.update(replay.sample(batch_size, agent.device))
                    if not all(np.isfinite(v) for v in metrics.values()):
                        raise FloatingPointError(f'Non-finite update at step {step}: {metrics}')
                    update_metrics.append(metrics)
            if terminated or truncated:
                episode += 1
                recent.append(ep_reward)
                row = dict(episode=episode, reward=ep_reward, duration=ep_len,
                           moving_avg_20=float(np.mean(recent)), total_steps=step,
                           wall_time_sec=time.perf_counter()-start)
                episode_rows.append(row)
                logger.log_episode(episode, ep_reward, ep_len, row['moving_avg_20'], step, row['wall_time_sec'])
                obs, _ = env.reset()
                ep_reward, ep_len = 0.0, 0
            if step % 1000 == 0 or step == total_frames:
                if update_metrics:
                    means = {key: float(np.mean([m[key] for m in update_metrics])) for key in update_metrics[0]}
                    update_rows.append({'total_steps': step, **means})
                    logger.log_update(means, step)
                    update_metrics.clear()
            if step % config.EVAL_INTERVAL_STEPS == 0 or step == total_frames:
                rows = evaluate_episodes(lambda x: agent.act(x, True), env_id,
                                         range(2000, 2000 + config.EVAL_EPISODES_PERIODIC), env=eval_env)
                stats = summarize(rows)
                eval_rows.append({'total_steps': step, **stats})
                logger.log_eval(stats['mean_reward'], stats['mean_duration'], step)
                if stats['mean_reward'] > best_reward:
                    best_reward, best_step = stats['mean_reward'], step
                    agent.save(best_path, dict(env_id=env_id, seed=seed, total_steps=step,
                                               best_eval_reward=best_reward, settings=settings))
                pbar.set_postfix(eval=f'{stats["mean_reward"]:.1f}', best=f'{best_reward:.1f}')
                write_csv(history_dir / 'episodes.csv', episode_rows)
                write_csv(history_dir / 'updates.csv', update_rows)
                write_csv(history_dir / 'periodic_eval.csv', eval_rows)
    finally:
        pbar.close()
        env.close()
        eval_env.close()
        elapsed = time.perf_counter() - start
        last20 = float(np.mean(recent)) if recent else float('nan')
        logger.finish(elapsed, best_reward, last20, best_path if best_step else None)
    summary = dict(env_id=env_id, gamma=gamma, lr=lr, seed=seed, total_steps=total_frames,
                   best_eval_reward=best_reward, best_step=best_step, mean_last_20_reward=last20,
                   wall_time_sec=elapsed, checkpoint=str(best_path.relative_to(config.ROOT_DIR)),
                   run_name=name, settings=settings)
    (history_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'[SAC] {env_id} g={gamma} lr={lr:g} best={best_reward:.2f} time={elapsed:.1f}s')
    return summary


def run_eval_only(env_id, checkpoint, device='cpu', video=True):
    meta = torch.load(checkpoint, map_location='cpu', weights_only=True)['meta']
    if meta['env_id'] != env_id:
        raise ValueError(f'Checkpoint is for {meta["env_id"]}, not {env_id}')
    policy_fn = load_policy_fn(checkpoint, device)
    stats = run_100_tests(policy_fn, env_id, 'sac')
    if video:
        record_agent_video(policy_fn, env_id, 'sac')
    return stats


def finalize(results, video=True, use_wandb=True, wandb_mode=None):
    """Evaluate the best validation checkpoint."""
    from sac.reporting import plot_sac_runs, plot_stability, write_sac_report
    final_rows = []
    for env_id in dict.fromkeys(r['env_id'] for r in results):
        candidates = [r for r in results if r['env_id'] == env_id]
        # Select best validation checkpoint, preferring earlier steps on ties.
        winner = max(candidates, key=lambda r: (r['best_eval_reward'], -r['best_step']))
        stats = run_eval_only(env_id, config.ROOT_DIR / winner['checkpoint'], video=video)
        row = {k: winner[k] for k in ('env_id','gamma','lr','seed','best_eval_reward','best_step','wall_time_sec','checkpoint')}
        row.update(stats)
        final_rows.append(row)
        plot_sac_runs(env_id, candidates)
        plot_stability(env_id)
        if use_wandb:
            import wandb
            import pandas as pd
            df = pd.read_csv(config.eval_csv_path('sac', env_id))
            with wandb.init(project=config.WANDB_PROJECT, entity=config.WANDB_ENTITY,
                            name=winner['run_name'] + '_test100', group=env_id,
                            tags=['sac', 'final_test'], config=row, mode=wandb_mode) as run:
                for record in df.to_dict('records'):
                    run.log({'test/episode': record['episode'], 'test/duration': record['duration'],
                             'test/reward': record['reward']})
                run.summary.update(stats)
    write_csv(config.RESULTS_DIR / 'sac_final_tests.csv', final_rows)
    write_sac_report(results, final_rows)
    return final_rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env', choices=config.ENVS, default='CartPole-v1')
    p.add_argument('--all-envs', action='store_true')
    p.add_argument('--sweep', action='store_true')
    p.add_argument('--gamma', type=float, default=0.9)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=config.DEFAULT_SEED)
    p.add_argument('--steps', type=int)
    p.add_argument('--num-cells', type=int, default=128)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--buffer-size', type=int, default=100000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--update-every', type=int, default=4)
    p.add_argument('--gradient-steps', type=int, default=1)
    p.add_argument('--tau', type=float, default=0.005)
    p.add_argument('--alpha', type=float, default=0.2)
    p.add_argument('--target-entropy-ratio', type=float, default=0.5)
    p.add_argument('--fixed-alpha', action='store_true')
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--tag')
    p.add_argument('--no-wandb', action='store_true')
    p.add_argument('--wandb-mode', choices=['online','offline','disabled'])
    p.add_argument('--final-eval', action='store_true', help='Test best run per environment and make plots/video')
    p.add_argument('--no-video', action='store_true')
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--checkpoint')
    args = p.parse_args()
    if (not 0 <= args.gamma <= 1 or args.lr <= 0 or not 0 < args.tau <= 1 or args.alpha <= 0
        or not 0 <= args.target_entropy_ratio <= 1 or args.warmup < 0
        or min(args.batch_size, args.buffer_size, args.num_cells, args.update_every,
               args.gradient_steps, args.threads) < 1 or args.batch_size > args.buffer_size
        or (args.steps is not None and args.steps < 1)):
        p.error('Invalid hyperparameters')
    if args.eval_only and not args.checkpoint:
        p.error('--eval-only requires --checkpoint')
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    if args.eval_only:
        run_eval_only(args.env, args.checkpoint, args.device, not args.no_video)
        return
    results = []
    for env in (config.ENVS if args.all_envs else [args.env]):
        for gamma, lr in (config.HP_GRID if args.sweep else [(args.gamma, args.lr)]):
            result = train_single(env, gamma, lr, args.seed, args.steps or config.STEP_BUDGETS[env],
                num_cells=args.num_cells, batch_size=args.batch_size, buffer_size=args.buffer_size,
                warmup=args.warmup, update_every=args.update_every, gradient_steps=args.gradient_steps,
                tau=args.tau, alpha=args.alpha, target_entropy_ratio=args.target_entropy_ratio,
                fixed_alpha=args.fixed_alpha, use_wandb=not args.no_wandb, wandb_mode=args.wandb_mode,
                tags=[args.tag] if args.tag else None, device=args.device)
            results.append(result)
            write_csv(config.RESULTS_DIR / 'sac_sweep.csv', [{k:v for k,v in r.items() if k != 'settings'} for r in results])
    if args.final_eval:
        finalize(results, not args.no_video, not args.no_wandb, args.wandb_mode)


if __name__ == '__main__':
    main()
