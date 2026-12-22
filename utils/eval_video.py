"""Shared deterministic 100-episode test and Gymnasium RecordVideo utilities."""
from __future__ import annotations

import csv
from typing import Callable

import gymnasium as gym
import numpy as np
import config


def evaluate_episodes(policy_fn: Callable, env_id: str, seeds, env=None):
    own_env = env is None
    env = gym.make(env_id) if own_env else env
    rows = []
    try:
        for episode, seed in enumerate(seeds, 1):
            obs, _ = env.reset(seed=int(seed))
            reward, duration = 0.0, 0
            while True:
                obs, r, terminated, truncated, _ = env.step(int(policy_fn(obs)))
                reward += float(r)
                duration += 1
                if terminated or truncated:
                    break
            rows.append({'episode': episode, 'seed': int(seed), 'reward': reward,
                         'duration': duration, 'terminated': int(terminated), 'truncated': int(truncated)})
    finally:
        if own_env:
            env.close()
    return rows


def summarize(rows):
    r = np.array([row['reward'] for row in rows])
    d = np.array([row['duration'] for row in rows])
    return {'episodes': len(rows), 'mean_reward': float(r.mean()), 'std_reward': float(r.std()),
            'mean_duration': float(d.mean()), 'std_duration': float(d.std()),
            'min_duration': int(d.min()), 'max_duration': int(d.max())}


def run_100_tests(policy_fn, env_id, algo_name):
    config.ensure_dirs()
    rows = evaluate_episodes(policy_fn, env_id, config.TEST_SEEDS)
    path = config.eval_csv_path(algo_name, env_id)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stats = summarize(rows)
    print(f'{algo_name.upper()} {env_id}: {stats} | {path}')
    return stats


def record_agent_video(policy_fn, env_id, algo_name, seed=None):
    config.ensure_dirs()
    seed = config.TEST_SEEDS[0] if seed is None else seed
    folder = config.VIDEOS_DIR / algo_name / env_id
    folder.mkdir(parents=True, exist_ok=True)
    env = gym.wrappers.RecordVideo(gym.make(env_id, render_mode='rgb_array'),
                                   video_folder=str(folder), episode_trigger=lambda ep: ep == 0,
                                   name_prefix=f'{algo_name}_{env_id}_seed{seed}')
    try:
        obs, _ = env.reset(seed=seed)
        while True:
            obs, _, terminated, truncated, _ = env.step(int(policy_fn(obs)))
            if terminated or truncated:
                break
    finally:
        env.close()
    print(f'Video directory: {folder}')
    return folder
