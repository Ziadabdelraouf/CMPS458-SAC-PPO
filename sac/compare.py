"""Compare SAC, PPO and A2C."""
from __future__ import annotations
import argparse
import csv
import torch
import config
from utils.eval_video import run_100_tests, record_agent_video, summarize
from sac.reporting import read_rows, plot_stability
from sac.train import write_csv

# Baseline configurations

BASELINES = {
    'ppo': {'CartPole-v1': (0.9, 1e-4), 'Acrobot-v1': (0.9, 1e-4), 'MountainCar-v0': (0.9, 1e-3)},
    'a2c': {'CartPole-v1': (0.9, 1e-3), 'Acrobot-v1': (0.5, 1e-4), 'MountainCar-v0': (0.9, 1e-4)},
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--no-video', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    from ppo.model import load_policy_fn as load_ppo
    from a2c.model import load_policy_fn as load_a2c
    results = []
    for env in config.ENVS:
        for algo, loader in [('ppo', load_ppo), ('a2c', load_a2c)]:
            g, lr = BASELINES[algo][env]
            path = config.checkpoint_path(algo, env, g, lr)
            if not path.exists():
                print(f'Missing baseline checkpoint: {path}')
                continue
            policy = loader(path)
            stats = run_100_tests(policy, env, algo)
            results.append(dict(algo=algo, env_id=env, gamma=g, lr=lr, **stats))
            if not args.no_video:
                record_agent_video(policy, env, algo)
        sac_path = config.eval_csv_path('sac', env)
        if sac_path.exists():
            rows = read_rows(sac_path)
            stats = summarize([{'reward': float(r['reward']), 'duration': int(r['duration'])} for r in rows])
            final = config.RESULTS_DIR / 'sac_final_tests.csv'
            params = next((r for r in read_rows(final) if r['env_id'] == env), {}) if final.exists() else {}
            results.append(dict(algo='sac', env_id=env, gamma=params.get('gamma',''), lr=params.get('lr',''), **stats))
        plot_stability(env)
    write_csv(config.RESULTS_DIR / 'algorithm_comparison.csv', results)
    lines = ['# Common held-out test comparison', '', '| Algorithm | Environment | Gamma | LR | Mean reward | Mean duration | Duration SD |',
             '|---|---|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f'| {r["algo"]} | {r["env_id"]} | {r["gamma"]} | {r["lr"]} | {r["mean_reward"]:.2f} | {r["mean_duration"]:.2f} | {r["std_duration"]:.2f} |')
    lines += ['', 'All rows use the same held-out seed list. Missing rows were not evaluated.',
              'Training-time comparisons must use actual training summaries and comparable hardware.', '']
    (config.REPORT_DIR / 'algorithm_comparison.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
