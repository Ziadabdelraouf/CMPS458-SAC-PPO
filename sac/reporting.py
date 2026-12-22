from __future__ import annotations

import csv
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import config


def read_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def plot_sac_runs(env_id, candidates):
    config.ensure_dirs()

    plots = [
        (
            'periodic_eval.csv',
            'total_steps',
            'mean_reward',
            'Mean validation reward (10 episodes)',
            'validation'
        ),
        (
            'episodes.csv',
            'total_steps',
            'moving_avg_20',
            'Training reward (20-episode moving mean)',
            'training'
        )
    ]

    for filename, x_key, y_key, ylabel, suffix in plots:
        fig, ax = plt.subplots(figsize=(10, 6))

        for run in candidates:
            path = config.RESULTS_DIR / 'sac' / run['run_name'] / filename

            if not path.exists():
                continue

            rows = read_rows(path)

            ax.plot(
                [float(r[x_key]) for r in rows],
                [float(r[y_key]) for r in rows],
                label=f'γ={run["gamma"]}, lr={run["lr"]:g}'
            )

        ax.set(
            title=f'Discrete SAC - {env_id}',
            xlabel='Environment steps',
            ylabel=ylabel
        )

        ax.grid(alpha=0.25)

        if ax.lines:
            ax.legend(fontsize=8, ncol=2)

        fig.tight_layout()

        fig.savefig(
            config.PLOTS_DIR / f'sac_{env_id}_{suffix}.png',
            dpi=160
        )

        plt.close(fig)


def plot_stability(env_id):
    config.ensure_dirs()

    fig, ax = plt.subplots(figsize=(10, 5))

    for algo in ('sac', 'ppo', 'a2c'):
        path = config.eval_csv_path(algo, env_id)

        if not path.exists():
            continue

        rows = read_rows(path)

        ax.plot(
            [int(r['episode']) for r in rows],
            [int(r['duration']) for r in rows],
            label=algo.upper(),
            linewidth=1.1
        )

    ax.set(
        title=f'Evaluation Stability - {env_id}',
        xlabel='Test episode',
        ylabel='Duration (steps)'
    )

    ax.grid(alpha=0.25)

    if ax.lines:
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        config.stability_plot_path(env_id),
        dpi=160
    )

    plt.close(fig)


def write_sac_report(results, final_rows):
    config.ensure_dirs()

    lines = [
        '# Assignment 4 - Discrete SAC Results',
        '',
        '## Hyperparameter Sweep',
        '',
        '| Environment | Gamma | LR | Best Validation Reward | Best Step | Training Time (s) |',
        '|---|---:|---:|---:|---:|---:|'
    ]

    for r in results:
        lines.append(
            f'| {r["env_id"]} '
            f'| {r["gamma"]} '
            f'| {r["lr"]:g} '
            f'| {r["best_eval_reward"]:.2f} '
            f'| {r["best_step"]} '
            f'| {r["wall_time_sec"]:.2f} |'
        )

    lines += [
        '',
        '## Final Evaluation (100 Episodes)',
        '',
        '| Environment | Gamma | LR | Mean Reward | Mean Duration | Duration SD | Min Duration | Max Duration |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'
    ]

    for r in final_rows:
        lines.append(
            f'| {r["env_id"]} '
            f'| {r["gamma"]} '
            f'| {r["lr"]:g} '
            f'| {r["mean_reward"]:.2f} '
            f'| {r["mean_duration"]:.2f} '
            f'| {r["std_duration"]:.2f} '
            f'| {r["min_duration"]} '
            f'| {r["max_duration"]} |'
        )

    report_path = config.REPORT_DIR / 'sac_results.md'

    report_path.write_text(
        '\n'.join(lines) + '\n',
        encoding='utf-8'
    )