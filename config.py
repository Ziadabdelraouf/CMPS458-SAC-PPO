"""Shared configuration, hyperparameters, paths, and W&B schema for Assignment 4."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parent

CHECKPOINTS_DIR: Path = ROOT_DIR / "checkpoints"
RESULTS_DIR: Path = ROOT_DIR / "results"
EVAL_CSV_DIR: Path = RESULTS_DIR / "eval_csv"
PLOTS_DIR: Path = RESULTS_DIR / "plots"
WANDB_CHARTS_DIR: Path = RESULTS_DIR / "wandb_charts"
VIDEOS_DIR: Path = ROOT_DIR / "videos"
REPORT_DIR: Path = ROOT_DIR / "report"

ENVS: list[str] = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
GAMMAS: list[float] = [0.5, 0.7, 0.9]
LRS: list[float] = [1e-3, 1e-4, 1e-5]
HP_GRID: list[tuple[float, float]] = [(g, lr) for g in GAMMAS for lr in LRS]

STEP_BUDGETS: dict[str, int] = {
    "CartPole-v1": 100_000,
    "Acrobot-v1": 150_000,
    "MountainCar-v0": 200_000,
}

DEFAULT_SEED: int = 42
EVAL_INTERVAL_STEPS: int = 5_000
EVAL_EPISODES_PERIODIC: int = 10
TEST_EPISODES: int = 100
TEST_SEEDS: list[int] = list(range(1000, 1100))

WANDB_PROJECT: str = os.environ.get("WANDB_PROJECT", "Assignment-4RL")
WANDB_ENTITY: str | None = (
    os.environ.get("WANDB_ENTITY", "ziadabdelraouff-cairo-university") or None
)

WANDB_METRIC_KEYS: dict[str, str] = {
    "episode_reward": "train/episode_reward",
    "episode_length": "train/episode_length",
    "moving_avg_20": "train/moving_avg_20",
    "total_steps": "train/total_steps",
    "wall_time_sec": "train/wall_time_sec",
    "eval_mean_reward": "eval/mean_reward",
    "eval_mean_duration": "eval/mean_duration",
}


def ensure_dirs() -> None:
    """Create all shared output directories if they do not already exist."""
    for directory in (
        CHECKPOINTS_DIR,
        RESULTS_DIR,
        EVAL_CSV_DIR,
        PLOTS_DIR,
        WANDB_CHARTS_DIR,
        VIDEOS_DIR,
        REPORT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def format_lr(lr: float) -> str:
    """Format a learning rate cleanly in compact scientific notation (e.g. '1e-3')."""
    mantissa, exp = f"{lr:.4e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exp)}"


def checkpoint_path(
    algo: str, env_id: str, gamma: float, lr: float, tag: str = "best"
) -> Path:
    """Return the canonical checkpoint path for a given algorithm/env/config."""
    return CHECKPOINTS_DIR / f"{algo}_{env_id}_g{gamma}_lr{format_lr(lr)}_{tag}.pt"


def eval_csv_path(algo: str, env_id: str) -> Path:
    """Return the 100-episode evaluation CSV path for an algorithm and environment."""
    return EVAL_CSV_DIR / f"{algo}_{env_id}.csv"


def stability_plot_path(env_id: str) -> Path:
    """Return the combined stability figure path for an environment."""
    return PLOTS_DIR / f"stability_{env_id}.png"


def wandb_run_name(
    algo: str, env_id: str, gamma: float, lr: float, seed: int = DEFAULT_SEED
) -> str:
    """Return the standardized W&B run name."""
    return f"{algo}_{env_id}_g{gamma}_lr{format_lr(lr)}_s{seed}"
