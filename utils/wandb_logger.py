"""Thin shared Weights & Biases logger for PPO, A2C, and Discrete SAC runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import config


class WandbLogger:
    """Wrapper around a W&B run enforcing shared naming, grouping, and metric keys."""

    def __init__(
        self,
        algo: str,
        env_id: str,
        gamma: float,
        lr: float,
        seed: int = config.DEFAULT_SEED,
        tags: list[str] | None = None,
        extra_config: dict[str, Any] | None = None,
        enabled: bool = True,
        mode: str | None = None,
    ) -> None:
        """Initialize a W&B run unless disabled for local/offline debugging."""
        self.enabled = enabled
        self._run: Any = None

        if not self.enabled:
            return

        import wandb

        raw_tags = [algo, env_id, *(tags if tags is not None else ["hp_tuning"])]
        run_tags = list(dict.fromkeys(raw_tags))
        run_config: dict[str, Any] = {
            "algo": algo,
            "env_id": env_id,
            "gamma": gamma,
            "lr": lr,
            "seed": seed,
            **(extra_config or {}),
        }

        self._run = wandb.init(
            project=config.WANDB_PROJECT,
            entity=config.WANDB_ENTITY,
            name=config.wandb_run_name(algo, env_id, gamma, lr, seed),
            group=env_id,
            tags=run_tags,
            config=run_config,
            mode=mode,
        )

    def log_episode(
        self,
        episode: int,
        reward: float,
        length: int,
        moving_avg_20: float,
        total_steps: int,
        wall_time_sec: float,
    ) -> None:
        """Log completed-episode metrics using the shared config metric keys."""
        if not self.enabled or self._run is None:
            return

        keys = config.WANDB_METRIC_KEYS
        self._run.log(
            {
                "episode": int(episode),
                keys["episode_reward"]: float(reward),
                keys["episode_length"]: int(length),
                keys["moving_avg_20"]: float(moving_avg_20),
                keys["total_steps"]: int(total_steps),
                keys["wall_time_sec"]: float(wall_time_sec),
            },
            step=int(total_steps),
        )

    def log_update(self, metrics: dict[str, float], total_steps: int) -> None:
        """Log algorithm update diagnostics, auto-prefixing unnamespaced keys."""
        if not self.enabled or self._run is None or not metrics:
            return

        payload = {
            (key if "/" in key else f"train/{key}"): float(value)
            for key, value in metrics.items()
        }
        self._run.log(payload, step=int(total_steps))

    def log_eval(
        self, mean_reward: float, mean_duration: float, total_steps: int
    ) -> None:
        """Log periodic deterministic evaluation summary metrics."""
        if not self.enabled or self._run is None:
            return

        keys = config.WANDB_METRIC_KEYS
        self._run.log(
            {
                keys["eval_mean_reward"]: float(mean_reward),
                keys["eval_mean_duration"]: float(mean_duration),
            },
            step=int(total_steps),
        )

    def finish(
        self,
        wall_time_sec: float,
        best_eval_reward: float,
        mean_last_20_reward: float,
        checkpoint_path: Path | str | None = None,
    ) -> None:
        """Write final summary fields to the run and close W&B cleanly."""
        if not self.enabled or self._run is None:
            return

        self._run.summary["total_wall_time_sec"] = float(wall_time_sec)
        self._run.summary["best_eval_reward"] = float(best_eval_reward)
        self._run.summary["mean_last_20_reward"] = float(mean_last_20_reward)
        if checkpoint_path is not None:
            self._run.summary["checkpoint_path"] = str(checkpoint_path)

        self._run.finish()
        self._run = None
