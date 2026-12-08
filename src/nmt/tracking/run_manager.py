"""Experiment run initialization, naming, config snapshotting, and metadata capture."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nmt.config.loader import save_resolved_config
from nmt.config.schemas import AppConfig
from nmt.utils.device import collect_hardware_info
from nmt.utils.io import atomic_write_json, ensure_dir, read_json


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or "default"


def _capture_git_state(cwd: Path) -> dict[str, Any]:
    """Safely capture current git commit SHA and dirty flag if inside a git repository."""
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(cwd),
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=str(cwd),
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"git_commit": sha, "git_dirty": dirty}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


@dataclass(slots=True)
class RunContext:
    """Resolved artifact directories and immutable metadata for a single experiment run."""

    run_id: str
    experiment_dir: Path
    checkpoint_dir: Path
    best_checkpoint_dir: Path
    last_checkpoint_dir: Path
    tensorboard_dir: Path
    val_samples_dir: Path
    eval_dir: Path
    config_snapshot_path: Path
    metadata_path: Path
    train_metrics_path: Path
    started_at: str


class RunManager:
    """Creates and tracks experiment and checkpoint directory hierarchies."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    @staticmethod
    def generate_run_id(
        model_short: str,
        mode: str,
        dataset_short: str,
        tag: str | None = None,
    ) -> str:
        """Build lexicographically sortable canonical run ID."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        parts = [
            timestamp,
            _slugify(model_short),
            _slugify(mode),
            _slugify(dataset_short),
        ]
        if tag:
            parts.append(_slugify(tag))
        return "_".join(parts)

    def create_run(
        self,
        run_id: str | None = None,
        mode: str | None = None,
        tag: str | None = None,
        dataset_fingerprint: str | None = None,
    ) -> RunContext:
        """Initialize directories, freeze resolved config, and persist run_metadata.json."""
        effective_mode = mode or self.config.train.mode
        resolved_run_id = run_id or self.generate_run_id(
            model_short=self.config.model.short_name,
            mode=effective_mode,
            dataset_short=self.config.data.name,
            tag=tag,
        )

        exp_dir = ensure_dir(self.config.paths.experiments_runs_dir / resolved_run_id)
        ckpt_dir = ensure_dir(self.config.paths.checkpoints_runs_dir / resolved_run_id)
        best_dir = ckpt_dir / "best"
        last_dir = ckpt_dir / "last"
        tb_dir = ensure_dir(exp_dir / "tensorboard")
        val_samples_dir = ensure_dir(exp_dir / "val_samples")
        eval_dir = ensure_dir(exp_dir / "eval")

        config_snapshot_path = save_resolved_config(self.config, exp_dir / "config_resolved.yaml")
        started_at = datetime.now(timezone.utc).isoformat()

        metadata: dict[str, Any] = {
            "run_id": resolved_run_id,
            "mode": effective_mode,
            "tag": tag,
            "started_at": started_at,
            "finished_at": None,
            "duration_seconds": None,
            "status": "running",
            "seed": self.config.seed,
            "model_short_name": self.config.model.short_name,
            "pretrained_name_or_path": self.config.model.pretrained_name_or_path,
            "adapter": self.config.model.adapter,
            "dataset_name": self.config.data.name,
            "dataset_fingerprint": dataset_fingerprint,
            "hardware": collect_hardware_info(),
            **_capture_git_state(self.config.paths.project_root),
        }
        metadata_path = exp_dir / "run_metadata.json"
        atomic_write_json(metadata_path, metadata)

        return RunContext(
            run_id=resolved_run_id,
            experiment_dir=exp_dir,
            checkpoint_dir=ckpt_dir,
            best_checkpoint_dir=best_dir,
            last_checkpoint_dir=last_dir,
            tensorboard_dir=tb_dir,
            val_samples_dir=val_samples_dir,
            eval_dir=eval_dir,
            config_snapshot_path=config_snapshot_path,
            metadata_path=metadata_path,
            train_metrics_path=exp_dir / "train_metrics.jsonl",
            started_at=started_at,
        )

    def finalize_run(
        self,
        context: RunContext,
        status: str = "completed",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Update run_metadata.json with final status and elapsed duration."""
        metadata = read_json(context.metadata_path) if context.metadata_path.exists() else {}
        finished_dt = datetime.now(timezone.utc)
        started_dt = datetime.fromisoformat(context.started_at)
        duration = round((finished_dt - started_dt).total_seconds(), 3)

        metadata["status"] = status
        metadata["finished_at"] = finished_dt.isoformat()
        metadata["duration_seconds"] = duration
        if extra:
            metadata.update(extra)

        atomic_write_json(context.metadata_path, metadata)
        return metadata
