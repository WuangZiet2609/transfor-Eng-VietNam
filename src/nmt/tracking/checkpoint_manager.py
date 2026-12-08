"""Checkpoint metadata writer, Top-K retention manager, and production promotion service."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nmt.config.schemas import AppConfig
from nmt.utils.io import atomic_write_json, ensure_dir, read_json, sha256_dir
from nmt.utils.logging import get_logger

logger = get_logger(__name__)

_OPTIMIZER_FILES = {
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "training_args.bin",
}


class CheckpointManager:
    """Manages checkpoint metadata, disk hygiene, and verified production promotion."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def write_checkpoint_metadata(
        self,
        checkpoint_dir: Path | str,
        run_id: str,
        model_config: dict[str, Any],
        metrics: dict[str, Any] | None = None,
        step: int | None = None,
        epoch: float | None = None,
        is_lora: bool = False,
    ) -> Path:
        """Compute deterministic SHA-256 digest and write checkpoint_meta.json."""
        ckpt_path = Path(checkpoint_dir)
        ensure_dir(ckpt_path)
        digest = sha256_dir(ckpt_path, exclude_names={"checkpoint_meta.json"})
        payload: dict[str, Any] = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "is_lora": is_lora,
            "step": step,
            "epoch": epoch,
            "metrics": metrics or {},
            "model_config": model_config,
            "sha256": digest,
        }
        return atomic_write_json(ckpt_path / "checkpoint_meta.json", payload)

    def verify_checkpoint_integrity(self, checkpoint_dir: Path | str) -> bool:
        """Verify stored SHA-256 digest against current files on disk."""
        ckpt_path = Path(checkpoint_dir)
        meta_path = ckpt_path / "checkpoint_meta.json"
        if not meta_path.exists():
            return False
        meta = read_json(meta_path)
        expected = meta.get("sha256")
        if not expected:
            return False
        actual = sha256_dir(ckpt_path, exclude_names={"checkpoint_meta.json"})
        return actual == expected

    def copy_to_slot(self, source_dir: Path | str, target_dir: Path | str) -> Path:
        """Atomically replace a checkpoint slot (`best/` or `last/`) with a clean copy."""
        src = Path(source_dir)
        dst = Path(target_dir)
        if not src.exists():
            raise FileNotFoundError(f"Source checkpoint does not exist: {src}")

        tmp_dst = dst.parent / f".{dst.name}.staging"
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst)
        shutil.copytree(src, tmp_dst)
        if dst.exists():
            shutil.rmtree(dst)
        tmp_dst.rename(dst)
        return dst

    def prune_optimizer_states(self, checkpoint_dir: Path | str) -> list[str]:
        """Remove heavy optimizer/scheduler/RNG files after training finishes to save disk."""
        ckpt_path = Path(checkpoint_dir)
        removed: list[str] = []
        if not ckpt_path.exists():
            return removed
        for fname in _OPTIMIZER_FILES:
            candidate = ckpt_path / fname
            if candidate.exists():
                candidate.unlink()
                removed.append(fname)
        return removed

    def enforce_top_k_retention(
        self,
        run_checkpoint_dir: Path | str,
        scored_checkpoints: list[tuple[Path, float]],
        keep_top_k: int = 2,
        greater_is_better: bool = True,
    ) -> list[Path]:
        """Delete step checkpoints outside Top-K while always preserving `best/` and `last/`."""
        protected = {
            (Path(run_checkpoint_dir) / "best").resolve(),
            (Path(run_checkpoint_dir) / "last").resolve(),
        }
        ordered = sorted(scored_checkpoints, key=lambda pair: pair[1], reverse=greater_is_better)
        to_keep = {p.resolve() for p, _ in ordered[:keep_top_k]} | protected

        deleted: list[Path] = []
        for ckpt_path, _ in ordered[keep_top_k:]:
            resolved = ckpt_path.resolve()
            if resolved not in to_keep and ckpt_path.exists():
                shutil.rmtree(ckpt_path)
                deleted.append(ckpt_path)
                logger.info("Pruned older checkpoint: %s", ckpt_path)
        return deleted

    def promote_to_production(
        self,
        run_id: str,
        source_checkpoint_dir: Path | str,
        eval_metrics: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Verify integrity and promote a verified checkpoint into `checkpoints/production/current/`."""
        src = Path(source_checkpoint_dir)
        if not src.exists():
            raise FileNotFoundError(f"Checkpoint not found for run '{run_id}': {src}")

        if (src / "checkpoint_meta.json").exists() and not self.verify_checkpoint_integrity(src):
            raise ValueError(f"Checkpoint SHA-256 verification failed for: {src}")

        prod_root = ensure_dir(self.config.paths.production_dir)
        current_dir = prod_root / "current"
        digest = sha256_dir(src, exclude_names={"checkpoint_meta.json"})

        manifest = {
            "promoted_run_id": run_id,
            "promoted_at": datetime.now(timezone.utc).isoformat(),
            "source_checkpoint_dir": str(src),
            "production_checkpoint_dir": str(current_dir),
            "sha256": digest,
            "eval_metrics": eval_metrics or {},
        }

        if dry_run:
            logger.info("[Dry Run] Would promote run '%s' from %s -> %s", run_id, src, current_dir)
            return manifest

        self.copy_to_slot(src, current_dir)
        atomic_write_json(prod_root / "production_manifest.json", manifest)
        logger.info("Promoted run '%s' to production: %s", run_id, current_dir)
        return manifest
