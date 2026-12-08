#!/usr/bin/env python3
"""Verify evaluation completeness and promote a run's best checkpoint to production."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nmt.config.loader import load_config
from nmt.tracking.checkpoint_manager import CheckpointManager
from nmt.tracking.registry import ExperimentRegistry
from nmt.utils.logging import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Promote a verified En-Vi NMT checkpoint to production.")
    parser.add_argument("--run-id", type=str, required=True, help="Run ID to promote.")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--split", type=str, default="test", help="Required evaluated split name.")
    parser.add_argument(
        "--allow-unevaluated",
        action="store_true",
        help="Bypass the test-evaluation gate (not recommended for production).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify checks without copying files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(base_config=args.base_config)
    configure_logging(config.log_level)
    logger = get_logger("scripts.promote_model")

    registry = ExperimentRegistry(config.paths.registry_path)
    ckpt_manager = CheckpointManager(config)

    rec = registry.get_run(args.run_id)
    if rec is None:
        raise SystemExit(f"Run ID '{args.run_id}' not found in {config.paths.registry_path}.")
    if not rec.best_checkpoint_dir or not Path(rec.best_checkpoint_dir).exists():
        raise SystemExit(f"Best checkpoint directory missing for run '{args.run_id}': {rec.best_checkpoint_dir}")
    if not args.allow_unevaluated and args.split not in rec.test_metrics:
        raise SystemExit(
            f"Run '{args.run_id}' has no '{args.split}' evaluation metrics. "
            f"Run scripts/evaluate.py --run-id {args.run_id} first (or pass --allow-unevaluated)."
        )

    manifest = ckpt_manager.promote_to_production(
        run_id=args.run_id,
        source_checkpoint_dir=rec.best_checkpoint_dir,
        eval_metrics=rec.test_metrics.get(args.split, rec.val_metrics),
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        registry.mark_promoted(args.run_id)
    logger.info("Promotion manifest: %s", manifest)


if __name__ == "__main__":
    main()
