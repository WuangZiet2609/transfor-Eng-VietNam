#!/usr/bin/env python3
"""CLI entrypoint for dataset ingestion, cleaning, filtering, splitting, and manifest creation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure `src/` is importable when running without editable install
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nmt.config.loader import load_config
from nmt.data.pipeline import DatasetPipeline
from nmt.utils.logging import configure_logging, get_logger
from nmt.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare English-Vietnamese NMT dataset splits.")
    parser.add_argument(
        "--data-config",
        type=Path,
        default=Path("configs/data/iwslt15_envi.yaml"),
        help="Path to dataset YAML config.",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Path to base YAML config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dot-notation override (repeatable), e.g. --override data.splitting.max_train_samples=5000",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(
        config_paths=[args.data_config],
        overrides=args.override,
        base_config=args.base_config,
    )
    configure_logging(config.log_level)
    set_global_seed(config.seed)
    logger = get_logger("scripts.prepare_data")

    pipeline = DatasetPipeline(config)
    manifest = pipeline.run()
    logger.info(
        "Prepared dataset '%s' | fingerprint=%s | train=%d val=%d test=%d",
        manifest["dataset_name"],
        manifest["dataset_fingerprint"][:12],
        manifest["splits"]["train"]["rows"],
        manifest["splits"]["validation"]["rows"],
        manifest["splits"]["test"]["rows"],
    )


if __name__ == "__main__":
    main()
