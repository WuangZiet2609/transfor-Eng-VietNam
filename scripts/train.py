#!/usr/bin/env python3
"""CLI entrypoint for Full or LoRA fine-tuning of English-Vietnamese Seq2Seq models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nmt.config.loader import load_config
from nmt.training.trainer import NMTFineTuner
from nmt.utils.logging import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune an En-Vi Seq2Seq translation model.")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/iwslt15_envi.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/models/envit5_base.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/training/full_finetune.yaml"))
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--run-id", type=str, default=None, help="Optional explicit run ID.")
    parser.add_argument("--tag", type=str, default=None, help="Optional experiment tag appended to run ID.")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to an existing checkpoint directory to resume training.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dot-notation config override (repeatable), e.g. --override train.learning_rate=2e-5",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(
        config_paths=[args.data_config, args.model_config, args.train_config],
        overrides=args.override,
        base_config=args.base_config,
    )
    configure_logging(config.log_level)
    logger = get_logger("scripts.train")

    trainer = NMTFineTuner(config)
    summary = trainer.run(
        run_id=args.run_id,
        tag=args.tag,
        resume_from_checkpoint=args.resume_from,
    )
    logger.info("Training finished successfully: %s", summary)


if __name__ == "__main__":
    main()
