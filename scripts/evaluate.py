#!/usr/bin/env python3
"""CLI entrypoint for offline benchmarking of baseline or fine-tuned checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nmt.config.loader import load_config
from nmt.evaluation.evaluator import BenchmarkEvaluator
from nmt.tracking.registry import ExperimentRegistry
from nmt.utils.logging import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an En-Vi NMT model on validation/test splits.")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/iwslt15_envi.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/models/envit5_base.yaml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/evaluation/standard_eval.yaml"))
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--run-id", type=str, default=None, help="Existing run ID to evaluate.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit checkpoint path override.")
    parser.add_argument(
        "--baseline-preds",
        type=Path,
        default=None,
        help="Path to baseline predictions.jsonl for paired bootstrap significance & delta analysis.",
    )
    parser.add_argument("--tag", type=str, default=None, help="Tag when creating a new baseline eval run.")
    parser.add_argument("--override", action="append", default=[], help="Dot-notation config overrides.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_paths: list[Path] = [args.data_config, args.model_config, args.eval_config]

    # If evaluating a registered run, inherit its frozen model configuration unless overridden
    if args.run_id:
        base_cfg = load_config(base_config=args.base_config)
        rec = ExperimentRegistry(base_cfg.paths.registry_path).get_run(args.run_id)
        if rec is not None:
            frozen = Path(rec.experiment_dir) / "config_resolved.yaml"
            if frozen.exists():
                cfg_paths = [frozen, args.data_config, args.eval_config]

    config = load_config(
        config_paths=cfg_paths,
        overrides=args.override,
        base_config=args.base_config,
    )
    configure_logging(config.log_level)
    logger = get_logger("scripts.evaluate")

    evaluator = BenchmarkEvaluator(config)
    result = evaluator.evaluate(
        run_id=args.run_id,
        checkpoint_path=args.checkpoint,
        baseline_predictions_path=args.baseline_preds,
        tag=args.tag,
    )
    logger.info(
        "Evaluation metrics (%s): BLEU=%s | chrF2++=%s | TER=%s",
        result["run_id"],
        result["metrics"].get("bleu"),
        result["metrics"].get("chrf"),
        result["metrics"].get("ter"),
    )


if __name__ == "__main__":
    main()
