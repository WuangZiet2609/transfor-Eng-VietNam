#!/usr/bin/env python3
"""Aggregate evaluated runs into a cross-run leaderboard, significance table, and plots."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nmt.config.loader import load_config
from nmt.evaluation.reporter import ReportGenerator
from nmt.evaluation.significance import run_paired_bootstrap_test
from nmt.tracking.registry import ExperimentRegistry
from nmt.utils.io import read_jsonl
from nmt.utils.logging import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare multiple evaluated En-Vi NMT runs.")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--run-ids", nargs="*", default=None, help="Specific run IDs to compare.")
    parser.add_argument("--all-evaluated", action="store_true", help="Include every evaluated run.")
    parser.add_argument("--split", type=str, default="test", help="Split name recorded in registry.")
    parser.add_argument("--baseline-run-id", type=str, default=None, help="Baseline run ID for significance tests.")
    parser.add_argument("--comparison-id", type=str, default=None, help="Output folder name under experiments/comparisons/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(base_config=args.base_config)
    configure_logging(config.log_level)
    logger = get_logger("scripts.compare_runs")

    registry = ExperimentRegistry(config.paths.registry_path)
    if args.run_ids:
        selected = [r for rid in args.run_ids if (r := registry.get_run(rid)) is not None]
    else:
        selected = registry.list_runs(only_evaluated=True, split_name=args.split)

    rows: list[dict[str, Any]] = []
    preds_by_run: dict[str, list[dict[str, Any]]] = {}

    for rec in selected:
        split_res = rec.test_metrics.get(args.split)
        if not split_res:
            continue
        rows.append(
            {
                "run_id": rec.run_id,
                "model": rec.model_short_name,
                "mode": rec.mode,
                "dataset": rec.dataset_name,
                "promoted": rec.promoted,
                "bleu": split_res.get("bleu"),
                "chrf": split_res.get("chrf"),
                "ter": split_res.get("ter"),
                "latency_p50_ms": split_res.get("latency_p50_ms"),
                "num_samples": split_res.get("num_samples"),
            }
        )
        preds_file = split_res.get("predictions_path")
        if preds_file and Path(preds_file).exists():
            preds_by_run[rec.run_id] = read_jsonl(preds_file)

    significance_notes: list[dict[str, Any]] = []
    if args.baseline_run_id and args.baseline_run_id in preds_by_run:
        base_rows = preds_by_run[args.baseline_run_id]
        base_hyps = [str(r["hyp_vi"]) for r in base_rows]
        refs = [str(r["ref_vi"]) for r in base_rows]
        for rid, cand_rows in preds_by_run.items():
            if rid == args.baseline_run_id or len(cand_rows) != len(base_rows):
                continue
            cand_hyps = [str(r["hyp_vi"]) for r in cand_rows]
            sig = run_paired_bootstrap_test(
                baseline_hypotheses=base_hyps,
                candidate_hypotheses=cand_hyps,
                references=refs,
                n_resamples=config.eval.bootstrap_resamples,
                seed=config.seed,
            )
            significance_notes.append(
                {
                    "baseline_run_id": args.baseline_run_id,
                    "candidate_run_id": rid,
                    **sig,
                }
            )

    comp_id = args.comparison_id or datetime.now(timezone.utc).strftime("cmp_%Y%m%d_%H%M%S")
    out_dir = config.paths.comparisons_dir / comp_id
    artifacts = ReportGenerator.write_comparison_bundle(
        output_dir=out_dir,
        rows=rows,
        split_name=args.split,
        significance_notes=significance_notes,
    )
    logger.info("Comparison artifacts written to %s: %s", out_dir, artifacts)


if __name__ == "__main__":
    main()
