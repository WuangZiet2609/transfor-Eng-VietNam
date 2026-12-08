"""End-to-end offline BenchmarkEvaluator orchestrating inference, metrics, profiling, and persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from nmt.config.schemas import AppConfig
from nmt.evaluation.error_analysis import ErrorAnalyzer
from nmt.evaluation.metrics import compute_corpus_metrics, compute_sentence_chrf
from nmt.evaluation.profiler import LatencyProfiler
from nmt.evaluation.reporter import ReportGenerator
from nmt.evaluation.significance import run_paired_bootstrap_test
from nmt.inference.translator import Translator
from nmt.models.factory import ModelFactory
from nmt.tracking.registry import ExperimentRegistry, RunRecord
from nmt.tracking.run_manager import RunManager
from nmt.utils.io import append_jsonl, atomic_write_json, ensure_dir, read_jsonl
from nmt.utils.logging import get_logger

logger = get_logger(__name__)


class BenchmarkEvaluator:
    """Evaluates a baseline or fine-tuned checkpoint on a held-out processed split."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.registry = ExperimentRegistry(config.paths.registry_path)
        self.run_manager = RunManager(config)
        self.error_analyzer = ErrorAnalyzer(config.eval)
        self.profiler = LatencyProfiler()

    def evaluate(
        self,
        run_id: str | None = None,
        checkpoint_path: Path | str | None = None,
        baseline_predictions_path: Path | str | None = None,
        tag: str | None = None,
        translator: Translator | None = None,
    ) -> dict[str, Any]:
        """Run full evaluation workflow and persist metrics, predictions, error analysis, and report."""
        split_name = self.config.eval.split
        dataset_dir = self.config.paths.processed_dir / self.config.data.name
        split_path = dataset_dir / f"{split_name}.parquet"
        if not split_path.exists():
            raise FileNotFoundError(
                f"Processed evaluation split not found: {split_path}. Run scripts/prepare_data.py first."
            )

        df = pd.read_parquet(split_path)
        if self.config.eval.max_samples is not None and len(df) > self.config.eval.max_samples:
            df = df.head(self.config.eval.max_samples).copy()

        # Resolve existing fine-tuned run or register a new baseline evaluation run
        resolved_ckpt: Path | str | None = checkpoint_path
        if run_id is not None:
            existing = self.registry.get_run(run_id)
            if existing is not None:
                if resolved_ckpt is None and existing.best_checkpoint_dir:
                    resolved_ckpt = existing.best_checkpoint_dir
                eval_out_dir = ensure_dir(Path(existing.experiment_dir) / "eval" / f"{self.config.data.name}_{split_name}")
            else:
                ctx = self.run_manager.create_run(run_id=run_id, mode="eval", tag=tag)
                self.registry.register_run(
                    RunRecord(
                        run_id=ctx.run_id,
                        mode="eval",
                        status="completed",
                        model_short_name=self.config.model.short_name,
                        pretrained_name_or_path=self.config.model.pretrained_name_or_path,
                        adapter=self.config.model.adapter,
                        dataset_name=self.config.data.name,
                        tag=tag,
                        experiment_dir=str(ctx.experiment_dir),
                        best_checkpoint_dir=str(resolved_ckpt) if resolved_ckpt else None,
                    )
                )
                eval_out_dir = ensure_dir(ctx.eval_dir / f"{self.config.data.name}_{split_name}")
        else:
            ctx = self.run_manager.create_run(mode="baseline_eval", tag=tag or "baseline")
            run_id = ctx.run_id
            self.registry.register_run(
                RunRecord(
                    run_id=run_id,
                    mode="baseline_eval",
                    status="completed",
                    model_short_name=self.config.model.short_name,
                    pretrained_name_or_path=self.config.model.pretrained_name_or_path,
                    adapter=self.config.model.adapter,
                    dataset_name=self.config.data.name,
                    tag=tag or "baseline",
                    experiment_dir=str(ctx.experiment_dir),
                    best_checkpoint_dir=str(resolved_ckpt) if resolved_ckpt else None,
                )
            )
            eval_out_dir = ensure_dir(ctx.eval_dir / f"{self.config.data.name}_{split_name}")

        if translator is None:
            bundle = ModelFactory.load(
                model_config=self.config.model,
                checkpoint_path=resolved_ckpt,
                device_preference=self.config.device,
                mode="eval",
                cache_dir=self.config.paths.pretrained_cache_dir,
            )
            translator = Translator(bundle=bundle, default_decoding=self.config.model.decoding)

        sources = df["src_en"].astype(str).tolist()
        references = df["tgt_vi"].astype(str).tolist()
        domains = df["domain"].astype(str).tolist() if "domain" in df.columns else None
        ids = df["id"].astype(str).tolist() if "id" in df.columns else [str(i) for i in range(len(df))]

        logger.info("Evaluating run '%s' on %d samples (%s/%s)...", run_id, len(sources), self.config.data.name, split_name)
        results = translator.translate_batch(sources)
        hypotheses = [r.translated_text for r in results]

        metrics = compute_corpus_metrics(
            hypotheses=hypotheses,
            references=references,
            sources=sources,
            sacrebleu_tokenize=self.config.eval.sacrebleu_tokenize,
            compute_chrf=self.config.eval.compute_chrf,
            compute_ter=self.config.eval.compute_ter,
            compute_bertscore=self.config.eval.compute_bertscore,
            bertscore_model=self.config.eval.bertscore_model,
            compute_comet=self.config.eval.compute_comet,
            comet_model=self.config.eval.comet_model,
        )

        # Optional paired significance comparison against baseline predictions
        baseline_hyps: list[str] | None = None
        significance: dict[str, Any] | None = None
        if baseline_predictions_path is not None:
            base_rows = read_jsonl(baseline_predictions_path)
            if len(base_rows) == len(hypotheses):
                baseline_hyps = [str(row["hyp_vi"]) for row in base_rows]
                if self.config.eval.run_significance_test:
                    significance = run_paired_bootstrap_test(
                        baseline_hypotheses=baseline_hyps,
                        candidate_hypotheses=hypotheses,
                        references=references,
                        n_resamples=self.config.eval.bootstrap_resamples,
                        seed=self.config.seed,
                        sacrebleu_tokenize=self.config.eval.sacrebleu_tokenize,
                    )
            else:
                logger.warning(
                    "Baseline predictions length (%d) != current split length (%d); skipping paired comparison.",
                    len(base_rows),
                    len(hypotheses),
                )

        efficiency: dict[str, Any] = {}
        if self.config.eval.profile_latency:
            efficiency = self.profiler.profile(
                translator=translator,
                sample_texts=sources,
                warmup_samples=self.config.eval.profile_warmup_samples,
                benchmark_samples=self.config.eval.profile_benchmark_samples,
                checkpoint_path=resolved_ckpt,
            )

        error_analysis = self.error_analyzer.analyze(
            sources=sources,
            references=references,
            hypotheses=hypotheses,
            domains=domains,
            baseline_hypotheses=baseline_hyps,
        )

        # Persist predictions.jsonl cleanly (overwrite if re-evaluating same split)
        preds_path = eval_out_dir / "predictions.jsonl"
        if preds_path.exists():
            preds_path.unlink()
        for idx, (rec_id, src, ref, hyp, res) in enumerate(
            zip(ids, sources, references, hypotheses, results, strict=True)
        ):
            append_jsonl(
                preds_path,
                {
                    "index": idx,
                    "id": rec_id,
                    "src_en": src,
                    "ref_vi": ref,
                    "hyp_vi": hyp,
                    "sent_chrf": compute_sentence_chrf(hyp, ref),
                    "num_source_tokens": res.num_source_tokens,
                    "num_target_tokens": res.num_target_tokens,
                },
            )

        full_metrics_payload = {
            "run_id": run_id,
            "dataset_name": self.config.data.name,
            "split": split_name,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint_source": str(resolved_ckpt or self.config.model.pretrained_name_or_path),
            "decoding_config": self.config.model.decoding.model_dump(mode="json"),
            "metrics": metrics,
            "efficiency": efficiency,
            "significance_vs_baseline": significance,
        }

        atomic_write_json(eval_out_dir / "metrics.json", full_metrics_payload)
        atomic_write_json(eval_out_dir / "error_analysis.json", error_analysis)
        report_path = ReportGenerator.write_single_run_report(
            output_path=eval_out_dir / "report.md",
            run_id=run_id,
            split_name=f"{self.config.data.name}/{split_name}",
            metrics=metrics,
            error_analysis=error_analysis,
            efficiency=efficiency,
            significance=significance,
        )

        registry_summary = {
            "bleu": metrics.get("bleu"),
            "chrf": metrics.get("chrf"),
            "ter": metrics.get("ter"),
            "num_samples": metrics.get("num_samples"),
            "latency_p50_ms": efficiency.get("single_latency_ms_p50"),
            "eval_dir": str(eval_out_dir),
            "predictions_path": str(preds_path),
            "report_path": str(report_path),
        }
        self.registry.record_eval_metrics(run_id, split_name, registry_summary)
        logger.info(
            "Evaluation complete for '%s' (%s): BLEU=%.2f, chrF2++=%.2f | report=%s",
            run_id,
            split_name,
            metrics.get("bleu", 0.0),
            metrics.get("chrf", 0.0),
            report_path,
        )
        return full_metrics_payload
