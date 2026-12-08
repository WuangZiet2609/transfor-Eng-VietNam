"""Integration smoke tests for full & LoRA fine-tuning, evaluation, tracking, and promotion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nmt.config.schemas import AppConfig
from nmt.data.pipeline import DatasetPipeline
from nmt.evaluation.evaluator import BenchmarkEvaluator
from nmt.models.factory import ModelFactory
from nmt.tracking.checkpoint_manager import CheckpointManager
from nmt.tracking.registry import ExperimentRegistry
from nmt.training.trainer import NMTFineTuner


def _prepare_tiny_dataset(cfg: AppConfig, sample_raw_df: pd.DataFrame) -> None:
    cfg.data.splitting.train_ratio = 0.6
    cfg.data.splitting.val_ratio = 0.2
    cfg.data.splitting.test_ratio = 0.2
    DatasetPipeline(cfg).run(raw_df=sample_raw_df)


def test_full_finetune_eval_and_promotion_smoke(
    tiny_app_config: AppConfig,
    sample_raw_df: pd.DataFrame,
) -> None:
    _prepare_tiny_dataset(tiny_app_config, sample_raw_df)

    tiny_app_config.train.mode = "full"
    tiny_app_config.model.lora.enabled = False
    tiny_app_config.train.num_train_epochs = 1.0
    tiny_app_config.train.max_steps = 2
    tiny_app_config.train.per_device_train_batch_size = 2
    tiny_app_config.train.per_device_eval_batch_size = 2
    tiny_app_config.train.gradient_accumulation_steps = 1
    tiny_app_config.train.logging_steps = 1
    tiny_app_config.train.eval_num_beams = 1
    tiny_app_config.train.eval_strategy = "epoch"
    tiny_app_config.train.save_strategy = "epoch"
    tiny_app_config.train.fp16 = False
    tiny_app_config.train.bf16 = False
    tiny_app_config.eval.profile_warmup_samples = 1
    tiny_app_config.eval.profile_benchmark_samples = 2

    summary = NMTFineTuner(tiny_app_config).run(tag="smoke_full")
    run_id = summary["run_id"]
    best_dir = Path(summary["best_checkpoint_dir"])
    assert best_dir.exists()
    assert (best_dir / "checkpoint_meta.json").exists()

    registry = ExperimentRegistry(tiny_app_config.paths.registry_path)
    rec = registry.get_run(run_id)
    assert rec is not None and rec.status == "completed"

    # Evaluate the fine-tuned checkpoint end-to-end
    eval_res = BenchmarkEvaluator(tiny_app_config).evaluate(run_id=run_id)
    assert "bleu" in eval_res["metrics"]
    assert "chrf" in eval_res["metrics"]

    # Promote to production and verify integrity + reloadability
    ckpt_mgr = CheckpointManager(tiny_app_config)
    manifest = ckpt_mgr.promote_to_production(run_id=run_id, source_checkpoint_dir=best_dir)
    registry.mark_promoted(run_id)
    assert Path(manifest["production_checkpoint_dir"]).exists()
    assert registry.get_production_run_id() == run_id

    reloaded = ModelFactory.load(
        model_config=tiny_app_config.model,
        checkpoint_path=manifest["production_checkpoint_dir"],
        device_preference="cpu",
        mode="infer",
    )
    assert reloaded.model is not None


def test_lora_finetune_and_reload_smoke(
    tiny_app_config: AppConfig,
    sample_raw_df: pd.DataFrame,
) -> None:
    _prepare_tiny_dataset(tiny_app_config, sample_raw_df)

    tiny_app_config.train.mode = "lora"
    tiny_app_config.model.lora.enabled = True
    tiny_app_config.model.lora.r = 4
    tiny_app_config.model.lora.lora_alpha = 8
    tiny_app_config.model.lora.target_modules = ["q", "v"]
    tiny_app_config.train.num_train_epochs = 1.0
    tiny_app_config.train.max_steps = 2
    tiny_app_config.train.per_device_train_batch_size = 2
    tiny_app_config.train.per_device_eval_batch_size = 2
    tiny_app_config.train.gradient_accumulation_steps = 1
    tiny_app_config.train.logging_steps = 1
    tiny_app_config.train.eval_num_beams = 1
    tiny_app_config.train.fp16 = False
    tiny_app_config.train.bf16 = False

    summary = NMTFineTuner(tiny_app_config).run(tag="smoke_lora")
    best_dir = Path(summary["best_checkpoint_dir"])
    assert (best_dir / "adapter_config.json").exists()

    reloaded = ModelFactory.load(
        model_config=tiny_app_config.model,
        checkpoint_path=best_dir,
        device_preference="cpu",
        mode="infer",
    )
    assert reloaded.is_lora is True
