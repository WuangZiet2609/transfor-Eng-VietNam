"""End-to-end Seq2Seq fine-tuning orchestrator supporting Full & LoRA training and resumability."""

from __future__ import annotations

import inspect
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)

from nmt.config.schemas import AppConfig, DecodingConfig
from nmt.data.tokenizer_pipeline import TokenizationPipeline
from nmt.models.base import LoadedModelBundle
from nmt.models.factory import ModelFactory
from nmt.tracking.checkpoint_manager import CheckpointManager
from nmt.tracking.registry import ExperimentRegistry, RunRecord
from nmt.tracking.run_manager import RunManager
from nmt.training.callbacks import JsonlTelemetryCallback, SampleTranslationCallback
from nmt.training.metrics_hook import build_compute_metrics_fn
from nmt.utils.io import read_json
from nmt.utils.logging import get_logger
from nmt.utils.seed import set_global_seed

logger = get_logger(__name__)


def _resolve_precision_flags(config: AppConfig) -> tuple[bool, bool]:
    """Select (fp16, bf16) flags safely based on config and CUDA hardware capability."""
    has_cuda = torch.cuda.is_available() and config.device != "cpu"
    if not has_cuda:
        return False, False

    bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    cfg_bf16 = config.train.bf16
    cfg_fp16 = config.train.fp16

    use_bf16 = bf16_supported if cfg_bf16 == "auto" else bool(cfg_bf16 and bf16_supported)
    if use_bf16:
        return False, True
    use_fp16 = True if cfg_fp16 == "auto" else bool(cfg_fp16)
    return use_fp16, False


class NMTFineTuner:
    """Orchestrates reproducible English-Vietnamese Seq2Seq fine-tuning runs."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.run_manager = RunManager(config)
        self.checkpoint_manager = CheckpointManager(config)
        self.registry = ExperimentRegistry(config.paths.registry_path)

    def run(
        self,
        run_id: str | None = None,
        tag: str | None = None,
        resume_from_checkpoint: Path | str | None = None,
        bundle: LoadedModelBundle | None = None,
        extra_callbacks: Sequence[TrainerCallback] = (),
    ) -> dict[str, Any]:
        """Execute training, export best & last checkpoints, and register results."""
        set_global_seed(self.config.seed)

        dataset_dir = self.config.paths.processed_dir / self.config.data.name
        manifest_path = dataset_dir / "data_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Dataset manifest not found: {manifest_path}. Run scripts/prepare_data.py first."
            )
        manifest = read_json(manifest_path)
        dataset_fingerprint = manifest.get("dataset_fingerprint")
        probe_samples = manifest.get("probe_samples", [])

        ctx = self.run_manager.create_run(
            run_id=run_id,
            mode=self.config.train.mode,
            tag=tag,
            dataset_fingerprint=dataset_fingerprint,
        )

        self.registry.register_run(
            RunRecord(
                run_id=ctx.run_id,
                mode=self.config.train.mode,
                status="running",
                model_short_name=self.config.model.short_name,
                pretrained_name_or_path=self.config.model.pretrained_name_or_path,
                adapter=self.config.model.adapter,
                dataset_name=self.config.data.name,
                dataset_fingerprint=dataset_fingerprint,
                tag=tag,
                experiment_dir=str(ctx.experiment_dir),
                checkpoint_dir=str(ctx.checkpoint_dir),
                best_checkpoint_dir=str(ctx.best_checkpoint_dir),
                is_lora=self.config.model.lora.enabled,
            )
        )

        try:
            loaded_bundle = bundle or ModelFactory.load(
                model_config=self.config.model,
                device_preference=self.config.device,
                mode="train",
                cache_dir=self.config.paths.pretrained_cache_dir,
            )

            tok_pipeline = TokenizationPipeline(
                config=self.config,
                tokenizer=loaded_bundle.tokenizer,
                adapter=loaded_bundle.adapter,
            )
            tokenized = tok_pipeline.build_datasets(dataset_dir, splits=["train", "validation"])
            train_ds = tokenized["train"]
            eval_ds = tokenized["validation"]
            if (
                self.config.train.eval_max_samples is not None
                and len(eval_ds) > self.config.train.eval_max_samples
            ):
                eval_ds = eval_ds.select(range(self.config.train.eval_max_samples))

            use_fp16, use_bf16 = _resolve_precision_flags(self.config)
            collator = tok_pipeline.build_collator(
                model=loaded_bundle.model,
                pad_to_multiple_of=8 if (use_fp16 or use_bf16) else None,
            )

            train_cfg = self.config.train
            sig_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
            args_kwargs: dict[str, Any] = {
                "output_dir": str(ctx.checkpoint_dir),
                "num_train_epochs": train_cfg.num_train_epochs,
                "max_steps": train_cfg.max_steps,
                "learning_rate": train_cfg.learning_rate,
                "weight_decay": train_cfg.weight_decay,
                "lr_scheduler_type": train_cfg.lr_scheduler_type,
                "per_device_train_batch_size": train_cfg.per_device_train_batch_size,
                "per_device_eval_batch_size": train_cfg.per_device_eval_batch_size,
                "gradient_accumulation_steps": train_cfg.gradient_accumulation_steps,
                "label_smoothing_factor": train_cfg.label_smoothing_factor,
                "max_grad_norm": train_cfg.max_grad_norm,
                "save_strategy": train_cfg.save_strategy,
                "save_steps": train_cfg.save_steps,
                "logging_steps": train_cfg.logging_steps,
                "save_total_limit": train_cfg.save_total_limit,
                "predict_with_generate": True,
                "generation_max_length": self.config.model.max_target_length,
                "generation_num_beams": train_cfg.eval_num_beams,
                "load_best_model_at_end": True,
                "metric_for_best_model": train_cfg.metric_for_best_model,
                "greater_is_better": train_cfg.greater_is_better,
                "fp16": use_fp16,
                "bf16": use_bf16,
                "seed": self.config.seed,
                "dataloader_num_workers": train_cfg.dataloader_num_workers,
                "report_to": ["tensorboard"],
                "use_cpu": self.config.device == "cpu",
                "remove_unused_columns": True,
            }

            # Handle transformers 4.x vs 5.x parameter changes seamlessly
            if "logging_dir" in sig_params:
                args_kwargs["logging_dir"] = str(ctx.tensorboard_dir)
            else:
                os.environ["TENSORBOARD_LOGGING_DIR"] = str(ctx.tensorboard_dir)

            if "warmup_ratio" in sig_params:
                args_kwargs["warmup_ratio"] = train_cfg.warmup_ratio
            elif "warmup_steps" in sig_params:
                args_kwargs["warmup_steps"] = train_cfg.warmup_ratio

            if "eval_strategy" in sig_params:
                args_kwargs["eval_strategy"] = train_cfg.eval_strategy
            else:
                args_kwargs["evaluation_strategy"] = train_cfg.eval_strategy
            if train_cfg.eval_strategy == "steps":
                args_kwargs["eval_steps"] = train_cfg.eval_steps
            if "use_cpu" not in sig_params:
                args_kwargs.pop("use_cpu", None)
                args_kwargs["no_cuda"] = self.config.device == "cpu"

            training_args = Seq2SeqTrainingArguments(**args_kwargs)

            compute_metrics = build_compute_metrics_fn(
                tokenizer=loaded_bundle.tokenizer,
                adapter=loaded_bundle.adapter,
                sacrebleu_tokenize=self.config.eval.sacrebleu_tokenize,
            )

            callbacks = [
                EarlyStoppingCallback(
                    early_stopping_patience=train_cfg.early_stopping_patience,
                    early_stopping_threshold=train_cfg.early_stopping_threshold,
                ),
                JsonlTelemetryCallback(ctx.train_metrics_path),
                SampleTranslationCallback(
                    probe_samples=probe_samples,
                    tokenizer=loaded_bundle.tokenizer,
                    adapter=loaded_bundle.adapter,
                    output_dir=ctx.val_samples_dir,
                    max_source_length=self.config.model.max_source_length,
                    decoding=DecodingConfig(
                        num_beams=train_cfg.eval_num_beams,
                        max_new_tokens=min(self.config.model.max_target_length, 160),
                    ),
                ),
                *extra_callbacks,
            ]

            trainer_kwargs: dict[str, Any] = {
                "model": loaded_bundle.model,
                "args": training_args,
                "train_dataset": train_ds,
                "eval_dataset": eval_ds,
                "data_collator": collator,
                "compute_metrics": compute_metrics,
                "callbacks": callbacks,
            }
            trainer_sig = inspect.signature(Seq2SeqTrainer.__init__).parameters
            if "processing_class" in trainer_sig:
                trainer_kwargs["processing_class"] = loaded_bundle.tokenizer
            else:
                trainer_kwargs["tokenizer"] = loaded_bundle.tokenizer

            trainer = Seq2SeqTrainer(**trainer_kwargs)

            logger.info(
                "Starting fine-tuning run '%s' (mode=%s, train=%d, val=%d)",
                ctx.run_id,
                train_cfg.mode,
                len(train_ds),
                len(eval_ds),
            )
            train_output = trainer.train(
                resume_from_checkpoint=str(resume_from_checkpoint) if resume_from_checkpoint else None
            )

            # Save final model into `best/` (since load_best_model_at_end=True restored best weights)
            ctx.best_checkpoint_dir.mkdir(parents=True, exist_ok=True)
            trainer.save_model(str(ctx.best_checkpoint_dir))
            loaded_bundle.tokenizer.save_pretrained(str(ctx.best_checkpoint_dir))

            final_val_metrics = trainer.evaluate()
            normalized_val = {
                k.replace("eval_", ""): (round(float(v), 4) if isinstance(v, (int, float)) else v)
                for k, v in final_val_metrics.items()
            }

            self.checkpoint_manager.write_checkpoint_metadata(
                checkpoint_dir=ctx.best_checkpoint_dir,
                run_id=ctx.run_id,
                model_config=self.config.model.model_dump(mode="json"),
                metrics=normalized_val,
                step=trainer.state.global_step,
                epoch=trainer.state.epoch,
                is_lora=loaded_bundle.is_lora,
            )

            # Persist `last/` slot cleanly
            ctx.last_checkpoint_dir.mkdir(parents=True, exist_ok=True)
            trainer.save_model(str(ctx.last_checkpoint_dir))
            loaded_bundle.tokenizer.save_pretrained(str(ctx.last_checkpoint_dir))
            if train_cfg.prune_last_optimizer_state:
                self.checkpoint_manager.prune_optimizer_states(ctx.last_checkpoint_dir)

            summary = {
                "run_id": ctx.run_id,
                "status": "completed",
                "global_step": trainer.state.global_step,
                "train_loss": round(float(train_output.training_loss), 4),
                "val_metrics": normalized_val,
                "best_checkpoint_dir": str(ctx.best_checkpoint_dir),
                "experiment_dir": str(ctx.experiment_dir),
            }
            self.run_manager.finalize_run(ctx, status="completed", extra=summary)
            self.registry.update_run(
                ctx.run_id,
                status="completed",
                val_metrics=normalized_val,
                best_checkpoint_dir=str(ctx.best_checkpoint_dir),
            )
            logger.info("Completed fine-tuning run '%s' | val=%s", ctx.run_id, normalized_val)
            return summary

        except Exception as exc:
            self.run_manager.finalize_run(ctx, status="failed", extra={"error": str(exc)})
            self.registry.update_run(ctx.run_id, status="failed")
            logger.exception("Fine-tuning run '%s' failed.", ctx.run_id)
            raise
