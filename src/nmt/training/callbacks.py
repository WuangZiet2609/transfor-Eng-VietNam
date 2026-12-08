"""Custom Seq2SeqTrainer callbacks for JSONL telemetry and periodic probe translations."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import (
    PreTrainedTokenizerBase,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from nmt.config.schemas import DecodingConfig
from nmt.inference.decoding import build_generation_kwargs
from nmt.models.base import BaseModelAdapter
from nmt.utils.io import append_jsonl
from nmt.utils.logging import get_logger

logger = get_logger(__name__)


class JsonlTelemetryCallback(TrainerCallback):
    """Persists step/epoch training & validation metrics to `train_metrics.jsonl`."""

    def __init__(self, output_path: Path | str) -> None:
        self.output_path = Path(output_path)

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "global_step": state.global_step,
            "epoch": round(float(state.epoch), 4) if state.epoch is not None else None,
            **logs,
        }
        append_jsonl(self.output_path, record)


class SampleTranslationCallback(TrainerCallback):
    """Generates qualitative translations on fixed probe sentences at each evaluation step."""

    def __init__(
        self,
        probe_samples: list[dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        adapter: BaseModelAdapter,
        output_dir: Path | str,
        max_source_length: int = 256,
        decoding: DecodingConfig | None = None,
    ) -> None:
        self.probe_samples = probe_samples
        self.tokenizer = tokenizer
        self.adapter = adapter
        self.output_dir = Path(output_dir)
        self.max_source_length = max_source_length
        self.decoding = decoding or DecodingConfig(num_beams=2, max_new_tokens=128)
        self._eval_counter = 0

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: Any = None,
        **kwargs: Any,
    ) -> None:
        if model is None or not self.probe_samples:
            return

        self._eval_counter += 1
        out_file = self.output_dir / f"eval_{self._eval_counter:02d}_step_{state.global_step}.jsonl"
        if out_file.exists():
            out_file.unlink()

        sources = [str(sample["src_en"]) for sample in self.probe_samples]
        formatted = self.adapter.format_source(sources)
        device = next(model.parameters()).device

        was_training = model.training
        model.eval()
        try:
            encoded = self.tokenizer(
                formatted,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_source_length,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            gen_kwargs = build_generation_kwargs(
                decoding=self.decoding,
                tokenizer=self.tokenizer,
                adapter=self.adapter,
            )
            with torch.inference_mode():
                gen_ids = model.generate(**encoded, **gen_kwargs)
            decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            cleaned = self.adapter.clean_decoded_output(decoded)

            for sample, hyp in zip(self.probe_samples, cleaned, strict=True):
                append_jsonl(
                    out_file,
                    {
                        "global_step": state.global_step,
                        "epoch": round(float(state.epoch), 4) if state.epoch is not None else None,
                        "id": sample.get("id"),
                        "src_en": sample["src_en"],
                        "ref_vi": sample.get("tgt_vi", ""),
                        "hyp_vi": hyp,
                    },
                )
            logger.info("Logged %d probe translations to %s", len(cleaned), out_file)
        finally:
            if was_training:
                model.train()
