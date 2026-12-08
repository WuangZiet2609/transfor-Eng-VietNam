"""Unified Seq2Seq ModelFactory supporting pretrained Hub, local full, and LoRA checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from nmt.config.schemas import ModelConfig
from nmt.models.adapters import get_adapter
from nmt.models.base import LoadedModelBundle
from nmt.models.peft_utils import apply_lora, count_parameters, is_lora_checkpoint, load_lora_model
from nmt.utils.device import resolve_device_and_dtype
from nmt.utils.io import read_json
from nmt.utils.logging import get_logger

logger = get_logger(__name__)


def _load_seq2seq_pretrained(
    source: str,
    load_dtype: torch.dtype,
    cache_dir: str | None,
):
    """Load AutoModelForSeq2SeqLM compatibly across transformers 4.x and 5.x."""
    try:
        return AutoModelForSeq2SeqLM.from_pretrained(
            source,
            torch_dtype=load_dtype,
            cache_dir=cache_dir,
        )
    except TypeError:
        return AutoModelForSeq2SeqLM.from_pretrained(
            source,
            dtype=load_dtype,
            cache_dir=cache_dir,
        )


class ModelFactory:
    """Loads models, tokenizers, and adapters across training, evaluation, and inference modes."""

    @staticmethod
    def load(
        model_config: ModelConfig,
        checkpoint_path: Path | str | None = None,
        device_preference: str = "auto",
        mode: Literal["train", "eval", "infer"] = "infer",
        cache_dir: Path | str | None = None,
    ) -> LoadedModelBundle:
        """Load a complete `LoadedModelBundle` ready for the requested execution mode."""
        adapter = get_adapter(model_config)
        device, dtype = resolve_device_and_dtype(device_preference)
        resolved_source = str(checkpoint_path) if checkpoint_path else model_config.pretrained_name_or_path
        cache_str = str(cache_dir) if cache_dir else None

        ckpt_is_lora = bool(checkpoint_path and is_lora_checkpoint(checkpoint_path))
        use_lora = ckpt_is_lora or (mode == "train" and model_config.lora.enabled)

        # In training mode, keep weights in fp32 so Trainer mixed-precision scaler works cleanly
        load_dtype = torch.float32 if mode == "train" else dtype

        if ckpt_is_lora:
            base_source = ModelFactory._resolve_lora_base_model(
                Path(checkpoint_path), fallback=model_config.pretrained_name_or_path
            )
            logger.info("Loading base model '%s' with LoRA adapter '%s'", base_source, checkpoint_path)
            tokenizer_source = (
                str(checkpoint_path)
                if (Path(checkpoint_path) / "tokenizer_config.json").exists()
                else base_source
            )
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, cache_dir=cache_str)
            adapter.configure_tokenizer(tokenizer)
            base_model = _load_seq2seq_pretrained(base_source, load_dtype, cache_str)
            model = load_lora_model(
                base_model=base_model,
                adapter_path=checkpoint_path,
                is_trainable=(mode == "train"),
                merge_on_inference=(mode != "train" and model_config.lora.merge_on_inference),
            )
        else:
            logger.info("Loading Seq2Seq model from '%s' (mode=%s, device=%s)", resolved_source, mode, device)
            tokenizer = AutoTokenizer.from_pretrained(resolved_source, cache_dir=cache_str)
            adapter.configure_tokenizer(tokenizer)
            model = _load_seq2seq_pretrained(resolved_source, load_dtype, cache_str)
            if mode == "train" and model_config.lora.enabled:
                model = apply_lora(model, model_config.lora)

        if mode == "train" and model_config.gradient_checkpointing:
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
                if hasattr(model.config, "use_cache"):
                    model.config.use_cache = False

        if mode != "train":
            model.to(device)
            model.eval()

        param_stats = count_parameters(model)
        return LoadedModelBundle(
            model=model,
            tokenizer=tokenizer,
            adapter=adapter,
            device=device,
            dtype=load_dtype,
            model_config=model_config,
            source_path=resolved_source,
            is_lora=use_lora,
            metadata={
                "mode": mode,
                "adapter": adapter.name,
                **param_stats,
            },
        )

    @staticmethod
    def _resolve_lora_base_model(adapter_dir: Path, fallback: str) -> str:
        adapter_cfg_path = adapter_dir / "adapter_config.json"
        if adapter_cfg_path.exists():
            cfg = read_json(adapter_cfg_path)
            base_name = cfg.get("base_model_name_or_path")
            if isinstance(base_name, str) and base_name.strip():
                return base_name
        return fallback
