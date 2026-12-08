"""PEFT / LoRA wrapping, checkpoint detection, parameter auditing, and adapter merging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import PreTrainedModel

from nmt.config.schemas import LoRAConfig
from nmt.utils.logging import get_logger

logger = get_logger(__name__)


def is_lora_checkpoint(checkpoint_path: Path | str) -> bool:
    """Detect whether a directory contains a PEFT/LoRA adapter checkpoint."""
    path = Path(checkpoint_path)
    return path.is_dir() and (path / "adapter_config.json").exists()


def count_parameters(model: PreTrainedModel) -> dict[str, Any]:
    """Return total, trainable parameter counts and trainable percentage."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = round(100.0 * trainable / total, 4) if total > 0 else 0.0
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_percent": pct,
    }


def _resolve_target_modules(model: PreTrainedModel, requested: list[str]) -> list[str]:
    """Validate requested LoRA target module suffixes against the model, with safe fallback."""
    linear_suffixes: set[str] = set()
    for name, module in model.named_modules():
        if module.__class__.__name__ == "Linear":
            linear_suffixes.add(name.split(".")[-1])

    matched = [m for m in requested if m in linear_suffixes]
    if matched:
        return matched

    # Architecture-aware fallback covering Marian/mBART/NLLB and T5 naming conventions
    for candidate_group in (
        ["q_proj", "v_proj", "k_proj", "out_proj"],
        ["q", "v", "k", "o"],
    ):
        found = [m for m in candidate_group if m in linear_suffixes]
        if found:
            logger.warning(
                "Requested LoRA modules %s not found in model; falling back to %s",
                requested,
                found,
            )
            return found

    if linear_suffixes:
        fallback = sorted(linear_suffixes)[:2]
        logger.warning("Falling back to discovered linear modules for LoRA: %s", fallback)
        return fallback

    raise ValueError("Unable to discover any Linear modules in model for LoRA injection.")


def apply_lora(model: PreTrainedModel, lora_config: LoRAConfig) -> PreTrainedModel:
    """Wrap a Seq2Seq model with PEFT LoRA adapters for parameter-efficient fine-tuning."""
    try:
        from peft import LoraConfig as PeftLoraConfig
        from peft import TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "PEFT is required for LoRA fine-tuning. Install with: pip install peft"
        ) from exc

    target_modules = _resolve_target_modules(model, lora_config.target_modules)
    peft_cfg = PeftLoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=lora_config.r,
        lora_alpha=lora_config.lora_alpha,
        lora_dropout=lora_config.lora_dropout,
        target_modules=target_modules,
        bias=lora_config.bias,
    )
    wrapped = get_peft_model(model, peft_cfg)
    stats = count_parameters(wrapped)
    logger.info(
        "Applied LoRA (r=%d, alpha=%d, modules=%s): %d / %d trainable (%.3f%%)",
        lora_config.r,
        lora_config.lora_alpha,
        target_modules,
        stats["trainable_parameters"],
        stats["total_parameters"],
        stats["trainable_percent"],
    )
    return wrapped


def load_lora_model(
    base_model: PreTrainedModel,
    adapter_path: Path | str,
    is_trainable: bool = False,
    merge_on_inference: bool = True,
) -> PreTrainedModel:
    """Attach a saved PEFT/LoRA adapter onto a base model, optionally merging for fast inference."""
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise ImportError(
            "PEFT is required to load LoRA checkpoints. Install with: pip install peft"
        ) from exc

    peft_model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=is_trainable,
    )
    if not is_trainable and merge_on_inference and hasattr(peft_model, "merge_and_unload"):
        logger.info("Merging LoRA adapter weights into base model for zero-overhead inference.")
        return peft_model.merge_and_unload()
    return peft_model
