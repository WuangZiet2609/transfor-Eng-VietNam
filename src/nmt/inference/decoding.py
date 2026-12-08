"""Decoding presets and generation kwargs builder for Hugging Face Seq2Seq models."""

from __future__ import annotations

from typing import Any

from transformers import PreTrainedTokenizerBase

from nmt.config.schemas import DecodingConfig
from nmt.models.base import BaseModelAdapter

DECODING_PRESETS: dict[str, dict[str, Any]] = {
    "fast_greedy": {
        "num_beams": 1,
        "early_stopping": False,
        "no_repeat_ngram_size": 3,
        "length_penalty": 1.0,
        "do_sample": False,
    },
    "balanced_beam": {
        "num_beams": 4,
        "early_stopping": True,
        "no_repeat_ngram_size": 3,
        "length_penalty": 1.0,
        "do_sample": False,
    },
    "high_quality_beam": {
        "num_beams": 6,
        "early_stopping": True,
        "no_repeat_ngram_size": 3,
        "length_penalty": 1.1,
        "do_sample": False,
    },
}


def resolve_decoding_config(
    base: DecodingConfig | None = None,
    overrides: dict[str, Any] | None = None,
) -> DecodingConfig:
    """Merge preset defaults, base DecodingConfig, and request-level overrides."""
    data = (base or DecodingConfig()).model_dump()
    if overrides:
        clean_overrides = {k: v for k, v in overrides.items() if v is not None}
        preset_name = clean_overrides.get("preset")
        if preset_name in DECODING_PRESETS:
            data.update(DECODING_PRESETS[preset_name])
        data.update(clean_overrides)
    return DecodingConfig.model_validate(data)


def build_generation_kwargs(
    decoding: DecodingConfig,
    tokenizer: PreTrainedTokenizerBase,
    adapter: BaseModelAdapter,
) -> dict[str, Any]:
    """Translate validated `DecodingConfig` and adapter rules into `model.generate()` kwargs."""
    kwargs: dict[str, Any] = {
        "num_beams": decoding.num_beams,
        "max_new_tokens": decoding.max_new_tokens,
        "min_new_tokens": decoding.min_new_tokens,
        "no_repeat_ngram_size": decoding.no_repeat_ngram_size,
        "do_sample": decoding.do_sample,
    }
    if decoding.num_beams > 1:
        kwargs["early_stopping"] = decoding.early_stopping
        kwargs["length_penalty"] = decoding.length_penalty
    if decoding.do_sample:
        kwargs["temperature"] = decoding.temperature
        kwargs["top_p"] = decoding.top_p

    adapter_kwargs = adapter.get_generation_kwargs(tokenizer, decoding)
    kwargs.update(adapter_kwargs)
    return kwargs
