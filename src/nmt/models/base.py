"""Abstract model adapter interface and LoadedModelBundle contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from nmt.config.schemas import DecodingConfig, ModelConfig


class BaseModelAdapter(ABC):
    """Encapsulates architecture-specific prompt prefixes, language tokens, and cleanup."""

    name: str = "base"

    def __init__(self, model_config: ModelConfig) -> None:
        self.model_config = model_config

    @abstractmethod
    def format_source(self, texts: list[str]) -> list[str]:
        """Format English source texts for the model's expected input convention."""

    @abstractmethod
    def format_target(self, texts: list[str]) -> list[str]:
        """Format Vietnamese reference texts for supervised fine-tuning targets."""

    def configure_tokenizer(self, tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
        """Configure tokenizer language codes if required by the model family."""
        return tokenizer

    def get_generation_kwargs(
        self,
        tokenizer: PreTrainedTokenizerBase,
        decoding: DecodingConfig,
    ) -> dict[str, Any]:
        """Return architecture-specific kwargs merged into `model.generate(...)`."""
        return {}

    def clean_decoded_output(self, texts: list[str]) -> list[str]:
        """Strip model-specific prefixes or stray special markers from decoded outputs."""
        return [text.strip() for text in texts]


@dataclass
class LoadedModelBundle:
    """Self-contained bundle of loaded model, tokenizer, adapter, and runtime metadata."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    adapter: BaseModelAdapter
    device: torch.device
    dtype: torch.dtype
    model_config: ModelConfig
    source_path: str
    is_lora: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
