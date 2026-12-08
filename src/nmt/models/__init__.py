"""Model adapters, LoRA/PEFT utilities, and unified Seq2Seq ModelFactory."""

from nmt.models.adapters import (
    ADAPTER_REGISTRY,
    EnViT5Adapter,
    GenericSeq2SeqAdapter,
    MarianMTAdapter,
    NLLBAdapter,
    VinAITranslateAdapter,
    get_adapter,
)
from nmt.models.base import BaseModelAdapter, LoadedModelBundle
from nmt.models.factory import ModelFactory
from nmt.models.peft_utils import (
    apply_lora,
    count_parameters,
    is_lora_checkpoint,
    load_lora_model,
)

__all__ = [
    "ADAPTER_REGISTRY",
    "BaseModelAdapter",
    "EnViT5Adapter",
    "GenericSeq2SeqAdapter",
    "LoadedModelBundle",
    "MarianMTAdapter",
    "ModelFactory",
    "NLLBAdapter",
    "VinAITranslateAdapter",
    "apply_lora",
    "count_parameters",
    "get_adapter",
    "is_lora_checkpoint",
    "load_lora_model",
]
