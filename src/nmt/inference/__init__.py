"""Inference engine: document segmentation, decoding presets, post-processing, and Translator."""

from nmt.inference.decoding import (
    DECODING_PRESETS,
    build_generation_kwargs,
    resolve_decoding_config,
)
from nmt.inference.postprocessor import VietnamesePostProcessor
from nmt.inference.segmenter import DocumentSegmenter, TextChunk
from nmt.inference.translator import TranslationResult, Translator

__all__ = [
    "DECODING_PRESETS",
    "DocumentSegmenter",
    "TextChunk",
    "TranslationResult",
    "Translator",
    "VietnamesePostProcessor",
    "build_generation_kwargs",
    "resolve_decoding_config",
]
