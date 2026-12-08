"""Concrete En-Vi model adapters for EnViT5, MarianMT, NLLB-200, VinAI-Translate, and generic Seq2Seq."""

from __future__ import annotations

import re
from typing import Any

from transformers import PreTrainedTokenizerBase

from nmt.config.schemas import DecodingConfig, ModelConfig
from nmt.models.base import BaseModelAdapter


class GenericSeq2SeqAdapter(BaseModelAdapter):
    """Fallback adapter using optional configurable source/target prefixes."""

    name = "generic"

    def format_source(self, texts: list[str]) -> list[str]:
        prefix = self.model_config.src_prefix or ""
        return [f"{prefix}{t}" if prefix and not t.startswith(prefix) else t for t in texts]

    def format_target(self, texts: list[str]) -> list[str]:
        prefix = self.model_config.tgt_prefix or ""
        return [f"{prefix}{t}" if prefix and not t.startswith(prefix) else t for t in texts]

    def clean_decoded_output(self, texts: list[str]) -> list[str]:
        prefix = (self.model_config.tgt_prefix or "").strip()
        cleaned: list[str] = []
        for text in texts:
            out = text.strip()
            if prefix and out.lower().startswith(prefix.lower()):
                out = out[len(prefix) :].lstrip()
            cleaned.append(out)
        return cleaned


class EnViT5Adapter(BaseModelAdapter):
    """Adapter for `VietAI/envit5-translation` (`en: ` source prefix, `vi: ` target prefix)."""

    name = "envit5"
    _VI_PREFIX_RE = re.compile(r"^\s*(?:vi|en)\s*:\s*", flags=re.IGNORECASE)

    def format_source(self, texts: list[str]) -> list[str]:
        prefix = self.model_config.src_prefix or "en: "
        return [t if t.lower().startswith(prefix.lower()) else f"{prefix}{t}" for t in texts]

    def format_target(self, texts: list[str]) -> list[str]:
        prefix = self.model_config.tgt_prefix or "vi: "
        return [t if t.lower().startswith(prefix.lower()) else f"{prefix}{t}" for t in texts]

    def clean_decoded_output(self, texts: list[str]) -> list[str]:
        return [self._VI_PREFIX_RE.sub("", text).strip() for text in texts]


class MarianMTAdapter(BaseModelAdapter):
    """MarianMT adapter using an optional target language label on the source text."""

    name = "marian"

    def format_source(self, texts: list[str]) -> list[str]:
        prefix = self.model_config.src_prefix
        return [f"{prefix}{text}" if prefix and not text.startswith(prefix) else text for text in texts]

    def format_target(self, texts: list[str]) -> list[str]:
        return list(texts)


class NLLBAdapter(BaseModelAdapter):
    """Adapter for `facebook/nllb-200-*` using FLORES-200 language tags (`eng_Latn` -> `vie_Latn`)."""

    name = "nllb"

    def format_source(self, texts: list[str]) -> list[str]:
        return list(texts)

    def format_target(self, texts: list[str]) -> list[str]:
        return list(texts)

    def configure_tokenizer(self, tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
        src_lang = self.model_config.src_lang or "eng_Latn"
        tgt_lang = self.model_config.tgt_lang or "vie_Latn"
        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = src_lang
        if hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = tgt_lang
        return tokenizer

    def get_generation_kwargs(
        self,
        tokenizer: PreTrainedTokenizerBase,
        decoding: DecodingConfig,
    ) -> dict[str, Any]:
        tgt_lang = self.model_config.tgt_lang or "vie_Latn"
        bos_id: int | None = None
        if hasattr(tokenizer, "lang_code_to_id") and tgt_lang in getattr(
            tokenizer, "lang_code_to_id", {}
        ):
            bos_id = tokenizer.lang_code_to_id[tgt_lang]
        else:
            converted = tokenizer.convert_tokens_to_ids(tgt_lang)
            if isinstance(converted, int) and converted != tokenizer.unk_token_id:
                bos_id = converted
        return {"forced_bos_token_id": bos_id} if bos_id is not None else {}


class VinAITranslateAdapter(BaseModelAdapter):
    """Adapter for `vinai/vinai-translate-en2vi-v2` (mBART-based with `en_XX` / `vi_VN`)."""

    name = "vinai"

    def format_source(self, texts: list[str]) -> list[str]:
        return list(texts)

    def format_target(self, texts: list[str]) -> list[str]:
        return list(texts)

    def configure_tokenizer(self, tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
        src_lang = self.model_config.src_lang or "en_XX"
        tgt_lang = self.model_config.tgt_lang or "vi_VN"
        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = src_lang
        if hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = tgt_lang
        return tokenizer

    def get_generation_kwargs(
        self,
        tokenizer: PreTrainedTokenizerBase,
        decoding: DecodingConfig,
    ) -> dict[str, Any]:
        tgt_lang = self.model_config.tgt_lang or "vi_VN"
        if hasattr(tokenizer, "lang_code_to_id") and tgt_lang in getattr(
            tokenizer, "lang_code_to_id", {}
        ):
            return {"decoder_start_token_id": tokenizer.lang_code_to_id[tgt_lang]}
        converted = tokenizer.convert_tokens_to_ids(tgt_lang)
        if isinstance(converted, int) and converted != tokenizer.unk_token_id:
            return {"decoder_start_token_id": converted}
        return {}


ADAPTER_REGISTRY: dict[str, type[BaseModelAdapter]] = {
    "envit5": EnViT5Adapter,
    "marian": MarianMTAdapter,
    "nllb": NLLBAdapter,
    "vinai": VinAITranslateAdapter,
    "generic": GenericSeq2SeqAdapter,
}


def get_adapter(model_config: ModelConfig) -> BaseModelAdapter:
    """Instantiate the registered adapter matching `model_config.adapter`."""
    adapter_cls = ADAPTER_REGISTRY.get(model_config.adapter)
    if adapter_cls is None:
        supported = ", ".join(sorted(ADAPTER_REGISTRY))
        raise ValueError(
            f"Unsupported model adapter '{model_config.adapter}'. Supported: {supported}"
        )
    return adapter_cls(model_config)
