"""Unit tests for En-Vi model adapters (EnViT5, MarianMT, NLLB-200, VinAI-Translate)."""

from __future__ import annotations

from types import SimpleNamespace

from nmt.config.schemas import DecodingConfig, ModelConfig
from nmt.models.adapters import get_adapter


def test_envit5_adapter_prefixes_and_cleanup() -> None:
    cfg = ModelConfig(adapter="envit5", src_prefix="en: ", tgt_prefix="vi: ")
    adapter = get_adapter(cfg)

    assert adapter.format_source(["Hello", "en: Already prefixed"]) == ["en: Hello", "en: Already prefixed"]
    assert adapter.format_target(["Xin chào"]) == ["vi: Xin chào"]
    assert adapter.clean_decoded_output(["vi: Xin chào thế giới", "  VI: Chào bạn  "]) == [
        "Xin chào thế giới",
        "Chào bạn",
    ]


def test_marian_adapter_passthrough() -> None:
    cfg = ModelConfig(adapter="marian", src_prefix="", tgt_prefix="")
    adapter = get_adapter(cfg)
    assert adapter.format_source(["Hello world"]) == ["Hello world"]
    assert adapter.format_target(["Xin chào thế giới"]) == ["Xin chào thế giới"]


def test_marian_adapter_adds_configured_language_label_to_source() -> None:
    adapter = get_adapter(ModelConfig(adapter="marian", src_prefix=">>vie<< "))
    assert adapter.format_source(["Hello", ">>vie<< Welcome"]) == [">>vie<< Hello", ">>vie<< Welcome"]
    assert adapter.format_target(["Xin chào"]) == ["Xin chào"]


def test_nllb_adapter_configures_lang_codes_and_bos() -> None:
    cfg = ModelConfig(adapter="nllb", src_lang="eng_Latn", tgt_lang="vie_Latn")
    adapter = get_adapter(cfg)
    fake_tok = SimpleNamespace(
        src_lang=None,
        tgt_lang=None,
        lang_code_to_id={"eng_Latn": 100, "vie_Latn": 200},
        unk_token_id=3,
        convert_tokens_to_ids=lambda tok: 200 if tok == "vie_Latn" else 3,
    )
    adapter.configure_tokenizer(fake_tok)
    assert fake_tok.src_lang == "eng_Latn"
    assert fake_tok.tgt_lang == "vie_Latn"
    kwargs = adapter.get_generation_kwargs(fake_tok, DecodingConfig())
    assert kwargs == {"forced_bos_token_id": 200}


def test_vinai_adapter_sets_decoder_start_token() -> None:
    cfg = ModelConfig(adapter="vinai", src_lang="en_XX", tgt_lang="vi_VN")
    adapter = get_adapter(cfg)
    fake_tok = SimpleNamespace(
        src_lang=None,
        tgt_lang=None,
        lang_code_to_id={"en_XX": 10, "vi_VN": 20},
        unk_token_id=3,
        convert_tokens_to_ids=lambda tok: 20 if tok == "vi_VN" else 3,
    )
    adapter.configure_tokenizer(fake_tok)
    assert fake_tok.src_lang == "en_XX"
    assert fake_tok.tgt_lang == "vi_VN"
    assert adapter.get_generation_kwargs(fake_tok, DecodingConfig()) == {"decoder_start_token_id": 20}
