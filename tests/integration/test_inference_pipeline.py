"""Integration tests for Translator single, batch, multi-paragraph, and file translation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nmt.inference.translator import Translator
from nmt.models.base import LoadedModelBundle


def test_translator_single_batch_and_paragraphs(tiny_model_bundle: LoadedModelBundle) -> None:
    translator = Translator(bundle=tiny_model_bundle)

    single = translator.translate("Hello world, how are you today?", decoding_overrides={"num_beams": 1, "max_new_tokens": 12})
    assert isinstance(single.translated_text, str)
    assert single.num_source_tokens > 0
    assert single.num_target_tokens > 0
    assert single.latency_ms >= 0.0

    # Batch with mixed lengths + blank string should preserve exact order
    batch_inputs = [
        "Machine translation helps people communicate.",
        "   ",
        "First paragraph.\n\nSecond paragraph.",
    ]
    batch_res = translator.translate_batch(batch_inputs, decoding_overrides={"num_beams": 1, "max_new_tokens": 10})
    assert len(batch_res) == 3
    assert batch_res[1].translated_text == ""
    assert "\n\n" in batch_res[2].translated_text


def test_translator_file_txt_and_csv(tiny_model_bundle: LoadedModelBundle, tmp_path: Path) -> None:
    translator = Translator(bundle=tiny_model_bundle)

    in_txt = tmp_path / "input.txt"
    in_txt.write_text("Hello world.\nGood morning.\n", encoding="utf-8")
    out_txt = tmp_path / "output.txt"
    translator.translate_file(in_txt, out_txt, decoding_overrides={"num_beams": 1, "max_new_tokens": 8})
    assert out_txt.exists()
    assert len(out_txt.read_text(encoding="utf-8").splitlines()) == 2

    in_csv = tmp_path / "input.csv"
    pd.DataFrame({"src_en": ["Hello world.", "Thank you."]}).to_csv(in_csv, index=False)
    out_csv = tmp_path / "output.csv"
    translator.translate_file(in_csv, out_csv, decoding_overrides={"num_beams": 1, "max_new_tokens": 8})
    out_df = pd.read_csv(out_csv)
    assert "translated_vi" in out_df.columns
    assert len(out_df) == 2
