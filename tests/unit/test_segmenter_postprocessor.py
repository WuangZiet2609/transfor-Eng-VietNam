"""Unit tests for paragraph-preserving DocumentSegmenter and VietnamesePostProcessor."""

from __future__ import annotations

import unicodedata

from nmt.config.schemas import ModelConfig
from nmt.inference.postprocessor import VietnamesePostProcessor
from nmt.inference.segmenter import DocumentSegmenter
from nmt.models.adapters import get_adapter


def test_segmenter_preserves_abbreviations_and_paragraphs() -> None:
    segmenter = DocumentSegmenter(tokenizer=None, max_source_length=64, safety_margin=8)
    doc = "Dr. Smith went to Hanoi. He liked the food!\n\nSecond paragraph has one sentence."
    chunks = segmenter.segment_document(doc, doc_index=0)

    non_blank = [c for c in chunks if not c.is_blank]
    blank = [c for c in chunks if c.is_blank]

    assert len(blank) == 1
    assert any("Dr. Smith went to Hanoi." in c.text for c in non_blank)
    assert non_blank[-1].paragraph_index == 2


def test_segmenter_splits_overlong_sentence_within_budget() -> None:
    segmenter = DocumentSegmenter(tokenizer=None, max_source_length=24, safety_margin=8)
    long_text = " ".join(f"word{i}" for i in range(40))
    chunks = segmenter.segment_document(long_text, doc_index=0)
    assert len(chunks) > 2
    reconstructed = " ".join(c.text for c in chunks)
    assert reconstructed == long_text


def test_postprocessor_cleans_vietnamese_punctuation_and_reassembles() -> None:
    adapter = get_adapter(ModelConfig(adapter="envit5"))
    post = VietnamesePostProcessor(adapter=adapter)
    segmenter = DocumentSegmenter(tokenizer=None, max_source_length=32, safety_margin=8)
    chunks = segmenter.segment_document("Hello world.\n\nGoodbye world.", doc_index=0)

    nfd_chunk = unicodedata.normalize("NFD", "vi: Xin chào , ( thế giới ) !")
    translated = {0: nfd_chunk, 2: "vi: Tạm biệt ."}
    out = post.reassemble(chunks, translated, num_docs=1)

    assert len(out) == 1
    assert unicodedata.is_normalized("NFC", out[0])
    assert out[0] == "Xin chào, (thế giới)!\n\nTạm biệt."
