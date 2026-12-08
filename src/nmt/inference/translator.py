"""Core Translator engine supporting single, length-sorted micro-batched, and file translation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from nmt.config.schemas import DecodingConfig
from nmt.inference.decoding import build_generation_kwargs, resolve_decoding_config
from nmt.inference.postprocessor import VietnamesePostProcessor
from nmt.inference.segmenter import DocumentSegmenter
from nmt.models.base import LoadedModelBundle


@dataclass(slots=True)
class TranslationResult:
    """Structured translation output with latency and token telemetry."""

    source_text: str
    translated_text: str
    model_id: str
    checkpoint_source: str
    latency_ms: float
    num_source_tokens: int
    num_target_tokens: int
    num_chunks: int
    decoding_config: dict[str, Any] = field(default_factory=dict)


class Translator:
    """Stateless-friendly En->Vi translation engine built atop `LoadedModelBundle`."""

    def __init__(
        self,
        bundle: LoadedModelBundle,
        default_decoding: DecodingConfig | None = None,
    ) -> None:
        self.bundle = bundle
        self.default_decoding = default_decoding or bundle.model_config.decoding
        self.segmenter = DocumentSegmenter(
            tokenizer=bundle.tokenizer,
            max_source_length=bundle.model_config.max_source_length,
        )
        self.postprocessor = VietnamesePostProcessor(adapter=bundle.adapter)

    def translate(
        self,
        text: str,
        decoding_overrides: dict[str, Any] | None = None,
    ) -> TranslationResult:
        """Translate a single English text or multi-paragraph document into Vietnamese."""
        return self.translate_batch([text], decoding_overrides=decoding_overrides)[0]

    def translate_batch(
        self,
        texts: list[str],
        decoding_overrides: dict[str, Any] | None = None,
    ) -> list[TranslationResult]:
        """Translate a batch of English texts with length-sorted micro-batching."""
        if not texts:
            return []

        start_time = time.perf_counter()
        decoding = resolve_decoding_config(self.default_decoding, decoding_overrides)
        chunks = self.segmenter.segment_batch(texts)

        active_positions = [pos for pos, ch in enumerate(chunks) if not ch.is_blank]
        translated_by_pos: dict[int, str] = {}
        src_tokens_by_doc: dict[int, int] = {i: 0 for i in range(len(texts))}
        tgt_tokens_by_doc: dict[int, int] = {i: 0 for i in range(len(texts))}
        chunks_by_doc: dict[int, int] = {i: 0 for i in range(len(texts))}

        for ch in chunks:
            if not ch.is_blank:
                chunks_by_doc[ch.doc_index] += 1

        if active_positions:
            # Sort active chunks by approximate length to minimize padding waste per micro-batch
            sorted_positions = sorted(active_positions, key=lambda pos: len(chunks[pos].text))
            gen_kwargs = build_generation_kwargs(
                decoding=decoding,
                tokenizer=self.bundle.tokenizer,
                adapter=self.bundle.adapter,
            )

            batch_size = decoding.batch_size
            self.bundle.model.eval()
            with torch.inference_mode():
                for start in range(0, len(sorted_positions), batch_size):
                    batch_positions = sorted_positions[start : start + batch_size]
                    raw_inputs = [chunks[pos].text for pos in batch_positions]
                    formatted_inputs = self.bundle.adapter.format_source(raw_inputs)

                    encoded = self.bundle.tokenizer(
                        formatted_inputs,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=self.bundle.model_config.max_source_length,
                    )
                    attn_mask = encoded.get("attention_mask")
                    input_lengths = (
                        attn_mask.sum(dim=1).tolist()
                        if attn_mask is not None
                        else [encoded["input_ids"].shape[1]] * len(batch_positions)
                    )

                    encoded = {k: v.to(self.bundle.device) for k, v in encoded.items()}
                    generated_ids = self.bundle.model.generate(**encoded, **gen_kwargs)
                    decoded_texts = self.bundle.tokenizer.batch_decode(
                        generated_ids,
                        skip_special_tokens=True,
                    )

                    pad_id = self.bundle.tokenizer.pad_token_id
                    for idx, pos in enumerate(batch_positions):
                        doc_idx = chunks[pos].doc_index
                        src_tokens_by_doc[doc_idx] += int(input_lengths[idx])
                        seq_ids = generated_ids[idx]
                        if pad_id is not None:
                            tgt_len = int((seq_ids != pad_id).sum().item())
                        else:
                            tgt_len = int(seq_ids.shape[0])
                        tgt_tokens_by_doc[doc_idx] += tgt_len
                        translated_by_pos[pos] = decoded_texts[idx]

        reassembled = self.postprocessor.reassemble(chunks, translated_by_pos, num_docs=len(texts))
        total_ms = (time.perf_counter() - start_time) * 1000.0
        per_doc_ms = round(total_ms / max(len(texts), 1), 3)
        decoding_dict = decoding.model_dump(mode="json")

        return [
            TranslationResult(
                source_text=src,
                translated_text=vi_text,
                model_id=self.bundle.model_config.short_name,
                checkpoint_source=self.bundle.source_path,
                latency_ms=per_doc_ms,
                num_source_tokens=src_tokens_by_doc[i],
                num_target_tokens=tgt_tokens_by_doc[i],
                num_chunks=chunks_by_doc[i],
                decoding_config=decoding_dict,
            )
            for i, (src, vi_text) in enumerate(zip(texts, reassembled, strict=True))
        ]

    def translate_file(
        self,
        input_path: Path | str,
        output_path: Path | str,
        src_column: str = "src_en",
        tgt_column: str = "translated_vi",
        decoding_overrides: dict[str, Any] | None = None,
    ) -> Path:
        """Translate a `.txt` (line-by-line) or `.csv` file and write translated output."""
        in_file = Path(input_path)
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        suffix = in_file.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(in_file)
            if src_column not in df.columns:
                raise ValueError(f"Column '{src_column}' not found in {in_file}. Available: {list(df.columns)}")
            results = self.translate_batch(
                df[src_column].fillna("").astype(str).tolist(),
                decoding_overrides=decoding_overrides,
            )
            df[tgt_column] = [r.translated_text for r in results]
            df.to_csv(out_file, index=False, encoding="utf-8")
            return out_file

        lines = in_file.read_text(encoding="utf-8").splitlines()
        results = self.translate_batch(lines, decoding_overrides=decoding_overrides)
        out_file.write_text("\n".join(r.translated_text for r in results) + "\n", encoding="utf-8")
        return out_file
