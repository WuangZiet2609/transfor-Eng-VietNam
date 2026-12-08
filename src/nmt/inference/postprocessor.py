"""Vietnamese translation post-processing, typography cleanup, and paragraph reassembly."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from nmt.inference.segmenter import TextChunk
from nmt.models.base import BaseModelAdapter

_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?%])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[{«“])\s+")
_SPACE_BEFORE_CLOSE_RE = re.compile(r"\s+([)\]}»”])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


class VietnamesePostProcessor:
    """Cleans decoded Vietnamese chunks and reconstructs original paragraph structure."""

    def __init__(self, adapter: BaseModelAdapter | None = None) -> None:
        self.adapter = adapter

    def clean_chunk(self, text: str) -> str:
        """Apply adapter cleanup, Unicode NFC normalization, and punctuation spacing repair."""
        out = text
        if self.adapter is not None:
            out = self.adapter.clean_decoded_output([out])[0]
        out = unicodedata.normalize("NFC", out)
        out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
        out = _SPACE_AFTER_OPEN_RE.sub(r"\1", out)
        out = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", out)
        out = _MULTI_SPACE_RE.sub(" ", out)
        return out.strip()

    def reassemble(
        self,
        chunks: list[TextChunk],
        translated_by_chunk_pos: dict[int, str],
        num_docs: int,
    ) -> list[str]:
        """Reconstruct per-document Vietnamese strings preserving newline paragraph breaks."""
        docs_map: dict[int, dict[int, list[tuple[int, str]]]] = defaultdict(lambda: defaultdict(list))

        for pos, chunk in enumerate(chunks):
            if chunk.is_blank:
                docs_map[chunk.doc_index][chunk.paragraph_index].append((chunk.chunk_index, ""))
            else:
                cleaned = self.clean_chunk(translated_by_chunk_pos.get(pos, ""))
                docs_map[chunk.doc_index][chunk.paragraph_index].append((chunk.chunk_index, cleaned))

        results: list[str] = []
        for doc_idx in range(num_docs):
            para_map = docs_map.get(doc_idx, {})
            if not para_map:
                results.append("")
                continue

            paragraphs: list[str] = []
            for p_idx in sorted(para_map):
                ordered_parts = [text for _, text in sorted(para_map[p_idx], key=lambda x: x[0])]
                joined = " ".join(part for part in ordered_parts if part).strip()
                paragraphs.append(joined)
            results.append("\n".join(paragraphs))

        return results
