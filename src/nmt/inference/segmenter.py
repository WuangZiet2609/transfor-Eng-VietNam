"""Paragraph-preserving English sentence splitter and token-budget document chunker."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase

# Common English abbreviations that should not trigger sentence splits
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No|Vol|Inc|Ltd|U\.S|U\.K)\.$",
    flags=re.IGNORECASE,
)
_SENTENCE_CANDIDATE_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")


@dataclass(slots=True)
class TextChunk:
    """Single translatable unit preserving parent document and paragraph layout."""

    doc_index: int
    paragraph_index: int
    chunk_index: int
    text: str
    is_blank: bool = False


class DocumentSegmenter:
    """Splits English inputs into paragraph-aware, token-safe chunks for lossless reassembly."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase | None = None,
        max_source_length: int = 256,
        safety_margin: int = 16,
    ) -> None:
        self.tokenizer = tokenizer
        self.token_budget = max(8, max_source_length - safety_margin)

    def _estimate_tokens(self, text: str) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        # Conservative word-to-subword estimate when no tokenizer is provided
        return max(1, int(len(text.split()) * 1.4))

    def split_sentences(self, paragraph: str) -> list[str]:
        """Split an English paragraph into sentences while protecting common abbreviations."""
        normalized = unicodedata.normalize("NFC", paragraph).strip()
        if not normalized:
            return []

        raw_segments = [m.group(0).strip() for m in _SENTENCE_CANDIDATE_RE.finditer(normalized)]
        sentences: list[str] = []
        buffer = ""

        for seg in raw_segments:
            if not seg:
                continue
            combined = f"{buffer} {seg}".strip() if buffer else seg
            if _ABBREV_RE.search(combined):
                buffer = combined
            else:
                sentences.append(combined)
                buffer = ""

        if buffer:
            sentences.append(buffer)

        return sentences

    def _subdivide_long_sentence(self, sentence: str) -> list[str]:
        """Recursively split an oversized sentence on clauses or words to fit token budget."""
        if self._estimate_tokens(sentence) <= self.token_budget:
            return [sentence]

        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
        if len(clauses) > 1:
            packed: list[str] = []
            current = ""
            for clause in clauses:
                candidate = f"{current} {clause}".strip() if current else clause
                if self._estimate_tokens(candidate) <= self.token_budget:
                    current = candidate
                else:
                    if current:
                        packed.append(current)
                    if self._estimate_tokens(clause) <= self.token_budget:
                        current = clause
                    else:
                        packed.extend(self._split_by_words(clause))
                        current = ""
            if current:
                packed.append(current)
            return packed

        return self._split_by_words(sentence)

    def _split_by_words(self, text: str) -> list[str]:
        words = text.split()
        if not words:
            return []
        chunks: list[str] = []
        current_words: list[str] = []
        for word in words:
            candidate = " ".join([*current_words, word])
            if current_words and self._estimate_tokens(candidate) > self.token_budget:
                chunks.append(" ".join(current_words))
                current_words = [word]
            else:
                current_words.append(word)
        if current_words:
            chunks.append(" ".join(current_words))
        return chunks

    def segment_document(self, text: str, doc_index: int = 0) -> list[TextChunk]:
        """Segment a single (possibly multi-paragraph) English document into TextChunks."""
        normalized = unicodedata.normalize("NFC", text or "").replace("\r\n", "\n").replace("\r", "\n")
        if not normalized.strip():
            return [TextChunk(doc_index=doc_index, paragraph_index=0, chunk_index=0, text="", is_blank=True)]

        paragraphs = normalized.split("\n")
        chunks: list[TextChunk] = []

        for p_idx, para in enumerate(paragraphs):
            if not para.strip():
                chunks.append(
                    TextChunk(
                        doc_index=doc_index,
                        paragraph_index=p_idx,
                        chunk_index=0,
                        text="",
                        is_blank=True,
                    )
                )
                continue

            sentences = self.split_sentences(para)
            # Pack consecutive short sentences up to token_budget to preserve local context
            packed_chunks: list[str] = []
            current = ""
            for sent in sentences:
                sub_pieces = self._subdivide_long_sentence(sent)
                for piece in sub_pieces:
                    candidate = f"{current} {piece}".strip() if current else piece
                    if current and self._estimate_tokens(candidate) <= self.token_budget:
                        current = candidate
                    elif not current:
                        current = piece
                    else:
                        packed_chunks.append(current)
                        current = piece
            if current:
                packed_chunks.append(current)

            for c_idx, chunk_text in enumerate(packed_chunks):
                chunks.append(
                    TextChunk(
                        doc_index=doc_index,
                        paragraph_index=p_idx,
                        chunk_index=c_idx,
                        text=chunk_text,
                        is_blank=False,
                    )
                )

        return chunks

    def segment_batch(self, texts: list[str]) -> list[TextChunk]:
        """Segment a batch of documents into a flat list of indexed TextChunks."""
        all_chunks: list[TextChunk] = []
        for idx, text in enumerate(texts):
            all_chunks.extend(self.segment_document(text, doc_index=idx))
        return all_chunks
