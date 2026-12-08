"""Quality filtering and deduplication tailored to English-Vietnamese parallel corpora."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from nmt.config.schemas import FilterConfig
from nmt.utils.logging import get_logger

logger = get_logger(__name__)

_ALNUM_SPACE_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_dedup_key(text: str) -> str:
    """Create a case- and punctuation-insensitive key for duplicate & leakage detection."""
    stripped = _ALNUM_SPACE_RE.sub(" ", text.lower())
    return " ".join(stripped.split())


def _non_alpha_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 1.0
    non_alpha = sum(1 for c in chars if not c.isalpha())
    return non_alpha / len(chars)


@dataclass
class FilterStats:
    """Audit trail capturing exact row counts retained and dropped per rule."""

    input_rows: int = 0
    output_rows: int = 0
    dropped_by_reason: dict[str, int] = field(default_factory=dict)

    def record_drop(self, reason: str, count: int = 1) -> None:
        self.dropped_by_reason[reason] = self.dropped_by_reason.get(reason, 0) + count

    def to_dict(self) -> dict[str, Any]:
        total_dropped = self.input_rows - self.output_rows
        retention = round(100.0 * self.output_rows / self.input_rows, 2) if self.input_rows else 0.0
        return {
            "input_rows": self.input_rows,
            "output_rows": self.output_rows,
            "total_dropped": total_dropped,
            "retention_percent": retention,
            "dropped_by_reason": dict(sorted(self.dropped_by_reason.items())),
        }


class PairFilter:
    """Applies length, En-Vi asymmetric ratio, noise, copy, langid, and dedup filters."""

    def __init__(self, config: FilterConfig | None = None) -> None:
        self.config = config or FilterConfig()
        self._langid = None
        if self.config.enable_langid:
            try:
                import langid

                langid.set_languages(["en", "vi"])
                self._langid = langid
            except ImportError as exc:
                raise ImportError(
                    "enable_langid=True requires optional dependency `langid`. "
                    "Install with: pip install langid"
                ) from exc

    def _check_row(self, src_en: str, tgt_vi: str) -> str | None:
        if not src_en or not tgt_vi:
            return "empty_text"

        src_words = src_en.split()
        tgt_words = tgt_vi.split()
        n_src = len(src_words)
        n_tgt = len(tgt_words)

        if n_src < self.config.min_src_words or n_tgt < self.config.min_tgt_words:
            return "too_short"
        if n_src > self.config.max_src_words or n_tgt > self.config.max_tgt_words:
            return "too_long"

        word_ratio = n_tgt / max(n_src, 1)
        if not (self.config.min_vi_en_word_ratio <= word_ratio <= self.config.max_vi_en_word_ratio):
            return "word_ratio_outlier"

        char_ratio = len(tgt_vi) / max(len(src_en), 1)
        if not (self.config.min_vi_en_char_ratio <= char_ratio <= self.config.max_vi_en_char_ratio):
            return "char_ratio_outlier"

        if self.config.drop_identical_src_tgt and len(src_en) >= self.config.identical_min_chars:
            if normalize_dedup_key(src_en) == normalize_dedup_key(tgt_vi):
                return "identical_copy"

        if (
            _non_alpha_ratio(src_en) > self.config.max_non_alpha_ratio
            or _non_alpha_ratio(tgt_vi) > self.config.max_non_alpha_ratio
        ):
            return "high_symbol_noise"

        if self._langid is not None and len(src_en) >= 15 and len(tgt_vi) >= 15:
            src_lang, _ = self._langid.classify(src_en)
            tgt_lang, _ = self._langid.classify(tgt_vi)
            if src_lang != "en" or tgt_lang != "vi":
                return "langid_mismatch"

        return None

    def filter_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, FilterStats]:
        """Filter and deduplicate a canonical DataFrame, returning (filtered_df, stats)."""
        stats = FilterStats(input_rows=len(df))
        if df.empty:
            return df.copy(), stats

        keep_mask: list[bool] = []
        for src_en, tgt_vi in zip(df["src_en"], df["tgt_vi"], strict=True):
            reason = self._check_row(str(src_en), str(tgt_vi))
            if reason is not None:
                stats.record_drop(reason)
                keep_mask.append(False)
            else:
                keep_mask.append(True)

        filtered = df.loc[keep_mask].copy()

        if self.config.deduplicate_exact and not filtered.empty:
            before = len(filtered)
            filtered["_src_key"] = filtered["src_en"].map(normalize_dedup_key)
            filtered["_tgt_key"] = filtered["tgt_vi"].map(normalize_dedup_key)
            filtered = filtered.drop_duplicates(subset=["_src_key", "_tgt_key"], keep="first")
            dropped = before - len(filtered)
            if dropped:
                stats.record_drop("duplicate_pair", dropped)

        if self.config.deduplicate_conflicting_src and not filtered.empty:
            before = len(filtered)
            if "_src_key" not in filtered.columns:
                filtered["_src_key"] = filtered["src_en"].map(normalize_dedup_key)
            # Keep first occurrence per normalized source within the same split
            subset_cols = ["_src_key", "orig_split"] if "orig_split" in filtered.columns else ["_src_key"]
            filtered = filtered.drop_duplicates(subset=subset_cols, keep="first")
            dropped = before - len(filtered)
            if dropped:
                stats.record_drop("duplicate_source", dropped)

        for helper_col in ("_src_key", "_tgt_key"):
            if helper_col in filtered.columns:
                filtered = filtered.drop(columns=[helper_col])

        filtered = filtered.reset_index(drop=True)
        stats.output_rows = len(filtered)
        logger.info(
            "Filtered corpus: %d -> %d pairs (%.2f%% retained)",
            stats.input_rows,
            stats.output_rows,
            stats.to_dict()["retention_percent"],
        )
        return filtered, stats
