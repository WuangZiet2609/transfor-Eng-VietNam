"""Unit tests for En-Vi text cleaning, Vietnamese tone normalization, filtering, and leakage-safe splits."""

from __future__ import annotations

import unicodedata

import pandas as pd

from nmt.config.schemas import CleaningConfig, FilterConfig, SplitConfig
from nmt.data.cleaners import EnViCleaner, normalize_vietnamese_tone
from nmt.data.filters import PairFilter, normalize_dedup_key
from nmt.data.splitter import LeakageSafeSplitter


def test_unicode_nfc_and_html_cleaning() -> None:
    cleaner = EnViCleaner(CleaningConfig(unicode_form="NFC", normalize_vi_tone=True))
    nfd_vi = unicodedata.normalize("NFD", "Tiếng Việt &amp; <b>công nghệ</b>\u200b")
    src, tgt = cleaner.clean_pair("Hello &quot;world&quot;  !", nfd_vi)

    assert src == 'Hello "world" !'
    assert unicodedata.is_normalized("NFC", tgt)
    assert tgt == "Tiếng Việt & công nghệ"


def test_vietnamese_tone_normalization_skips_qu_initial() -> None:
    assert normalize_vietnamese_tone("Hòa bình và thủy điện ở quả núi.", style="new") == (
        "Hoà bình và thuỷ điện ở quả núi."
    )
    assert normalize_vietnamese_tone("Hoà bình và thuỷ điện ở quả núi.", style="old") == (
        "Hòa bình và thủy điện ở quả núi."
    )


def test_pair_filter_drops_noise_and_enforces_envi_asymmetric_ratios() -> None:
    df = pd.DataFrame(
        [
            # Valid pair with natural Vietnamese syllable expansion (VI > EN words)
            {"src_en": "Artificial intelligence helps society.", "tgt_vi": "Trí tuệ nhân tạo giúp ích cho xã hội."},
            # Exact duplicate of row 0
            {"src_en": "Artificial intelligence helps society.", "tgt_vi": "Trí tuệ nhân tạo giúp ích cho xã hội."},
            # Untranslated English copy
            {"src_en": "This sentence was never translated.", "tgt_vi": "This sentence was never translated."},
            # Empty target
            {"src_en": "Valid English sentence.", "tgt_vi": ""},
            # Extreme ratio outlier (1 EN word vs 12 VI words)
            {"src_en": "Hello", "tgt_vi": "một hai ba bốn năm sáu bảy tám chín mười mười một"},
            # High symbol noise (distinct from source so it tests symbol ratio directly)
            {"src_en": "1234567890 !!! ### %%%", "tgt_vi": "0987654321 @@@ $$$ ^^^"},
        ]
    )
    pair_filter = PairFilter(FilterConfig(min_src_words=1, min_tgt_words=1))
    cleaned, stats = pair_filter.filter_dataframe(df)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["src_en"] == "Artificial intelligence helps society."
    assert stats.dropped_by_reason["duplicate_pair"] == 1
    assert stats.dropped_by_reason["identical_copy"] == 1
    assert stats.dropped_by_reason["empty_text"] == 1
    assert stats.dropped_by_reason["word_ratio_outlier"] == 1
    assert stats.dropped_by_reason["high_symbol_noise"] == 1


def test_leakage_safe_splitter_scrubs_official_overlap() -> None:
    df = pd.DataFrame(
        [
            {"src_en": "Shared sentence between train and test.", "tgt_vi": "Câu trùng lặp.", "orig_split": "train"},
            {"src_en": "Unique train sentence one.", "tgt_vi": "Câu huấn luyện một.", "orig_split": "train"},
            {"src_en": "Unique train sentence two.", "tgt_vi": "Câu huấn luyện hai.", "orig_split": "train"},
            {"src_en": "Validation sentence one.", "tgt_vi": "Câu kiểm định một.", "orig_split": "validation"},
            {"src_en": "Shared sentence between train and test!", "tgt_vi": "Câu trùng lặp!", "orig_split": "test"},
        ]
    )
    splitter = LeakageSafeSplitter(SplitConfig(respect_official_splits=True, scrub_train_eval_overlap=True))
    res = splitter.split(df)

    assert res.used_official_splits is True
    assert res.scrubbed_overlap_count == 1
    train_keys = set(res.train["src_en"].map(normalize_dedup_key))
    test_keys = set(res.test["src_en"].map(normalize_dedup_key))
    assert train_keys.isdisjoint(test_keys)
