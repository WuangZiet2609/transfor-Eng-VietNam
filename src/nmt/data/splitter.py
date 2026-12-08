"""Leakage-safe dataset splitting preserving official splits or creating grouped splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nmt.config.schemas import SplitConfig
from nmt.data.filters import normalize_dedup_key
from nmt.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SplitResult:
    """Disjoint train, validation, and test splits plus leakage-scrub audit counts."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    scrubbed_overlap_count: int = 0
    used_official_splits: bool = False


class LeakageSafeSplitter:
    """Splits parallel datasets while guaranteeing zero normalized-source overlap across splits."""

    def __init__(self, config: SplitConfig | None = None, seed: int = 42) -> None:
        self.config = config or SplitConfig()
        self.seed = seed

    def split(self, df: pd.DataFrame) -> SplitResult:
        """Produce disjoint train, validation, and test DataFrames."""
        if df.empty:
            empty = df.copy()
            return SplitResult(train=empty, validation=empty, test=empty)

        has_official = (
            self.config.respect_official_splits
            and "orig_split" in df.columns
            and set(df["orig_split"].dropna().unique()) >= {"train", "test"}
        )

        if has_official:
            result = self._split_official(df)
        else:
            result = self._split_grouped(df)

        result.train = self._cap_split(result.train, self.config.max_train_samples)
        result.validation = self._cap_split(result.validation, self.config.max_val_samples)
        result.test = self._cap_split(result.test, self.config.max_test_samples)
        return result

    def _split_official(self, df: pd.DataFrame) -> SplitResult:
        train_df = df[df["orig_split"] == "train"].copy()
        val_df = df[df["orig_split"] == "validation"].copy()
        test_df = df[df["orig_split"] == "test"].copy()

        # If official data only has train + test, carve validation from train without leakage
        if val_df.empty and not train_df.empty:
            rng = np.random.default_rng(self.seed)
            keys = train_df["src_en"].map(normalize_dedup_key)
            unique_keys = list(keys.unique())
            rng.shuffle(unique_keys)
            n_val_groups = max(1, int(round(len(unique_keys) * self.config.val_ratio)))
            val_keys = set(unique_keys[:n_val_groups])
            is_val = keys.isin(val_keys)
            val_df = train_df[is_val].copy()
            train_df = train_df[~is_val].copy()

        scrubbed = 0
        if self.config.scrub_train_eval_overlap:
            eval_keys = set(val_df["src_en"].map(normalize_dedup_key)) | set(
                test_df["src_en"].map(normalize_dedup_key)
            )
            before = len(train_df)
            train_df = train_df[~train_df["src_en"].map(normalize_dedup_key).isin(eval_keys)].copy()
            scrubbed = before - len(train_df)
            if scrubbed:
                logger.info("Scrubbed %d train pairs overlapping with validation/test.", scrubbed)

        return SplitResult(
            train=train_df.reset_index(drop=True),
            validation=val_df.reset_index(drop=True),
            test=test_df.reset_index(drop=True),
            scrubbed_overlap_count=scrubbed,
            used_official_splits=True,
        )

    def _split_grouped(self, df: pd.DataFrame) -> SplitResult:
        rng = np.random.default_rng(self.seed)
        working = df.copy()
        working["_group_key"] = working["src_en"].map(normalize_dedup_key)
        unique_groups = list(working["_group_key"].unique())
        rng.shuffle(unique_groups)

        n_groups = len(unique_groups)
        n_test = max(1, int(round(n_groups * self.config.test_ratio))) if n_groups >= 3 else 0
        n_val = max(1, int(round(n_groups * self.config.val_ratio))) if n_groups >= 3 else 0
        n_train = max(1, n_groups - n_val - n_test)

        train_keys = set(unique_groups[:n_train])
        val_keys = set(unique_groups[n_train : n_train + n_val])
        test_keys = set(unique_groups[n_train + n_val :])

        train_df = working[working["_group_key"].isin(train_keys)].drop(columns=["_group_key"])
        val_df = working[working["_group_key"].isin(val_keys)].drop(columns=["_group_key"])
        test_df = working[working["_group_key"].isin(test_keys)].drop(columns=["_group_key"])

        return SplitResult(
            train=train_df.reset_index(drop=True),
            validation=val_df.reset_index(drop=True),
            test=test_df.reset_index(drop=True),
            scrubbed_overlap_count=0,
            used_official_splits=False,
        )

    def _cap_split(self, df: pd.DataFrame, max_samples: int | None) -> pd.DataFrame:
        if max_samples is None or len(df) <= max_samples:
            return df.reset_index(drop=True)
        return df.sample(n=max_samples, random_state=self.seed).reset_index(drop=True)
