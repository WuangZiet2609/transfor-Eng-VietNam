"""End-to-end dataset engineering orchestrator emitting Parquet splits and data_manifest.json."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from nmt.config.schemas import AppConfig
from nmt.data.cleaners import EnViCleaner
from nmt.data.filters import PairFilter
from nmt.data.loaders import load_raw_corpus
from nmt.data.splitter import LeakageSafeSplitter
from nmt.utils.io import atomic_write_json, ensure_dir, sha256_file
from nmt.utils.logging import get_logger

logger = get_logger(__name__)


def _length_percentiles(series: pd.Series) -> dict[str, float]:
    if series.empty:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    lengths = series.astype(str).map(lambda s: len(s.split())).to_numpy(dtype=np.float64)
    return {
        "mean": round(float(np.mean(lengths)), 2),
        "p50": round(float(np.percentile(lengths, 50)), 2),
        "p95": round(float(np.percentile(lengths, 95)), 2),
        "p99": round(float(np.percentile(lengths, 99)), 2),
        "max": round(float(np.max(lengths)), 2),
    }


class DatasetPipeline:
    """Chains ingestion -> cleaning -> filtering -> leakage-safe splitting -> manifest emission."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cleaner = EnViCleaner(config.data.cleaning)
        self.pair_filter = PairFilter(config.data.filtering)
        self.splitter = LeakageSafeSplitter(config.data.splitting, seed=config.seed)

    def run(self, raw_df: pd.DataFrame | None = None) -> dict[str, Any]:
        """Execute full data processing pipeline and persist Parquet splits + manifest."""
        data_cfg = self.config.data
        interim_dir = ensure_dir(self.config.paths.interim_dir / data_cfg.name)
        processed_dir = ensure_dir(self.config.paths.processed_dir / data_cfg.name)

        df_raw = raw_df.copy() if raw_df is not None else load_raw_corpus(data_cfg)
        interim_path = interim_dir / "canonical_raw.parquet"
        df_raw.to_parquet(interim_path, index=False)

        # Stage 2: En-Vi Normalization
        cleaned_src: list[str] = []
        cleaned_tgt: list[str] = []
        for s, t in zip(df_raw["src_en"], df_raw["tgt_vi"], strict=True):
            cs, ct = self.cleaner.clean_pair(s, t)
            cleaned_src.append(cs)
            cleaned_tgt.append(ct)

        df_clean = df_raw.copy()
        df_clean["src_en"] = cleaned_src
        df_clean["tgt_vi"] = cleaned_tgt

        # Stage 3: Quality Filtering & Deduplication
        df_filtered, filter_stats = self.pair_filter.filter_dataframe(df_clean)

        # Stage 4: Leakage-Safe Splitting
        split_res = self.splitter.split(df_filtered)

        train_path = processed_dir / "train.parquet"
        val_path = processed_dir / "validation.parquet"
        test_path = processed_dir / "test.parquet"

        split_res.train.to_parquet(train_path, index=False)
        split_res.validation.to_parquet(val_path, index=False)
        split_res.test.to_parquet(test_path, index=False)

        # Select deterministic probe samples from validation split for qualitative epoch tracking
        probe_count = min(data_cfg.splitting.num_probe_samples, len(split_res.validation))
        probe_samples = (
            split_res.validation[["id", "src_en", "tgt_vi"]].head(probe_count).to_dict(orient="records")
            if probe_count > 0
            else []
        )

        split_hashes = {
            "train": sha256_file(train_path),
            "validation": sha256_file(val_path),
            "test": sha256_file(test_path),
        }
        import hashlib

        dataset_fingerprint = hashlib.sha256(
            "|".join(split_hashes.values()).encode("utf-8")
        ).hexdigest()

        manifest: dict[str, Any] = {
            "dataset_name": data_cfg.name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": self.config.seed,
            "dataset_fingerprint": dataset_fingerprint,
            "used_official_splits": split_res.used_official_splits,
            "scrubbed_train_eval_overlap": split_res.scrubbed_overlap_count,
            "filter_stats": filter_stats.to_dict(),
            "splits": {
                "train": {
                    "rows": len(split_res.train),
                    "path": str(train_path),
                    "sha256": split_hashes["train"],
                    "src_word_lengths": _length_percentiles(split_res.train["src_en"]),
                    "tgt_word_lengths": _length_percentiles(split_res.train["tgt_vi"]),
                },
                "validation": {
                    "rows": len(split_res.validation),
                    "path": str(val_path),
                    "sha256": split_hashes["validation"],
                    "src_word_lengths": _length_percentiles(split_res.validation["src_en"]),
                    "tgt_word_lengths": _length_percentiles(split_res.validation["tgt_vi"]),
                },
                "test": {
                    "rows": len(split_res.test),
                    "path": str(test_path),
                    "sha256": split_hashes["test"],
                    "src_word_lengths": _length_percentiles(split_res.test["src_en"]),
                    "tgt_word_lengths": _length_percentiles(split_res.test["tgt_vi"]),
                },
            },
            "probe_samples": probe_samples,
            "config_snapshot": data_cfg.model_dump(mode="json"),
        }

        manifest_path = atomic_write_json(processed_dir / "data_manifest.json", manifest)
        logger.info(
            "Dataset pipeline complete (%s): train=%d, val=%d, test=%d | manifest=%s",
            data_cfg.name,
            len(split_res.train),
            len(split_res.validation),
            len(split_res.test),
            manifest_path,
        )
        return manifest
