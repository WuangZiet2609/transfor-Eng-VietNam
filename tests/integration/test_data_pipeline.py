"""Integration test for the full DatasetPipeline from raw TSV/JSONL to Parquet + manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nmt.config.schemas import AppConfig
from nmt.data.filters import normalize_dedup_key
from nmt.data.pipeline import DatasetPipeline


def test_data_pipeline_end_to_end_from_jsonl(
    tiny_app_config: AppConfig,
    sample_raw_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    raw_jsonl = tmp_path / "raw_envi.jsonl"
    with raw_jsonl.open("w", encoding="utf-8") as fh:
        for _, row in sample_raw_df.iterrows():
            fh.write(json.dumps({"en": row["src_en"], "vi": row["tgt_vi"], "domain": row["domain"]}) + "\n")
        # Inject one duplicate and one empty row to verify filtering
        fh.write(json.dumps({"en": sample_raw_df.iloc[0]["src_en"], "vi": sample_raw_df.iloc[0]["tgt_vi"]}) + "\n")
        fh.write(json.dumps({"en": "Orphan source", "vi": ""}) + "\n")

    tiny_app_config.data.source_type = "jsonl"
    tiny_app_config.data.raw_file_path = raw_jsonl
    tiny_app_config.data.splitting.train_ratio = 0.6
    tiny_app_config.data.splitting.val_ratio = 0.2
    tiny_app_config.data.splitting.test_ratio = 0.2

    manifest = DatasetPipeline(tiny_app_config).run()
    processed_dir = tiny_app_config.paths.processed_dir / tiny_app_config.data.name

    assert (processed_dir / "train.parquet").exists()
    assert (processed_dir / "validation.parquet").exists()
    assert (processed_dir / "test.parquet").exists()
    assert (processed_dir / "data_manifest.json").exists()

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "validation.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    assert len(train_df) + len(val_df) + len(test_df) == len(sample_raw_df)
    assert manifest["filter_stats"]["dropped_by_reason"]["duplicate_pair"] == 1
    assert manifest["filter_stats"]["dropped_by_reason"]["empty_text"] == 1

    train_keys = set(train_df["src_en"].map(normalize_dedup_key))
    val_keys = set(val_df["src_en"].map(normalize_dedup_key))
    test_keys = set(test_df["src_en"].map(normalize_dedup_key))
    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)
