"""Multi-source English-Vietnamese corpus loaders producing canonical interim DataFrames."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from nmt.config.schemas import DataConfig
from nmt.utils.logging import get_logger

logger = get_logger(__name__)

CANONICAL_COLUMNS = ["id", "src_en", "tgt_vi", "source_dataset", "domain", "orig_split"]


def _make_record_id(dataset_name: str, idx: int, src: str) -> str:
    digest = hashlib.sha1(f"{dataset_name}:{idx}:{src}".encode()).hexdigest()[:12]
    return f"{dataset_name}_{digest}"


def _normalize_split_name(raw_split: str | None) -> str | None:
    if raw_split is None:
        return None
    lower = raw_split.strip().lower()
    if lower in {"train", "training"}:
        return "train"
    if lower in {"val", "valid", "validation", "dev", "tst2012"}:
        return "validation"
    if lower in {"test", "testing", "eval", "tst2013"}:
        return "test"
    return lower


def _load_parallel_txt(config: DataConfig) -> pd.DataFrame:
    if not config.raw_src_path or not config.raw_tgt_path:
        raise ValueError("parallel_txt source requires both raw_src_path and raw_tgt_path.")
    src_path = Path(config.raw_src_path)
    tgt_path = Path(config.raw_tgt_path)
    if not src_path.exists() or not tgt_path.exists():
        raise FileNotFoundError(f"Parallel text files not found: {src_path}, {tgt_path}")

    src_lines = src_path.read_text(encoding="utf-8").splitlines()
    tgt_lines = tgt_path.read_text(encoding="utf-8").splitlines()
    if len(src_lines) != len(tgt_lines):
        raise ValueError(
            f"Line count mismatch between source ({len(src_lines)}) and target ({len(tgt_lines)})."
        )

    records = [
        {
            "id": _make_record_id(config.name, i, s),
            "src_en": s,
            "tgt_vi": t,
            "source_dataset": config.name,
            "domain": config.domain,
            "orig_split": None,
        }
        for i, (s, t) in enumerate(zip(src_lines, tgt_lines, strict=True))
    ]
    return pd.DataFrame(records, columns=CANONICAL_COLUMNS)


def _load_tsv(config: DataConfig) -> pd.DataFrame:
    if not config.raw_file_path:
        raise ValueError("tsv source requires raw_file_path.")
    file_path = Path(config.raw_file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"TSV dataset file not found: {file_path}")

    df = pd.read_csv(file_path, sep="\t", keep_default_na=False)
    if config.src_field not in df.columns or config.tgt_field not in df.columns:
        raise ValueError(
            f"TSV missing required columns '{config.src_field}' / '{config.tgt_field}'. "
            f"Found: {list(df.columns)}"
        )

    split_col = "split" if "split" in df.columns else ("orig_split" if "orig_split" in df.columns else None)
    domain_col = "domain" if "domain" in df.columns else None

    records: list[dict[str, Any]] = []
    for i, row in df.iterrows():
        src = str(row[config.src_field])
        tgt = str(row[config.tgt_field])
        records.append(
            {
                "id": _make_record_id(config.name, int(i), src),
                "src_en": src,
                "tgt_vi": tgt,
                "source_dataset": config.name,
                "domain": str(row[domain_col]) if domain_col else config.domain,
                "orig_split": _normalize_split_name(str(row[split_col])) if split_col and row[split_col] else None,
            }
        )
    return pd.DataFrame(records, columns=CANONICAL_COLUMNS)


def _load_jsonl(config: DataConfig) -> pd.DataFrame:
    if not config.raw_file_path:
        raise ValueError("jsonl source requires raw_file_path.")
    file_path = Path(config.raw_file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL dataset file not found: {file_path}")

    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if config.hf_translation_key in item and isinstance(item[config.hf_translation_key], dict):
                pair = item[config.hf_translation_key]
                src = str(pair.get(config.src_field, ""))
                tgt = str(pair.get(config.tgt_field, ""))
            else:
                src = str(item.get(config.src_field, ""))
                tgt = str(item.get(config.tgt_field, ""))

            raw_split = item.get("split") or item.get("orig_split")
            records.append(
                {
                    "id": str(item.get("id") or _make_record_id(config.name, i, src)),
                    "src_en": src,
                    "tgt_vi": tgt,
                    "source_dataset": str(item.get("source_dataset") or config.name),
                    "domain": str(item.get("domain") or config.domain),
                    "orig_split": _normalize_split_name(raw_split) if raw_split else None,
                }
            )
    return pd.DataFrame(records, columns=CANONICAL_COLUMNS)


def _load_hf_dataset(config: DataConfig) -> pd.DataFrame:
    from datasets import DatasetDict, load_dataset

    if not config.hf_dataset_name:
        raise ValueError("hf source requires hf_dataset_name.")

    logger.info(
        "Loading Hugging Face dataset '%s' (config=%s)",
        config.hf_dataset_name,
        config.hf_dataset_config,
    )
    loaded = load_dataset(config.hf_dataset_name, config.hf_dataset_config)
    splits = loaded if isinstance(loaded, DatasetDict) else {"train": loaded}

    records: list[dict[str, Any]] = []
    global_idx = 0
    for split_name, ds in splits.items():
        norm_split = _normalize_split_name(split_name)
        for row in ds:
            if config.hf_translation_key in row and isinstance(row[config.hf_translation_key], dict):
                pair = row[config.hf_translation_key]
                src = str(pair.get(config.src_field, ""))
                tgt = str(pair.get(config.tgt_field, ""))
            else:
                src = str(row.get(config.src_field, ""))
                tgt = str(row.get(config.tgt_field, ""))

            records.append(
                {
                    "id": _make_record_id(config.name, global_idx, src),
                    "src_en": src,
                    "tgt_vi": tgt,
                    "source_dataset": config.name,
                    "domain": str(row.get("domain") or config.domain),
                    "orig_split": norm_split,
                }
            )
            global_idx += 1

    return pd.DataFrame(records, columns=CANONICAL_COLUMNS)


def load_raw_corpus(config: DataConfig) -> pd.DataFrame:
    """Dispatch corpus loading according to `config.source_type` into canonical columns."""
    if config.source_type == "hf":
        df = _load_hf_dataset(config)
    elif config.source_type == "parallel_txt":
        df = _load_parallel_txt(config)
    elif config.source_type == "tsv":
        df = _load_tsv(config)
    elif config.source_type == "jsonl":
        df = _load_jsonl(config)
    else:
        raise ValueError(f"Unsupported dataset source_type: {config.source_type}")

    logger.info("Loaded %d raw pairs from source '%s' (%s)", len(df), config.name, config.source_type)
    return df
