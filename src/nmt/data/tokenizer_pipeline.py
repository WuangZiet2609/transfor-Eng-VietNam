"""Model-aware Seq2Seq tokenization, dynamic padding collator, and hashed Arrow caching."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset, DatasetDict, load_from_disk
from transformers import DataCollatorForSeq2Seq, PreTrainedModel, PreTrainedTokenizerBase

from nmt.config.schemas import AppConfig
from nmt.models.base import BaseModelAdapter
from nmt.utils.logging import get_logger

logger = get_logger(__name__)


class TokenizationPipeline:
    """Applies model-specific prefixes/lang-codes and builds tokenized Hugging Face DatasetDict."""

    def __init__(
        self,
        config: AppConfig,
        tokenizer: PreTrainedTokenizerBase,
        adapter: BaseModelAdapter,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.adapter = adapter
        self.adapter.configure_tokenizer(self.tokenizer)

    def _cache_dir(self, dataset_dir: Path, splits: list[str]) -> Path:
        fingerprint_input = "|".join(
            [
                str(dataset_dir.resolve()),
                ",".join(sorted(splits)),
                self.config.model.pretrained_name_or_path,
                self.config.model.adapter,
                self.config.model.src_prefix,
                self.config.model.tgt_prefix,
                str(self.config.model.src_lang),
                str(self.config.model.tgt_lang),
                str(self.config.model.max_source_length),
                str(self.config.model.max_target_length),
            ]
        )
        key = hashlib.sha256(fingerprint_input.encode("utf-8")).hexdigest()[:16]
        return dataset_dir / "tokenized_cache" / key

    def _tokenize_batch(self, batch: dict[str, list[Any]]) -> dict[str, Any]:
        formatted_src = self.adapter.format_source([str(x) for x in batch["src_en"]])
        formatted_tgt = self.adapter.format_target([str(x) for x in batch["tgt_vi"]])

        model_inputs = self.tokenizer(
            formatted_src,
            max_length=self.config.model.max_source_length,
            truncation=True,
        )
        labels = self.tokenizer(
            text_target=formatted_tgt,
            max_length=self.config.model.max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    def build_datasets(
        self,
        dataset_dir: Path | str,
        splits: list[str] | None = None,
    ) -> DatasetDict:
        """Load Parquet splits, tokenize with model adapter, and optionally cache on disk."""
        root = Path(dataset_dir)
        target_splits = splits or ["train", "validation", "test"]
        cache_path = self._cache_dir(root, target_splits)

        if self.config.data.cache_tokenized and cache_path.exists():
            logger.info("Loading cached tokenized DatasetDict from %s", cache_path)
            return load_from_disk(str(cache_path))

        raw_dict: dict[str, Dataset] = {}
        for split in target_splits:
            parquet_path = root / f"{split}.parquet"
            if not parquet_path.exists():
                raise FileNotFoundError(f"Processed split not found: {parquet_path}")
            df = pd.read_parquet(parquet_path)
            raw_dict[split] = Dataset.from_pandas(df[["src_en", "tgt_vi"]], preserve_index=False)

        ds_dict = DatasetDict(raw_dict)
        tokenized = ds_dict.map(
            self._tokenize_batch,
            batched=True,
            num_proc=self.config.data.num_proc if self.config.data.num_proc > 1 else None,
            remove_columns=["src_en", "tgt_vi"],
            desc="Tokenizing En-Vi splits",
        )

        if self.config.data.cache_tokenized:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tokenized.save_to_disk(str(cache_path))
            logger.info("Saved tokenized DatasetDict cache to %s", cache_path)

        return tokenized

    def build_collator(
        self,
        model: PreTrainedModel | None = None,
        pad_to_multiple_of: int | None = None,
    ) -> DataCollatorForSeq2Seq:
        """Create a dynamic Seq2Seq data collator masking padding tokens with -100."""
        return DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=model,
            label_pad_token_id=-100,
            pad_to_multiple_of=pad_to_multiple_of,
        )
