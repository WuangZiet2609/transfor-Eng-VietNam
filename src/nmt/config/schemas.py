"""Typed Pydantic v2 configuration schemas for all En-Vi NMT pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PathsConfig(BaseModel):
    """Filesystem roots for data, checkpoints, and experiment artifacts."""

    model_config = ConfigDict(extra="forbid")

    project_root: Path = Field(default=Path("."))
    data_dir: Path = Field(default=Path("data"))
    raw_dir: Path = Field(default=Path("data/raw"))
    interim_dir: Path = Field(default=Path("data/interim"))
    processed_dir: Path = Field(default=Path("data/processed"))
    checkpoints_dir: Path = Field(default=Path("checkpoints"))
    pretrained_cache_dir: Path = Field(default=Path("checkpoints/pretrained_cache"))
    checkpoints_runs_dir: Path = Field(default=Path("checkpoints/runs"))
    production_dir: Path = Field(default=Path("checkpoints/production"))
    experiments_dir: Path = Field(default=Path("experiments"))
    experiments_runs_dir: Path = Field(default=Path("experiments/runs"))
    comparisons_dir: Path = Field(default=Path("experiments/comparisons"))
    registry_path: Path = Field(default=Path("experiments/registry.json"))


class CleaningConfig(BaseModel):
    """English-Vietnamese text normalization rules."""

    model_config = ConfigDict(extra="forbid")

    unicode_form: Literal["NFC", "NFKC"] = "NFC"
    normalize_vi_tone: bool = True
    vi_tone_style: Literal["new", "old"] = "new"
    unescape_html: bool = True
    strip_html_tags: bool = True
    normalize_punctuation: bool = True
    lowercase: bool = False


class FilterConfig(BaseModel):
    """Parallel corpus quality filtering and En-Vi ratio thresholds."""

    model_config = ConfigDict(extra="forbid")

    min_src_words: int = Field(default=1, ge=1)
    min_tgt_words: int = Field(default=1, ge=1)
    max_src_words: int = Field(default=200, ge=2)
    max_tgt_words: int = Field(default=280, ge=2)
    min_vi_en_word_ratio: float = Field(default=0.40, gt=0.0)
    max_vi_en_word_ratio: float = Field(default=3.00, gt=0.0)
    min_vi_en_char_ratio: float = Field(default=0.35, gt=0.0)
    max_vi_en_char_ratio: float = Field(default=3.20, gt=0.0)
    drop_identical_src_tgt: bool = True
    identical_min_chars: int = Field(default=8, ge=1)
    max_non_alpha_ratio: float = Field(default=0.65, gt=0.0, le=1.0)
    deduplicate_exact: bool = True
    deduplicate_conflicting_src: bool = True
    enable_langid: bool = False

    @model_validator(mode="after")
    def _validate_ranges(self) -> FilterConfig:
        if self.min_src_words > self.max_src_words:
            raise ValueError("min_src_words must be <= max_src_words")
        if self.min_tgt_words > self.max_tgt_words:
            raise ValueError("min_tgt_words must be <= max_tgt_words")
        if self.min_vi_en_word_ratio >= self.max_vi_en_word_ratio:
            raise ValueError("min_vi_en_word_ratio must be < max_vi_en_word_ratio")
        if self.min_vi_en_char_ratio >= self.max_vi_en_char_ratio:
            raise ValueError("min_vi_en_char_ratio must be < max_vi_en_char_ratio")
        return self


class SplitConfig(BaseModel):
    """Leakage-safe train/validation/test split configuration."""

    model_config = ConfigDict(extra="forbid")

    respect_official_splits: bool = True
    train_ratio: float = Field(default=0.80, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.10, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.10, gt=0.0, lt=1.0)
    scrub_train_eval_overlap: bool = True
    max_train_samples: int | None = Field(default=None, ge=1)
    max_val_samples: int | None = Field(default=None, ge=1)
    max_test_samples: int | None = Field(default=None, ge=1)
    num_probe_samples: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def _validate_ratios(self) -> SplitConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-5:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class DataConfig(BaseModel):
    """Dataset source, preprocessing, filtering, and splitting parameters."""

    model_config = ConfigDict(extra="forbid")

    name: str = "iwslt15_envi"
    source_type: Literal["hf", "parallel_txt", "tsv", "jsonl"] = "hf"
    hf_dataset_name: str | None = "mt_eng_vietnamese"
    hf_dataset_config: str | None = "iwslt2015-en-vi"
    hf_translation_key: str = "translation"
    src_field: str = "en"
    tgt_field: str = "vi"
    raw_src_path: Path | None = None
    raw_tgt_path: Path | None = None
    raw_file_path: Path | None = None
    domain: str = "general"
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    filtering: FilterConfig = Field(default_factory=FilterConfig)
    splitting: SplitConfig = Field(default_factory=SplitConfig)
    cache_tokenized: bool = True
    num_proc: int = Field(default=1, ge=1)


class DecodingConfig(BaseModel):
    """Inference and validation generation parameters."""

    model_config = ConfigDict(extra="forbid")

    preset: Literal["fast_greedy", "balanced_beam", "high_quality_beam", "custom"] = "balanced_beam"
    num_beams: int = Field(default=4, ge=1, le=16)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    min_new_tokens: int = Field(default=1, ge=0)
    length_penalty: float = Field(default=1.0, gt=0.0, le=5.0)
    no_repeat_ngram_size: int = Field(default=3, ge=0, le=10)
    early_stopping: bool = True
    do_sample: bool = False
    temperature: float = Field(default=1.0, gt=0.0, le=5.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    batch_size: int = Field(default=16, ge=1)


class LoRAConfig(BaseModel):
    """PEFT/LoRA adapter configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(default_factory=lambda: ["q", "v", "k", "o"])
    bias: Literal["none", "all", "lora_only"] = "none"
    merge_on_inference: bool = True


class ModelConfig(BaseModel):
    """Pretrained Seq2Seq model and adapter configuration."""

    model_config = ConfigDict(extra="forbid")

    short_name: str = "envit5"
    pretrained_name_or_path: str = "VietAI/envit5-translation"
    adapter: Literal["envit5", "marian", "nllb", "vinai", "generic"] = "envit5"
    src_prefix: str = "en: "
    tgt_prefix: str = "vi: "
    src_lang: str | None = None
    tgt_lang: str | None = None
    max_source_length: int = Field(default=256, ge=8, le=2048)
    max_target_length: int = Field(default=320, ge=8, le=2048)
    gradient_checkpointing: bool = False
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    decoding: DecodingConfig = Field(default_factory=DecodingConfig)


class TrainConfig(BaseModel):
    """Fine-tuning lifecycle, optimization, and checkpointing configuration."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["full", "lora"] = "full"
    num_train_epochs: float = Field(default=3.0, gt=0.0)
    max_steps: int = Field(default=-1, ge=-1)
    learning_rate: float = Field(default=3e-5, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, lt=1.0)
    lr_scheduler_type: Literal["linear", "cosine", "constant", "constant_with_warmup"] = "linear"
    per_device_train_batch_size: int = Field(default=16, ge=1)
    per_device_eval_batch_size: int = Field(default=16, ge=1)
    gradient_accumulation_steps: int = Field(default=2, ge=1)
    label_smoothing_factor: float = Field(default=0.1, ge=0.0, lt=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    eval_strategy: Literal["epoch", "steps"] = "epoch"
    eval_steps: int = Field(default=500, ge=1)
    save_strategy: Literal["epoch", "steps"] = "epoch"
    save_steps: int = Field(default=500, ge=1)
    logging_steps: int = Field(default=50, ge=1)
    save_total_limit: int = Field(default=2, ge=1)
    metric_for_best_model: Literal["bleu", "chrf", "loss"] = "bleu"
    greater_is_better: bool = True
    early_stopping_patience: int = Field(default=3, ge=1)
    early_stopping_threshold: float = Field(default=0.05, ge=0.0)
    eval_num_beams: int = Field(default=2, ge=1)
    eval_max_samples: int | None = Field(default=None, ge=1)
    fp16: bool | Literal["auto"] = "auto"
    bf16: bool | Literal["auto"] = "auto"
    dataloader_num_workers: int = Field(default=0, ge=0)
    prune_last_optimizer_state: bool = False

    @model_validator(mode="after")
    def _sync_metric_direction(self) -> TrainConfig:
        if self.metric_for_best_model == "loss":
            self.greater_is_better = False
        return self


class EvalConfig(BaseModel):
    """Offline evaluation suite and error-analysis configuration."""

    model_config = ConfigDict(extra="forbid")

    split: Literal["validation", "test"] = "test"
    max_samples: int | None = Field(default=None, ge=1)
    sacrebleu_tokenize: Literal["13a", "intl", "none"] = "13a"
    compute_chrf: bool = True
    compute_ter: bool = True
    compute_bertscore: bool = False
    bertscore_model: str = "xlm-roberta-base"
    compute_comet: bool = False
    comet_model: str = "Unbabel/wmt22-comet-da"
    run_significance_test: bool = True
    bootstrap_resamples: int = Field(default=1000, ge=100)
    profile_latency: bool = True
    profile_warmup_samples: int = Field(default=5, ge=0)
    profile_benchmark_samples: int = Field(default=50, ge=1)
    error_top_k: int = Field(default=20, ge=1)
    length_buckets: list[tuple[str, int, int]] = Field(
        default_factory=lambda: [
            ("short_1_10", 1, 10),
            ("medium_11_25", 11, 25),
            ("long_26_50", 26, 50),
            ("very_long_51_plus", 51, 10000),
        ]
    )


class ServingConfig(BaseModel):
    """FastAPI backend and Streamlit UI serving configuration."""

    model_config = ConfigDict(extra="forbid")

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    ui_port: int = Field(default=8501, ge=1, le=65535)
    api_base_url: str = "http://127.0.0.1:8000"
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    default_model_key: str = "production"
    baseline_model_key: str = "baseline"
    max_loaded_models: int = Field(default=2, ge=1, le=8)
    max_input_chars: int = Field(default=20000, ge=100)
    max_batch_size: int = Field(default=64, ge=1, le=512)
    request_timeout_seconds: float = Field(default=120.0, gt=0.0)
    preload_default_model: bool = True


class AppConfig(BaseModel):
    """Root application configuration combining all subsystem schemas."""

    model_config = ConfigDict(extra="forbid")

    project_name: str = "en-vi-nmt"
    seed: int = Field(default=42, ge=0)
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        return value.upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _sync_lora_mode(self) -> AppConfig:
        if self.train.mode == "lora":
            self.model.lora.enabled = True
        elif self.model.lora.enabled:
            self.train.mode = "lora"
        return self
