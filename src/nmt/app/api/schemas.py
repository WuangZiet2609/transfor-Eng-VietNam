"""Pydantic v2 HTTP request and response schemas for the FastAPI translation service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DecodingParams(BaseModel):
    """Per-request decoding parameter overrides."""

    preset: Literal["fast_greedy", "balanced_beam", "high_quality_beam", "custom"] | None = None
    num_beams: int | None = Field(default=None, ge=1, le=16)
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    length_penalty: float | None = Field(default=None, gt=0.0, le=5.0)
    no_repeat_ngram_size: int | None = Field(default=None, ge=0, le=10)
    do_sample: bool | None = None
    temperature: float | None = Field(default=None, gt=0.0, le=5.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)


class TranslateRequest(BaseModel):
    """Single text or multi-paragraph document translation request."""

    text: str = Field(..., min_length=1, description="English input text to translate.")
    model_key: str | None = Field(
        default=None,
        description="Registered model key (`production`, `baseline`, or a `run_id`).",
    )
    decoding: DecodingParams | None = None


class TranslateResponse(BaseModel):
    """Structured Vietnamese translation response with latency & token counts."""

    source_text: str
    translated_text: str
    model_key: str
    model_id: str
    checkpoint_source: str
    latency_ms: float
    num_source_tokens: int
    num_target_tokens: int
    num_chunks: int


class BatchTranslateRequest(BaseModel):
    """Batch translation request for multiple English texts."""

    texts: list[str] = Field(..., min_length=1, description="List of English texts to translate.")
    model_key: str | None = None
    decoding: DecodingParams | None = None


class BatchTranslateResponse(BaseModel):
    """Batch translation response preserving input order."""

    model_key: str
    total_items: int
    total_latency_ms: float
    results: list[TranslateResponse]


class CompareRequest(BaseModel):
    """Side-by-side comparison request running two models on identical input."""

    text: str = Field(..., min_length=1)
    model_a: str = Field(default="baseline", description="First model key (e.g., baseline).")
    model_b: str = Field(default="production", description="Second model key (e.g., fine-tuned/production).")
    decoding: DecodingParams | None = None


class CompareResponse(BaseModel):
    """Side-by-side translation outputs and latencies for two models."""

    source_text: str
    model_a: TranslateResponse
    model_b: TranslateResponse


class ModelInfo(BaseModel):
    """Public metadata for a model available to the serving layer."""

    model_key: str
    display_name: str | None = None
    model_short_name: str
    pretrained_name_or_path: str
    adapter: str
    mode: str
    promoted: bool = False
    loaded: bool = False
    val_metrics: dict[str, Any] = Field(default_factory=dict)
    test_metrics: dict[str, Any] = Field(default_factory=dict)


class ModelsListResponse(BaseModel):
    """Response listing all discoverable models."""

    default_model_key: str
    loaded_models: list[str]
    models: list[ModelInfo]


class HealthResponse(BaseModel):
    """Liveness and readiness probe payload."""

    status: str
    ready: bool
    device: str
    loaded_models: list[str]
    default_model_key: str


class ExperimentRunSummary(BaseModel):
    """Registry summary returned to the web Experiments Dashboard."""

    run_id: str
    mode: str
    status: str
    model_short_name: str
    pretrained_name_or_path: str
    adapter: str
    dataset_name: str
    tag: str | None = None
    created_at: str
    promoted: bool = False
    is_lora: bool = False
    val_metrics: dict[str, Any] = Field(default_factory=dict)
    test_metrics: dict[str, Any] = Field(default_factory=dict)


class ExperimentsListResponse(BaseModel):
    """Response listing all recorded runs and the current production run ID."""

    production_run_id: str | None = None
    total_runs: int
    runs: list[ExperimentRunSummary]
