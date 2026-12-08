"""FastAPI REST router implementing translation, batch, comparison, file, and health endpoints."""

from __future__ import annotations

import io
import re
import time
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from nmt.app.api.model_manager import ModelManager
from nmt.app.api.schemas import (
    BatchTranslateRequest,
    BatchTranslateResponse,
    CompareRequest,
    CompareResponse,
    ExperimentRunSummary,
    ExperimentsListResponse,
    HealthResponse,
    ModelsListResponse,
    TranslateRequest,
    TranslateResponse,
)

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB safety guard


def _safe_download_stem(filename: str) -> str:
    base = filename.replace("\\", "/").split("/")[-1]
    stem = base.rsplit(".", 1)[0] if "." in base else base
    cleaned = _SAFE_FILENAME_RE.sub("_", stem).strip("._-")
    return cleaned or "translated"

router = APIRouter()


def get_model_manager(request: Request) -> ModelManager:
    """FastAPI dependency returning the app's singleton ModelManager."""
    return request.app.state.model_manager


ManagerDep = Annotated[ModelManager, Depends(get_model_manager)]


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(manager: ManagerDep) -> HealthResponse:
    return HealthResponse(
        status="ok",
        ready=True,
        device=manager.device_name,
        loaded_models=manager.loaded_model_keys(),
        default_model_key=manager.default_model_key,
    )


@router.get("/ready", response_model=HealthResponse, tags=["system"])
def ready(manager: ManagerDep) -> HealthResponse:
    loaded = manager.loaded_model_keys()
    return HealthResponse(
        status="ready" if loaded else "idle",
        ready=True,
        device=manager.device_name,
        loaded_models=loaded,
        default_model_key=manager.default_model_key,
    )


@router.get("/api/v1/models", response_model=ModelsListResponse, tags=["models"])
def list_models(manager: ManagerDep) -> ModelsListResponse:
    return ModelsListResponse(
        default_model_key=manager.default_model_key,
        loaded_models=manager.loaded_model_keys(),
        models=manager.list_available_models(),
    )


@router.get("/api/v1/experiments", response_model=ExperimentsListResponse, tags=["experiments"])
def list_experiments(manager: ManagerDep) -> ExperimentsListResponse:
    runs = manager.registry.list_runs()
    return ExperimentsListResponse(
        production_run_id=manager.registry.get_production_run_id(),
        total_runs=len(runs),
        runs=[
            ExperimentRunSummary(
                run_id=r.run_id,
                mode=r.mode,
                status=r.status,
                model_short_name=r.model_short_name,
                pretrained_name_or_path=r.pretrained_name_or_path,
                adapter=r.adapter,
                dataset_name=r.dataset_name,
                tag=r.tag,
                created_at=r.created_at,
                promoted=r.promoted,
                is_lora=r.is_lora,
                val_metrics=r.val_metrics,
                test_metrics=r.test_metrics,
            )
            for r in runs
        ],
    )


@router.post("/api/v1/translate", response_model=TranslateResponse, tags=["translation"])
def translate_text(
    payload: TranslateRequest,
    manager: ManagerDep,
) -> TranslateResponse:
    max_chars = manager.config.serving.max_input_chars
    if len(payload.text) > max_chars:
        raise HTTPException(
            status_code=400,
            detail=f"Input text exceeds max_input_chars ({max_chars}).",
        )

    try:
        resolved_key, translator = manager.get_translator(payload.model_key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    overrides = payload.decoding.model_dump(exclude_none=True) if payload.decoding else None
    result = translator.translate(payload.text, decoding_overrides=overrides)
    return TranslateResponse(
        source_text=result.source_text,
        translated_text=result.translated_text,
        model_key=resolved_key,
        model_id=result.model_id,
        checkpoint_source=result.checkpoint_source,
        latency_ms=result.latency_ms,
        num_source_tokens=result.num_source_tokens,
        num_target_tokens=result.num_target_tokens,
        num_chunks=result.num_chunks,
    )


@router.post("/api/v1/translate/batch", response_model=BatchTranslateResponse, tags=["translation"])
def translate_batch(
    payload: BatchTranslateRequest,
    manager: ManagerDep,
) -> BatchTranslateResponse:
    max_batch = manager.config.serving.max_batch_size
    if len(payload.texts) > max_batch:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size ({len(payload.texts)}) exceeds max_batch_size ({max_batch}).",
        )
    max_chars = manager.config.serving.max_input_chars
    if any(len(t) > max_chars for t in payload.texts):
        raise HTTPException(
            status_code=400,
            detail=f"One or more items exceed max_input_chars ({max_chars}).",
        )

    try:
        resolved_key, translator = manager.get_translator(payload.model_key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    t0 = time.perf_counter()
    overrides = payload.decoding.model_dump(exclude_none=True) if payload.decoding else None
    results = translator.translate_batch(payload.texts, decoding_overrides=overrides)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return BatchTranslateResponse(
        model_key=resolved_key,
        total_items=len(results),
        total_latency_ms=total_ms,
        results=[
            TranslateResponse(
                source_text=r.source_text,
                translated_text=r.translated_text,
                model_key=resolved_key,
                model_id=r.model_id,
                checkpoint_source=r.checkpoint_source,
                latency_ms=r.latency_ms,
                num_source_tokens=r.num_source_tokens,
                num_target_tokens=r.num_target_tokens,
                num_chunks=r.num_chunks,
            )
            for r in results
        ],
    )


@router.post("/api/v1/compare", response_model=CompareResponse, tags=["translation"])
def compare_models(
    payload: CompareRequest,
    manager: ManagerDep,
) -> CompareResponse:
    max_chars = manager.config.serving.max_input_chars
    if len(payload.text) > max_chars:
        raise HTTPException(
            status_code=400,
            detail=f"Input text exceeds max_input_chars ({max_chars}).",
        )

    overrides = payload.decoding.model_dump(exclude_none=True) if payload.decoding else None
    try:
        key_a, translator_a = manager.get_translator(payload.model_a)
        res_a = translator_a.translate(payload.text, decoding_overrides=overrides)
        key_b, translator_b = manager.get_translator(payload.model_b)
        res_b = translator_b.translate(payload.text, decoding_overrides=overrides)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return CompareResponse(
        source_text=payload.text,
        model_a=TranslateResponse(
            source_text=res_a.source_text,
            translated_text=res_a.translated_text,
            model_key=key_a,
            model_id=res_a.model_id,
            checkpoint_source=res_a.checkpoint_source,
            latency_ms=res_a.latency_ms,
            num_source_tokens=res_a.num_source_tokens,
            num_target_tokens=res_a.num_target_tokens,
            num_chunks=res_a.num_chunks,
        ),
        model_b=TranslateResponse(
            source_text=res_b.source_text,
            translated_text=res_b.translated_text,
            model_key=key_b,
            model_id=res_b.model_id,
            checkpoint_source=res_b.checkpoint_source,
            latency_ms=res_b.latency_ms,
            num_source_tokens=res_b.num_source_tokens,
            num_target_tokens=res_b.num_target_tokens,
            num_chunks=res_b.num_chunks,
        ),
    )


@router.post("/api/v1/translate/file", tags=["translation"])
def translate_uploaded_file(
    file: Annotated[UploadFile, File(...)],
    manager: ManagerDep,
    model_key: Annotated[str | None, Form()] = None,
    src_column: Annotated[str, Form()] = "src_en",
    tgt_column: Annotated[str, Form()] = "translated_vi",
    num_beams: Annotated[int | None, Form()] = None,
) -> StreamingResponse:
    filename = file.filename or "document.txt"
    raw_bytes = file.file.read(_MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file exceeds maximum allowed size ({_MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )
    try:
        content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file must be UTF-8 encoded.") from exc

    try:
        _, translator = manager.get_translator(model_key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    overrides = {"num_beams": num_beams} if num_beams is not None else None
    safe_stem = _safe_download_stem(filename)

    if filename.lower().endswith(".csv"):
        try:
            df = pd.read_csv(io.StringIO(content))
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc
        if src_column not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"CSV missing source column '{src_column}'. Found: {list(df.columns)}",
            )
        results = translator.translate_batch(
            df[src_column].fillna("").astype(str).tolist(),
            decoding_overrides=overrides,
        )
        df[tgt_column] = [r.translated_text for r in results]
        out_buffer = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
        out_name = f"{safe_stem}_vi.csv"
        return StreamingResponse(
            out_buffer,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
        )

    lines = content.splitlines()
    results = translator.translate_batch(lines, decoding_overrides=overrides)
    out_text = "\n".join(r.translated_text for r in results) + "\n"
    out_buffer = io.BytesIO(out_text.encode("utf-8"))
    return StreamingResponse(
        out_buffer,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_stem}_vi.txt"'},
    )
