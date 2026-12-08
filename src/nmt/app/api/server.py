"""FastAPI application factory with lifespan model warmup, CORS, and Uvicorn entrypoint."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from nmt.app.api.model_manager import ModelManager
from nmt.app.api.routes import router
from nmt.config.loader import load_config
from nmt.config.schemas import AppConfig
from nmt.utils.logging import configure_logging

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def create_app(
    config: AppConfig | None = None,
    model_manager: ModelManager | None = None,
) -> FastAPI:
    """Create and configure the FastAPI translation application and JavaScript Web UI."""
    if config is not None:
        resolved_config = config
    else:
        model_cfg_path = Path(os.getenv("NMT_MODEL_CONFIG", "configs/models/envit5_base.yaml"))
        app_cfg_path = Path(os.getenv("NMT_APP_CONFIG", "configs/app/serving.yaml"))
        base_cfg_path = Path(os.getenv("NMT_BASE_CONFIG", "configs/base.yaml"))
        resolved_config = load_config(
            config_paths=[p for p in (model_cfg_path, app_cfg_path) if p.exists()],
            base_config=base_cfg_path if base_cfg_path.exists() else None,
        )
    configure_logging(resolved_config.log_level)
    manager = model_manager or ModelManager(resolved_config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if model_manager is None:
            manager.preload_default()
        try:
            yield
        finally:
            if model_manager is None:
                manager.unload_all()

    app = FastAPI(
        title="English-Vietnamese Neural Machine Translation API",
        version="0.1.0",
        description="Modular Seq2Seq En->Vi translation service supporting single, batch, file, and side-by-side model comparison.",
        lifespan=lifespan,
    )
    app.state.config = resolved_config
    app.state.model_manager = manager

    origins = resolved_config.serving.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=("*" not in origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="web_static")

        @app.get("/", include_in_schema=False)
        def serve_web_ui() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app
