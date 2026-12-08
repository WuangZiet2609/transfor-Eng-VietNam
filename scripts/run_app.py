#!/usr/bin/env python3
"""Convenience launcher for starting the FastAPI server, Streamlit UI, or both together."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nmt.config.loader import load_config
from nmt.utils.logging import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the En-Vi NMT Translation Application.")
    parser.add_argument(
        "--mode",
        choices=["web", "api", "ui", "both"],
        default="web",
        help="Component(s) to launch (`web`/`api` serves FastAPI + JS Web UI at `/`; `ui` runs Streamlit; `both` runs FastAPI + Streamlit).",
    )
    parser.add_argument("--app-config", type=Path, default=Path("configs/app/serving.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/models/envit5_base.yaml"))
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(
        config_paths=[args.model_config, args.app_config],
        base_config=args.base_config,
    )
    configure_logging(config.log_level)
    logger = get_logger("scripts.run_app")

    env = os.environ.copy()
    project_root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(project_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["NMT_API_BASE_URL"] = config.serving.api_base_url
    env["NMT_MODEL_CONFIG"] = str(args.model_config)
    env["NMT_APP_CONFIG"] = str(args.app_config)
    env["NMT_BASE_CONFIG"] = str(args.base_config)

    api_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "nmt.app.api.server:create_app",
        "--factory",
        "--host",
        config.serving.api_host,
        "--port",
        str(config.serving.api_port),
    ]
    ui_script = project_root / "src" / "nmt" / "app" / "ui" / "streamlit_app.py"
    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ui_script),
        "--server.port",
        str(config.serving.ui_port),
    ]

    if args.mode in {"web", "api"}:
        logger.info(
            "Starting FastAPI + JS Web UI on http://%s:%d (API docs: /docs)",
            config.serving.api_host,
            config.serving.api_port,
        )
        subprocess.run(api_cmd, env=env, check=True)
        return

    if args.mode == "ui":
        logger.info("Starting Streamlit UI on http://127.0.0.1:%d", config.serving.ui_port)
        subprocess.run(ui_cmd, env=env, check=True)
        return

    logger.info(
        "Starting FastAPI (:%d) and Streamlit UI (:%d)...",
        config.serving.api_port,
        config.serving.ui_port,
    )
    procs = [
        subprocess.Popen(api_cmd, env=env),
        subprocess.Popen(ui_cmd, env=env),
    ]

    def _shutdown(signum: int, frame: object) -> None:
        for p in procs:
            if p.poll() is None:
                p.terminate()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        for p in procs:
            p.wait()
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
