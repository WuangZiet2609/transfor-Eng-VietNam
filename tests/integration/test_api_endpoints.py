"""Integration tests for FastAPI translation, batch, compare, file upload, and health endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from nmt.app.api.model_manager import ModelManager
from nmt.app.api.server import create_app
from nmt.config.schemas import AppConfig


def test_fastapi_endpoints_end_to_end(tiny_app_config: AppConfig) -> None:
    manager = ModelManager(tiny_app_config)
    app = create_app(config=tiny_app_config, model_manager=manager)

    with TestClient(app) as client:
        # Health & readiness
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        assert h_resp.json()["status"] == "ok"

        r_resp = client.get("/ready")
        assert r_resp.status_code == 200
        assert r_resp.json()["ready"] is True

        # Models list
        m_resp = client.get("/api/v1/models")
        assert m_resp.status_code == 200
        model_keys = [m["model_key"] for m in m_resp.json()["models"]]
        assert "baseline" in model_keys

        # Single translation
        t_resp = client.post(
            "/api/v1/translate",
            json={
                "text": "Hello world, how are you today?",
                "model_key": "baseline",
                "decoding": {"num_beams": 1, "max_new_tokens": 12},
            },
        )
        assert t_resp.status_code == 200
        t_data = t_resp.json()
        assert t_data["model_key"] == "baseline"
        assert t_data["num_source_tokens"] > 0

        # Batch translation
        b_resp = client.post(
            "/api/v1/translate/batch",
            json={
                "texts": ["Hello world.", "Good morning."],
                "model_key": "baseline",
                "decoding": {"num_beams": 1, "max_new_tokens": 10},
            },
        )
        assert b_resp.status_code == 200
        assert b_resp.json()["total_items"] == 2

        # Side-by-side comparison
        c_resp = client.post(
            "/api/v1/compare",
            json={
                "text": "Machine translation helps people communicate.",
                "model_a": "baseline",
                "model_b": "baseline",
                "decoding": {"num_beams": 1, "max_new_tokens": 10},
            },
        )
        assert c_resp.status_code == 200
        assert c_resp.json()["model_a"]["model_key"] == "baseline"

        # TXT file upload translation
        f_resp = client.post(
            "/api/v1/translate/file",
            data={"model_key": "baseline", "num_beams": "1"},
            files={"file": ("sample.txt", b"Hello world.\nGood morning.\n", "text/plain")},
        )
        assert f_resp.status_code == 200
        assert len(f_resp.text.splitlines()) == 2

        # CSV file upload translation
        csv_bytes = b"src_en\nHello world.\nThank you.\n"
        csv_resp = client.post(
            "/api/v1/translate/file",
            data={"model_key": "baseline", "src_column": "src_en", "num_beams": "1"},
            files={"file": ("sample.csv", csv_bytes, "text/csv")},
        )
        assert csv_resp.status_code == 200
        assert "translated_vi" in csv_resp.text

        # Unknown model key returns 404
        err_resp = client.post(
            "/api/v1/translate",
            json={"text": "Hello", "model_key": "nonexistent_run_id"},
        )
        assert err_resp.status_code == 404
