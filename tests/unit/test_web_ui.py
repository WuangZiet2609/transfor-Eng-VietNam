"""Unit tests verifying JavaScript web UI static serving and /api/v1/experiments endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from nmt.app.api.model_manager import ModelManager
from nmt.app.api.server import create_app
from nmt.config.schemas import AppConfig, PathsConfig
from nmt.tracking.registry import ExperimentRegistry, RunRecord


def test_web_ui_static_assets_and_experiments_endpoint(temp_paths: PathsConfig) -> None:
    cfg = AppConfig(device="cpu", paths=temp_paths)
    cfg.serving.preload_default_model = False

    # Seed one completed run into isolated registry
    registry = ExperimentRegistry(temp_paths.registry_path)
    registry.register_run(
        RunRecord(
            run_id="20261207_090000_envit5_full_iwslt15",
            mode="full",
            status="completed",
            model_short_name="envit5",
            pretrained_name_or_path="VietAI/envit5-translation",
            adapter="envit5",
            dataset_name="iwslt15_envi",
            experiment_dir=str(temp_paths.experiments_runs_dir / "20261207_090000_envit5_full_iwslt15"),
            val_metrics={"bleu": 34.5, "chrf": 58.2},
            test_metrics={"test": {"bleu": 35.1, "chrf": 59.0, "ter": 48.2, "latency_p50_ms": 42.5}},
            promoted=True,
        )
    )
    registry.mark_promoted("20261207_090000_envit5_full_iwslt15")

    manager = ModelManager(cfg)
    app = create_app(config=cfg, model_manager=manager)

    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "En–Vi NMT Studio" in index_resp.text
        assert '<html lang="en"' in index_resp.text
        assert "Translate to Vietnamese" in index_resp.text
        assert "/static/js/app.js" in index_resp.text

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "--accent" in css_resp.text

        for js_file in ("api.js", "state.js", "diff.js", "app.js"):
            js_resp = client.get(f"/static/js/{js_file}")
            assert js_resp.status_code == 200

        exp_resp = client.get("/api/v1/experiments")
        assert exp_resp.status_code == 200
        data = exp_resp.json()
        assert data["total_runs"] == 1
        assert data["production_run_id"] == "20261207_090000_envit5_full_iwslt15"
        assert data["runs"][0]["test_metrics"]["test"]["bleu"] == 35.1


def test_model_picker_lists_pretrained_baseline_and_existing_fine_tuned_checkpoint(
    temp_paths: PathsConfig,
) -> None:
    cfg = AppConfig(device="cpu", paths=temp_paths)
    registry = ExperimentRegistry(temp_paths.registry_path)
    checkpoint = temp_paths.checkpoints_runs_dir / "phomt_cpu" / "best"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")

    for run_id, mode, best_dir in (
        ("baseline_score", "baseline_eval", None),
        ("missing_checkpoint", "full", str(checkpoint.parent / "missing")),
        ("phomt_cpu", "full", str(checkpoint)),
    ):
        registry.register_run(
            RunRecord(
                run_id=run_id,
                mode=mode,
                status="completed",
                model_short_name=cfg.model.short_name,
                pretrained_name_or_path=cfg.model.pretrained_name_or_path,
                adapter=cfg.model.adapter,
                dataset_name="phomt",
                experiment_dir=str(temp_paths.experiments_runs_dir / run_id),
                best_checkpoint_dir=best_dir,
            )
        )

    with TestClient(create_app(config=cfg, model_manager=ModelManager(cfg))) as client:
        models = {item["model_key"]: item["display_name"] for item in client.get("/api/v1/models").json()["models"]}
        assert models == {
            "baseline": f"Pretrained baseline — {cfg.model.pretrained_name_or_path}",
            "phomt_cpu": "Fine-tuned — phomt_cpu",
        }
        experiments = client.get("/api/v1/experiments").json()["runs"]
        assert any(run["run_id"] == "baseline_score" for run in experiments)
