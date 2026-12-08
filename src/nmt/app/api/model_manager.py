"""Thread-safe LRU ModelManager mapping aliases (`production`, `baseline`, run_id) to Translators."""

from __future__ import annotations

import gc
import threading
from collections import OrderedDict
from pathlib import Path

import torch

from nmt.app.api.schemas import ModelInfo
from nmt.config.loader import load_config
from nmt.config.schemas import AppConfig, ModelConfig
from nmt.inference.translator import Translator
from nmt.models.factory import ModelFactory
from nmt.tracking.registry import ExperimentRegistry, RunRecord
from nmt.utils.device import resolve_device_and_dtype
from nmt.utils.io import read_json
from nmt.utils.logging import get_logger

logger = get_logger(__name__)


class ModelManager:
    """Caches active `Translator` instances with thread-safe LRU eviction to stay within VRAM."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.registry = ExperimentRegistry(config.paths.registry_path)
        self.max_loaded = config.serving.max_loaded_models
        self._cache: OrderedDict[str, Translator] = OrderedDict()
        self._lock = threading.RLock()
        device, _ = resolve_device_and_dtype(config.device)
        self.device_name = str(device)

    @property
    def default_model_key(self) -> str:
        """Resolve effective default model key (falls back to baseline if production not promoted)."""
        desired = self.config.serving.default_model_key
        if desired == "production":
            prod_dir = self.config.paths.production_dir / "current"
            if prod_dir.exists() or self.registry.get_run("production") is not None:
                return "production"
            return self.config.serving.baseline_model_key
        return desired

    def loaded_model_keys(self) -> list[str]:
        """Return currently resident model keys in LRU order."""
        with self._lock:
            return list(self._cache.keys())

    def _resolve_model_target(self, model_key: str) -> tuple[ModelConfig, Path | None]:
        """Map a logical model key to `(ModelConfig, checkpoint_path | None)`."""
        if model_key == self.config.serving.baseline_model_key:
            return self.config.model, None

        if model_key == "production":
            prod_dir = self.config.paths.production_dir / "current"
            manifest_path = self.config.paths.production_dir / "production_manifest.json"
            if prod_dir.exists():
                meta_path = prod_dir / "checkpoint_meta.json"
                if meta_path.exists():
                    meta = read_json(meta_path)
                    if isinstance(meta.get("model_config"), dict):
                        return ModelConfig.model_validate(meta["model_config"]), prod_dir
                if manifest_path.exists():
                    prod_manifest = read_json(manifest_path)
                    rec = self.registry.get_run(prod_manifest.get("promoted_run_id", ""))
                    if rec:
                        return self._model_config_from_record(rec), prod_dir
                return self.config.model, prod_dir

            prod_rec = self.registry.get_run("production")
            if prod_rec and prod_rec.best_checkpoint_dir:
                return self._model_config_from_record(prod_rec), Path(prod_rec.best_checkpoint_dir)
            raise KeyError("No production model has been promoted yet. Use `baseline` or run scripts/promote_model.py.")

        rec = self.registry.get_run(model_key)
        if rec is None:
            raise KeyError(f"Unknown model_key '{model_key}'.")

        ckpt = Path(rec.best_checkpoint_dir) if rec.best_checkpoint_dir else None
        if ckpt is not None and not ckpt.exists():
            ckpt = None
        return self._model_config_from_record(rec), ckpt

    def _model_config_from_record(self, rec: RunRecord) -> ModelConfig:
        snap = Path(rec.experiment_dir) / "config_resolved.yaml"
        if snap.exists():
            try:
                loaded_app = load_config(config_paths=[snap], base_config=None)
                return loaded_app.model
            except Exception:
                pass
        return self.config.model.model_copy(
            update={
                "short_name": rec.model_short_name,
                "pretrained_name_or_path": rec.pretrained_name_or_path,
                "adapter": rec.adapter,
            }
        )

    def get_translator(self, model_key: str | None = None) -> tuple[str, Translator]:
        """Return a cached or newly loaded `(resolved_key, Translator)` safely."""
        key = model_key or self.default_model_key
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return key, self._cache[key]

            model_cfg, ckpt_path = self._resolve_model_target(key)

            # Evict least-recently-used model before loading if at capacity
            while len(self._cache) >= self.max_loaded:
                evicted_key, _ = self._cache.popitem(last=False)
                logger.info("Evicted model '%s' from ModelManager cache.", evicted_key)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            bundle = ModelFactory.load(
                model_config=model_cfg,
                checkpoint_path=ckpt_path,
                device_preference=self.config.device,
                mode="infer",
                cache_dir=self.config.paths.pretrained_cache_dir,
            )
            translator = Translator(bundle=bundle, default_decoding=model_cfg.decoding)
            self._cache[key] = translator
            return key, translator

    def preload_default(self) -> None:
        """Optionally warm up the default model during FastAPI startup."""
        if not self.config.serving.preload_default_model:
            return
        try:
            key, _ = self.get_translator(self.default_model_key)
            logger.info("Preloaded default serving model '%s'.", key)
        except Exception as exc:
            logger.warning("Could not preload default model on startup: %s", exc)

    def unload_all(self) -> None:
        """Release all loaded models and clear GPU memory on shutdown."""
        with self._lock:
            self._cache.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def list_available_models(self) -> list[ModelInfo]:
        """Return discoverable baseline, production, and registered fine-tuned models."""
        loaded = set(self.loaded_model_keys())
        items: list[ModelInfo] = [
            ModelInfo(
                model_key=self.config.serving.baseline_model_key,
                display_name=f"Pretrained baseline — {self.config.model.pretrained_name_or_path}",
                model_short_name=self.config.model.short_name,
                pretrained_name_or_path=self.config.model.pretrained_name_or_path,
                adapter=self.config.model.adapter,
                mode="pretrained_baseline",
                promoted=False,
                loaded=self.config.serving.baseline_model_key in loaded,
            )
        ]

        prod_dir = self.config.paths.production_dir / "current"
        prod_run_id = self.registry.get_production_run_id()
        if prod_dir.exists() or prod_run_id is not None:
            prod_rec = self.registry.get_run("production")
            items.append(
                ModelInfo(
                    model_key="production",
                    display_name="Fine-tuned — Production",
                    model_short_name=prod_rec.model_short_name if prod_rec else self.config.model.short_name,
                    pretrained_name_or_path=(
                        prod_rec.pretrained_name_or_path
                        if prod_rec
                        else self.config.model.pretrained_name_or_path
                    ),
                    adapter=prod_rec.adapter if prod_rec else self.config.model.adapter,
                    mode=prod_rec.mode if prod_rec else "production",
                    promoted=True,
                    loaded="production" in loaded,
                    val_metrics=prod_rec.val_metrics if prod_rec else {},
                    test_metrics=prod_rec.test_metrics if prod_rec else {},
                )
            )

        for rec in self.registry.list_runs(status="completed"):
            if rec.mode not in {"full", "lora"} or not rec.best_checkpoint_dir:
                continue
            if not Path(rec.best_checkpoint_dir).is_dir():
                continue
            items.append(
                ModelInfo(
                    model_key=rec.run_id,
                    display_name=f"Fine-tuned — {rec.run_id}",
                    model_short_name=rec.model_short_name,
                    pretrained_name_or_path=rec.pretrained_name_or_path,
                    adapter=rec.adapter,
                    mode=rec.mode,
                    promoted=rec.promoted,
                    loaded=rec.run_id in loaded,
                    val_metrics=rec.val_metrics,
                    test_metrics=rec.test_metrics,
                )
            )
        return items
