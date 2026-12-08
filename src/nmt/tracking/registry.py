"""Centralized crash-safe experiment ledger (`experiments/registry.json`)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from nmt.utils.io import atomic_write_json, read_json


class RunRecord(BaseModel):
    """Schema describing a registered training or evaluation run."""

    run_id: str
    mode: str = "full"
    status: str = "running"
    model_short_name: str
    pretrained_name_or_path: str
    adapter: str
    dataset_name: str
    dataset_fingerprint: str | None = None
    tag: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    experiment_dir: str
    checkpoint_dir: str | None = None
    best_checkpoint_dir: str | None = None
    is_lora: bool = False
    val_metrics: dict[str, Any] = Field(default_factory=dict)
    test_metrics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    promoted: bool = False


class ExperimentRegistry:
    """Atomic CRUD interface over `experiments/registry.json`."""

    def __init__(self, registry_path: Path | str = Path("experiments/registry.json")) -> None:
        self.registry_path = Path(registry_path)

    def _load_raw(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {
                "schema_version": "1.0",
                "updated_at": None,
                "production_run_id": None,
                "runs": {},
            }
        data = read_json(self.registry_path)
        data.setdefault("schema_version", "1.0")
        data.setdefault("runs", {})
        data.setdefault("production_run_id", None)
        return data

    def _save_raw(self, data: dict[str, Any]) -> None:
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(self.registry_path, data)

    def register_run(self, record: RunRecord) -> RunRecord:
        """Insert or replace a run record in the registry."""
        data = self._load_raw()
        record.updated_at = datetime.now(timezone.utc).isoformat()
        data["runs"][record.run_id] = record.model_dump(mode="json")
        self._save_raw(data)
        return record

    def update_run(self, run_id: str, **updates: Any) -> RunRecord:
        """Partially update an existing run record."""
        data = self._load_raw()
        if run_id not in data["runs"]:
            raise KeyError(f"Run ID '{run_id}' not found in registry: {self.registry_path}")
        entry = data["runs"][run_id]
        entry.update(updates)
        entry["updated_at"] = datetime.now(timezone.utc).isoformat()
        validated = RunRecord.model_validate(entry)
        data["runs"][run_id] = validated.model_dump(mode="json")
        self._save_raw(data)
        return validated

    def record_eval_metrics(
        self,
        run_id: str,
        split_name: str,
        metrics: dict[str, Any],
    ) -> RunRecord:
        """Attach evaluation results for a split (e.g., `test` or `validation`) to a run."""
        data = self._load_raw()
        if run_id not in data["runs"]:
            raise KeyError(f"Run ID '{run_id}' not found in registry: {self.registry_path}")
        entry = data["runs"][run_id]
        entry.setdefault("test_metrics", {})[split_name] = metrics
        entry["updated_at"] = datetime.now(timezone.utc).isoformat()
        validated = RunRecord.model_validate(entry)
        data["runs"][run_id] = validated.model_dump(mode="json")
        self._save_raw(data)
        return validated

    def mark_promoted(self, run_id: str) -> RunRecord:
        """Mark a single run as the active production model."""
        data = self._load_raw()
        if run_id not in data["runs"]:
            raise KeyError(f"Run ID '{run_id}' not found in registry: {self.registry_path}")
        for rid, entry in data["runs"].items():
            entry["promoted"] = rid == run_id
        data["production_run_id"] = run_id
        data["runs"][run_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
        validated = RunRecord.model_validate(data["runs"][run_id])
        self._save_raw(data)
        return validated

    def get_run(self, run_id: str) -> RunRecord | None:
        """Retrieve a run record by exact ID or alias (`production`)."""
        data = self._load_raw()
        if run_id == "production":
            prod_id = data.get("production_run_id")
            if not prod_id:
                return None
            run_id = prod_id
        raw = data["runs"].get(run_id)
        return RunRecord.model_validate(raw) if raw else None

    def get_production_run_id(self) -> str | None:
        """Return currently promoted production run ID, if any."""
        return self._load_raw().get("production_run_id")

    def list_runs(
        self,
        status: str | None = None,
        only_evaluated: bool = False,
        sort_by_metric: str | None = "bleu",
        split_name: str = "test",
    ) -> list[RunRecord]:
        """List registered runs with optional filtering and metric leaderboard sorting."""
        data = self._load_raw()
        records = [RunRecord.model_validate(v) for v in data["runs"].values()]
        if status is not None:
            records = [r for r in records if r.status == status]
        if only_evaluated:
            records = [r for r in records if bool(r.test_metrics)]

        if sort_by_metric:
            def _score(rec: RunRecord) -> float:
                split_res = rec.test_metrics.get(split_name) or {}
                if sort_by_metric in split_res and isinstance(split_res[sort_by_metric], (int, float)):
                    return float(split_res[sort_by_metric])
                val_score = rec.val_metrics.get(sort_by_metric)
                return float(val_score) if isinstance(val_score, (int, float)) else -1.0

            records.sort(key=_score, reverse=True)
        else:
            records.sort(key=lambda r: r.created_at, reverse=True)

        return records
