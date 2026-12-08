"""Hierarchical YAML configuration loader with dot-notation CLI override support."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from nmt.config.schemas import AppConfig


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _coerce_value(raw_value: str) -> Any:
    """Parse CLI scalar/list override strings via YAML safe loader with sci-notation float support."""
    parsed = yaml.safe_load(raw_value)
    if isinstance(parsed, str):
        # PyYAML 1.1 treats scientific notation without a decimal point (e.g., `2e-5`) as str
        try:
            if any(ch in raw_value.lower() for ch in ("e+", "e-")):
                return float(raw_value)
        except ValueError:
            pass
    return parsed


def parse_cli_overrides(overrides: Iterable[str] | None) -> dict[str, Any]:
    """Convert dot-notation overrides like ['train.learning_rate=2e-5'] into nested dicts."""
    result: dict[str, Any] = {}
    if not overrides:
        return result

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format: key.subkey=value")
        key_path, raw_val = item.split("=", 1)
        keys = [part.strip() for part in key_path.split(".") if part.strip()]
        if not keys:
            raise ValueError(f"Invalid empty key in override '{item}'")

        cursor = result
        for part in keys[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[keys[-1]] = _coerce_value(raw_val.strip())
    return result


def load_yaml_file(path: Path | str) -> dict[str, Any]:
    """Read a YAML configuration file and guarantee a dictionary output."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as fh:
        content = yaml.safe_load(fh)
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ValueError(f"Expected YAML mapping in {file_path}, got {type(content).__name__}")
    return content


def load_config(
    config_paths: Iterable[Path | str] | None = None,
    overrides: Iterable[str] | None = None,
    base_config: Path | str | None = Path("configs/base.yaml"),
) -> AppConfig:
    """Load and merge base YAML, profile YAMLs, and CLI overrides into validated AppConfig."""
    merged: dict[str, Any] = {}

    paths_to_load: list[Path] = []
    if base_config is not None:
        base_path = Path(base_config)
        if base_path.exists():
            paths_to_load.append(base_path)

    if config_paths:
        for cfg_path in config_paths:
            path_obj = Path(cfg_path)
            if path_obj not in paths_to_load:
                paths_to_load.append(path_obj)

    for path_obj in paths_to_load:
        merged = deep_merge(merged, load_yaml_file(path_obj))

    if overrides:
        merged = deep_merge(merged, parse_cli_overrides(overrides))

    return AppConfig.model_validate(merged)


def save_resolved_config(config: AppConfig, output_path: Path | str) -> Path:
    """Persist a resolved AppConfig snapshot as clean YAML for run reproducibility."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serializable = config.model_dump(mode="json")
    with target.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(serializable, fh, sort_keys=False, allow_unicode=True)
    return target
