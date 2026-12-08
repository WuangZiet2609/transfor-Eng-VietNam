"""Unit tests for hierarchical YAML config loading, CLI overrides, and Pydantic validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from nmt.config.loader import load_config, parse_cli_overrides, save_resolved_config


def test_parse_cli_overrides_nested_types() -> None:
    parsed = parse_cli_overrides(
        [
            "train.learning_rate=2e-5",
            "train.num_train_epochs=3",
            "model.lora.enabled=true",
            "model.decoding.num_beams=5",
        ]
    )
    assert parsed["train"]["learning_rate"] == pytest.approx(2e-5)
    assert parsed["train"]["num_train_epochs"] == 3
    assert parsed["model"]["lora"]["enabled"] is True
    assert parsed["model"]["decoding"]["num_beams"] == 5


def test_parse_cli_overrides_rejects_malformed() -> None:
    with pytest.raises(ValueError, match="Expected format"):
        parse_cli_overrides(["missing_equals_sign"])


def test_load_config_merges_yaml_and_overrides(tmp_path: Path) -> None:
    base_yaml = tmp_path / "base.yaml"
    base_yaml.write_text("seed: 123\ndevice: cpu\n", encoding="utf-8")

    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text("model:\n  short_name: opus_mt\n  adapter: marian\n", encoding="utf-8")

    cfg = load_config(
        config_paths=[model_yaml],
        overrides=["train.mode=lora", "train.learning_rate=1e-4"],
        base_config=base_yaml,
    )
    assert cfg.seed == 123
    assert cfg.device == "cpu"
    assert cfg.model.short_name == "opus_mt"
    assert cfg.model.adapter == "marian"
    assert cfg.train.mode == "lora"
    assert cfg.model.lora.enabled is True
    assert cfg.train.learning_rate == pytest.approx(1e-4)

    snap_path = save_resolved_config(cfg, tmp_path / "resolved.yaml")
    reloaded = load_config(config_paths=[snap_path], base_config=None)
    assert reloaded.model.short_name == "opus_mt"
    assert reloaded.train.mode == "lora"


def test_invalid_split_ratios_raise_validation_error(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "data:\n  splitting:\n    train_ratio: 0.7\n    val_ratio: 0.1\n    test_ratio: 0.1\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="sum to 1.0"):
        load_config(config_paths=[bad_yaml], base_config=None)
