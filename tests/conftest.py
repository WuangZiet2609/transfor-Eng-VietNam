"""Shared pytest fixtures: tiny offline Seq2Seq model, synthetic En-Vi corpora, and isolated temp paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from nmt.config.schemas import AppConfig, ModelConfig, PathsConfig
from nmt.models.adapters import get_adapter
from nmt.models.base import LoadedModelBundle

SAMPLE_EN_VI_PAIRS: list[tuple[str, str]] = [
    ("Hello world, how are you today?", "Xin chào thế giới, hôm nay bạn thế nào?"),
    ("Machine translation helps people communicate.", "Dịch máy giúp mọi người giao tiếp."),
    ("Artificial intelligence is evolving rapidly.", "Trí tuệ nhân tạo đang phát triển nhanh chóng."),
    ("Good morning, I would like a cup of coffee.", "Chào buổi sáng, tôi muốn một tách cà phê."),
    ("Vietnam has rich culture and delicious food.", "Việt Nam có nền văn hóa phong phú và ẩm thực ngon."),
    ("Learning a new language takes daily practice.", "Học một ngôn ngữ mới cần luyện tập hằng ngày."),
    ("Deep neural networks learn representations from data.", "Mạng nơ-ron sâu học biểu diễn từ dữ liệu."),
    ("The weather in Hanoi is cool in autumn.", "Thời tiết ở Hà Nội rất mát mẻ vào mùa thu."),
    ("Clean datasets improve translation accuracy significantly.", "Tập dữ liệu sạch cải thiện độ chính xác dịch đáng kể."),
    ("Please review the architecture before writing code.", "Vui lòng xem xét kiến trúc trước khi viết mã."),
    ("Software engineering values modularity and testing.", "Kỹ thuật phần mềm coi trọng tính mô-đun và kiểm thử."),
    ("Thank you very much for your kind help.", "Cảm ơn bạn rất nhiều vì sự giúp đỡ tận tình."),
]


@pytest.fixture
def temp_paths(tmp_path: Path) -> PathsConfig:
    """Isolated workspace storage roots inside pytest `tmp_path`."""
    return PathsConfig(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data/raw",
        interim_dir=tmp_path / "data/interim",
        processed_dir=tmp_path / "data/processed",
        checkpoints_dir=tmp_path / "checkpoints",
        pretrained_cache_dir=tmp_path / "checkpoints/pretrained_cache",
        checkpoints_runs_dir=tmp_path / "checkpoints/runs",
        production_dir=tmp_path / "checkpoints/production",
        experiments_dir=tmp_path / "experiments",
        experiments_runs_dir=tmp_path / "experiments/runs",
        comparisons_dir=tmp_path / "experiments/comparisons",
        registry_path=tmp_path / "experiments/registry.json",
    )


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Canonical synthetic En-Vi DataFrame for data pipeline tests."""
    rows: list[dict[str, Any]] = []
    for idx, (en, vi) in enumerate(SAMPLE_EN_VI_PAIRS):
        rows.append(
            {
                "id": f"sample_{idx}",
                "src_en": en,
                "tgt_vi": vi,
                "source_dataset": "synthetic_envi",
                "domain": "general" if idx % 2 == 0 else "tech",
                "orig_split": None,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def tiny_seq2seq_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a real, tiny local T5 model + WordLevel tokenizer with zero network dependency."""
    model_dir = tmp_path_factory.mktemp("tiny_t5_model")

    vocab_tokens = [
        "<pad>",
        "</s>",
        "<unk>",
        "en:",
        "vi:",
    ]
    seen = set(vocab_tokens)
    for en, vi in SAMPLE_EN_VI_PAIRS:
        for word in (en + " " + vi).replace(",", " ,").replace(".", " .").replace("?", " ?").split():
            if word not in seen:
                vocab_tokens.append(word)
                seen.add(word)
    vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}

    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    fast_tok.save_pretrained(str(model_dir))

    cfg = T5Config(
        vocab_size=len(vocab),
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        pad_token_id=vocab["<pad>"],
        eos_token_id=vocab["</s>"],
        decoder_start_token_id=vocab["<pad>"],
    )
    model = T5ForConditionalGeneration(cfg)
    model.save_pretrained(str(model_dir))
    return model_dir


@pytest.fixture
def tiny_model_bundle(tiny_seq2seq_dir: Path) -> LoadedModelBundle:
    """Loaded tiny CPU `LoadedModelBundle` for fast inference and API integration tests."""
    model_cfg = ModelConfig(
        short_name="tiny_envit5",
        pretrained_name_or_path=str(tiny_seq2seq_dir),
        adapter="envit5",
        src_prefix="en: ",
        tgt_prefix="vi: ",
        max_source_length=64,
        max_target_length=64,
    )
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tiny_seq2seq_dir))
    model = T5ForConditionalGeneration.from_pretrained(str(tiny_seq2seq_dir))
    model.eval()
    adapter = get_adapter(model_cfg)
    return LoadedModelBundle(
        model=model,
        tokenizer=tokenizer,
        adapter=adapter,
        device=torch.device("cpu"),
        dtype=torch.float32,
        model_config=model_cfg,
        source_path=str(tiny_seq2seq_dir),
        is_lora=False,
    )


@pytest.fixture
def tiny_app_config(temp_paths: PathsConfig, tiny_seq2seq_dir: Path) -> AppConfig:
    """AppConfig pointing to temporary storage and local tiny Seq2Seq checkpoint."""
    cfg = AppConfig(
        seed=42,
        device="cpu",
        paths=temp_paths,
        model=ModelConfig(
            short_name="tiny_envit5",
            pretrained_name_or_path=str(tiny_seq2seq_dir),
            adapter="envit5",
            src_prefix="en: ",
            tgt_prefix="vi: ",
            max_source_length=64,
            max_target_length=64,
        ),
    )
    cfg.data.name = "synthetic_envi"
    cfg.data.cache_tokenized = False
    cfg.model.decoding.max_new_tokens = 16
    cfg.model.decoding.num_beams = 1
    cfg.model.decoding.batch_size = 4
    cfg.serving.preload_default_model = False
    return cfg
