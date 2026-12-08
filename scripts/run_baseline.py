#!/usr/bin/env python3
"""Translate English with a pretrained model and record the inputs and outputs."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import TextIO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = (
    "Good morning. How are you today?",
    "I would like a cup of coffee, please.",
    "Machine translation helps people communicate across languages.",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pretrained English-to-Vietnamese translation.")
    parser.add_argument("texts", nargs="*", help="English sentences. Quote each sentence separately.")
    parser.add_argument("--device", choices=("cpu", "auto", "cuda", "mps"), default="cpu")
    parser.add_argument(
        "--model-config", type=Path, default=PROJECT_ROOT / "configs/models/opus_mt_en_vi.yaml"
    )
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "baocao.txt")
    args = parser.parse_args()
    texts = args.texts or EXAMPLES
    if any(not text.strip() for text in texts):
        parser.error("English sentences must not be empty.")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("a", encoding="utf-8", buffering=1) as report:
        status = run_baseline(args, texts, report)
    print(f"Báo cáo được ghi vào {args.report.resolve()}")
    return status


def run_baseline(args: argparse.Namespace, texts: list[str] | tuple[str, ...], report: TextIO) -> int:
    def record(message: str) -> None:
        print(message, file=report)
        print(message, flush=True)

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    started = perf_counter()
    if report.tell():
        print(file=report)
    record("BÁO CÁO DỊCH ANH → VIỆT BẰNG MÔ HÌNH GỐC")
    record(f"Bắt đầu lúc {datetime.now():%d/%m/%Y %H:%M:%S}")
    record("\n1. Gọi mô hình")
    record(f"   Đọc cấu hình {args.model_config.name}.")

    try:
        # MarianMT ships PyTorch weights. Skip the Hub's background conversion request.
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        from nmt.config.loader import load_config
        from nmt.inference.translator import Translator
        from nmt.models.factory import ModelFactory

        config = load_config([args.model_config], base_config=PROJECT_ROOT / "configs/base.yaml")
        record(f"   Mô hình sử dụng = {config.model.pretrained_name_or_path}")
        record(f"   Kiến trúc = {config.model.adapter}")
        record(f"   Gọi ModelFactory.load ở chế độ dịch (infer) với thiết bị yêu cầu {args.device.upper()}.")

        record("\n2. Nạp mô hình")
        cache_dir = PROJECT_ROOT / config.paths.pretrained_cache_dir
        record(f"   Nạp tokenizer và trọng số mô hình qua thư mục lưu {cache_dir}.")
        load_started = perf_counter()
        bundle = ModelFactory.load(
            model_config=config.model,
            device_preference=args.device,
            mode="infer",
            cache_dir=cache_dir,
        )
        translator = Translator(bundle)
        record(f"   Nạp xong trên {bundle.device} sau {perf_counter() - load_started:.2f} giây.")

        record("\n3. Truyền câu tiếng Anh và dịch sang tiếng Việt")
        record("   Tokenizer chuyển câu thành token. Mô hình sinh token tiếng Việt, rồi giải mã thành văn bản.")
        for index, source in enumerate(texts, start=1):
            record(f"\n   Câu {index}")
            record(f"   Đầu vào (EN)  = {source}")
            result = translator.translate(source)
            record(f"   Đầu ra  (VI)  = {result.translated_text}")
            record(f"   Thời gian dịch = {result.latency_ms:.1f} ms")
    except KeyboardInterrupt:
        record(f"\nĐã dừng theo yêu cầu sau {perf_counter() - started:.2f} giây.")
        return 130
    except Exception as exc:
        record(f"\nChạy thất bại sau {perf_counter() - started:.2f} giây ({type(exc).__name__})")
        record(str(exc))
        return 1

    record(f"\nHoàn thành {len(texts)}/{len(texts)} câu trong {perf_counter() - started:.2f} giây.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
