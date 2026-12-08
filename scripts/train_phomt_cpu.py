#!/usr/bin/env python3
"""Fine-tune pretrained MarianMT on a local subset of official PhoMT on CPU."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import TextIO
from uuid import uuid4

import pandas as pd
import torch
from transformers import TrainerCallback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nmt.config.loader import load_config  # noqa: E402
from nmt.data.loaders import CANONICAL_COLUMNS  # noqa: E402
from nmt.data.pipeline import DatasetPipeline  # noqa: E402
from nmt.evaluation.evaluator import BenchmarkEvaluator  # noqa: E402
from nmt.inference.translator import Translator  # noqa: E402
from nmt.models.factory import ModelFactory  # noqa: E402
from nmt.training.trainer import NMTFineTuner  # noqa: E402

PHOMT_URL = "https://huggingface.co/datasets/vinai/PhoMT"


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Giá trị phải lớn hơn 0.")
    return number


def read_phomt_subset(root: Path, limits: dict[str, int]) -> pd.DataFrame:
    """Read up to four times the requested rows from each official split for filtering."""
    detokenized = root if root.name == "detokenization" else root / "detokenization"
    prefixes = {"test": "test", "validation": "dev", "train": "train"}
    records = []
    for split, stem in prefixes.items():
        base = detokenized / stem / stem
        en_path, vi_path = base.with_suffix(".en"), base.with_suffix(".vi")
        if not en_path.is_file() or not vi_path.is_file():
            raise FileNotFoundError(f"Cần hai tệp {en_path} và {vi_path}. Nguồn tải {PHOMT_URL}")
        with en_path.open(encoding="utf-8-sig") as en_file, vi_path.open(encoding="utf-8-sig") as vi_file:
            pairs = islice(zip(en_file, vi_file, strict=True), 4 * limits[split])
            for index, (en, vi) in enumerate(pairs, start=1):
                records.append((f"phomt_{split}_{index}", en.strip(), vi.strip(), "PhoMT", "general", split))
    return pd.DataFrame(records, columns=CANONICAL_COLUMNS)


class TrainingReport(TrainerCallback):
    def __init__(self, file: TextIO) -> None:
        self.file = file

    def write(self, message: str) -> None:
        print(message, file=self.file)
        print(message, flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        labels = {
            "loss": "train loss",
            "learning_rate": "learning rate",
            "eval_loss": "val loss",
            "eval_bleu": "val BLEU",
            "eval_chrf": "val chrF2++",
        }
        if logs:
            entries = [f"{label}={logs[key]:.6g}" for key, label in labels.items() if key in logs]
            if entries:
                self.write(f"   Bước {state.global_step} | " + " | ".join(entries))


def run_training(args: argparse.Namespace, report: TrainingReport) -> None:
    run_id = f"phomt_cpu_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    limits = {"train": args.train_samples, "validation": args.val_samples, "test": args.test_samples}
    config = load_config(
        [PROJECT_ROOT / "configs/data/phomt_envi.yaml", PROJECT_ROOT / "configs/models/opus_mt_en_vi.yaml"],
        base_config=PROJECT_ROOT / "configs/base.yaml",
        overrides=[
            "device=cpu",
            f"data.name={run_id}",
            "data.source_type=parallel_txt",
            "data.num_proc=1",
            f"data.splitting.max_train_samples={args.train_samples}",
            f"data.splitting.max_val_samples={args.val_samples}",
            f"data.splitting.max_test_samples={args.test_samples}",
            "data.splitting.num_probe_samples=1",
            "model.max_source_length=96",
            "model.max_target_length=96",
            "model.decoding.max_new_tokens=96",
            "model.decoding.num_beams=1",
            "model.decoding.batch_size=4",
            "train.mode=full",
            f"train.num_train_epochs={args.epochs}",
            "train.warmup_ratio=0",
            "train.per_device_train_batch_size=2",
            "train.per_device_eval_batch_size=2",
            "train.gradient_accumulation_steps=4",
            "train.eval_num_beams=1",
            "train.logging_steps=5",
            "train.fp16=false",
            "train.bf16=false",
            "eval.profile_latency=false",
            "eval.run_significance_test=false",
            "eval.compute_ter=false",
        ],
    )
    torch.set_num_threads(args.threads)
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

    report.write(f"Mã lần chạy = {run_id}")
    report.write("\n1. Chuẩn bị dữ liệu PhoMT")
    report.write("   PhoMT gốc có khoảng 3,02 triệu cặp câu Anh–Việt.")
    report.write(f"   Nguồn = {PHOMT_URL}")
    report.write(f"   Thư mục dữ liệu = {args.data_dir.resolve()}")
    report.write("   Đọc tối đa 4 lần số mẫu cần từ đầu từng tập chính thức, sau đó làm sạch,")
    report.write(f"   lọc trùng và lấy mẫu với seed {config.seed} trong từng tập.")
    report.write("   Cặp câu minh họa định dạng = I live in Vietnam. → Tôi sống ở Việt Nam.")
    raw = read_phomt_subset(args.data_dir, limits)
    missing = [split for split in limits if split not in raw["orig_split"].values]
    if missing:
        raise ValueError(f"Các tập PhoMT sau không có dữ liệu: {', '.join(missing)}")
    manifest = DatasetPipeline(config).run(raw_df=raw)
    for split, limit in limits.items():
        candidates = int(raw["orig_split"].eq(split).sum())
        used = manifest["splits"][split]["rows"]
        report.write(f"   {split}: đọc {candidates} cặp, giữ {used} cặp (mục tiêu tối đa {limit}).")
        if not used:
            raise ValueError(f"Tập {split} trống sau khi lọc dữ liệu.")
        origins = pd.read_parquet(manifest["splits"][split]["path"], columns=["orig_split"])
        if not origins["orig_split"].eq(split).all():
            raise ValueError(f"Không đủ cặp câu từ tập PhoMT {split} chính thức sau khi lọc.")
    report.write(f"   Mã SHA-256 của các tập đã xử lý = {manifest['dataset_fingerprint']}")

    report.write("\n2. Nạp mô hình gốc và thiết lập huấn luyện")
    report.write(f"   Mô hình = {config.model.pretrained_name_or_path} (MarianMT)")
    report.write("   ModelFactory gọi from_pretrained để nạp tokenizer và trọng số đã huấn luyện.")
    loading_started = perf_counter()
    bundle = ModelFactory.load(
        model_config=config.model,
        device_preference=config.device,
        mode="train",
        cache_dir=config.paths.pretrained_cache_dir,
    )
    architecture = bundle.model.config
    report.write(
        f"   Transformer encoder–decoder, {architecture.encoder_layers} lớp encoder, "
        f"{architecture.decoder_layers} lớp decoder và embedding {architecture.d_model} chiều."
    )
    report.write(f"   Nạp xong trên {bundle.device} trong {perf_counter() - loading_started:.2f} giây.")
    report.write("   Câu Anh có nhãn >>vie<< làm đầu vào. Bản dịch Việt được token hóa làm nhãn.")
    report.write("   Full fine-tune tính loss theo token nhãn, lan truyền ngược và cập nhật các trọng số có thể học.")
    report.write(
        f"   CPU float32, {args.threads} luồng PyTorch, {args.epochs} epoch, "
        f"learning rate {config.train.learning_rate:g}."
    )
    report.write("   Batch 2, tích lũy gradient 4 batch, giới hạn 96 token cho đầu vào và nhãn.")
    report.write("   train cập nhật trọng số, validation theo dõi và chọn checkpoint theo BLEU,")
    report.write("   test dùng để so sánh hai mô hình với cùng cấu hình sinh bản dịch.")

    evaluator = BenchmarkEvaluator(config)
    report.write("\n3. Đánh giá MarianMT gốc trên test")
    baseline = evaluator.evaluate(tag="phomt_cpu_baseline", translator=Translator(bundle))
    report.write(f"   BLEU = {baseline['metrics']['bleu']:.4f} | chrF2++ = {baseline['metrics']['chrf']:.4f}")

    report.write("\n4. Huấn luyện tiếp trên CPU")
    started = perf_counter()
    result = NMTFineTuner(config).run(run_id=run_id, bundle=bundle, extra_callbacks=[report])
    del bundle
    validation = result["val_metrics"]
    report.write(f"   Hoàn thành {result['global_step']} bước cập nhật trong {perf_counter() - started:.2f} giây.")
    report.write(f"   Train loss trung bình = {result['train_loss']:.4f}")
    report.write(
        f"   Validation của checkpoint tốt nhất | loss = {validation['loss']:.4f} | "
        f"BLEU = {validation['bleu']:.4f} | chrF2++ = {validation['chrf']:.4f}"
    )
    report.write(f"   Checkpoint đã lưu = {result['best_checkpoint_dir']}")
    report.write(f"   Nhật ký chi tiết = {Path(result['experiment_dir']) / 'train_metrics.jsonl'}")

    report.write("\n5. Đánh giá checkpoint đã fine-tune trên cùng tập test")
    tuned = evaluator.evaluate(run_id=run_id)
    for metric, label in (("bleu", "BLEU"), ("chrf", "chrF2++")):
        before = baseline["metrics"][metric]
        after = tuned["metrics"][metric]
        report.write(f"   {label} | trước = {before:.4f} | sau = {after:.4f} | chênh lệch = {after - before:+.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/raw/PhoMT")
    parser.add_argument("--train-samples", type=positive_int, default=200)
    parser.add_argument("--val-samples", type=positive_int, default=30)
    parser.add_argument("--test-samples", type=positive_int, default=50)
    parser.add_argument("--epochs", type=positive_int, default=1)
    parser.add_argument("--threads", type=positive_int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "baocao.txt")
    args = parser.parse_args()

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("a", encoding="utf-8", buffering=1) as file:
        report = TrainingReport(file)
        report.write(f"\nFINE-TUNE MARIANMT TRÊN PHOMT BẰNG CPU | {datetime.now():%d/%m/%Y %H:%M:%S}")
        try:
            run_training(args, report)
        except KeyboardInterrupt:
            report.write("\nTrạng thái = Đã dừng theo yêu cầu.")
            return 130
        except Exception as exc:
            report.write(f"\nTrạng thái = Lỗi ({type(exc).__name__}) {exc}")
            return 1
        report.write("\nTrạng thái = Hoàn tất huấn luyện và so sánh trên test.")
    print(f"Báo cáo được ghi thêm vào {args.report.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
