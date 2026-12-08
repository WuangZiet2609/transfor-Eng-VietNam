"""Inference latency, throughput, peak memory, and checkpoint disk footprint profiler."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nmt.inference.translator import Translator


def _directory_size_mb(path: Path | str | None) -> float | None:
    if path is None:
        return None
    target = Path(path)
    if not target.exists():
        return None
    if target.is_file():
        return round(target.stat().st_size / (1024**2), 2)
    total = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    return round(total / (1024**2), 2)


class LatencyProfiler:
    """Profiles real-world sentence latency, throughput, VRAM/RAM footprint, and model disk size."""

    def profile(
        self,
        translator: Translator,
        sample_texts: list[str],
        warmup_samples: int = 5,
        benchmark_samples: int = 50,
        checkpoint_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Measure warmup-excluded p50/p95 latency, throughput, and peak memory."""
        if not sample_texts:
            return {"num_profiled": 0}

        warm = sample_texts[: min(warmup_samples, len(sample_texts))]
        if warm:
            translator.translate_batch(warm)

        bench = sample_texts[: min(benchmark_samples, len(sample_texts))]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        # Single-sentence latency distribution (realistic interactive app workload)
        latencies_ms: list[float] = []
        total_tgt_tokens = 0
        for text in bench:
            t0 = time.perf_counter()
            res = translator.translate(text)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_tgt_tokens += res.num_target_tokens

        # Batched throughput measurement
        batch_t0 = time.perf_counter()
        batch_results = translator.translate_batch(bench)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_elapsed_sec = max(time.perf_counter() - batch_t0, 1e-6)
        batch_tgt_tokens = sum(r.num_target_tokens for r in batch_results)

        arr = np.array(latencies_ms, dtype=np.float64)
        peak_vram_mb: float | None = None
        if torch.cuda.is_available():
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

        return {
            "num_profiled": len(bench),
            "single_latency_ms_mean": round(float(np.mean(arr)), 2),
            "single_latency_ms_p50": round(float(np.percentile(arr, 50)), 2),
            "single_latency_ms_p95": round(float(np.percentile(arr, 95)), 2),
            "single_tokens_per_sec": round(
                float(total_tgt_tokens / max(float(np.sum(arr)) / 1000.0, 1e-6)), 2
            ),
            "batch_sentences_per_sec": round(len(bench) / batch_elapsed_sec, 2),
            "batch_tokens_per_sec": round(batch_tgt_tokens / batch_elapsed_sec, 2),
            "peak_gpu_vram_mb": peak_vram_mb,
            "checkpoint_disk_mb": _directory_size_mb(checkpoint_path),
        }
