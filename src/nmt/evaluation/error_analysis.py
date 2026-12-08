"""Slice-based evaluation (length buckets & domains) and qualitative En-Vi error analysis."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from nmt.config.schemas import EvalConfig
from nmt.evaluation.metrics import compute_corpus_metrics, compute_sentence_chrf

_REPEAT_NGRAM_RE = re.compile(r"\b(\w+(?:\s+\w+){1,3})\s+\1\b", flags=re.IGNORECASE | re.UNICODE)


def _diagnose_sample(src_en: str, ref_vi: str, hyp_vi: str) -> list[str]:
    """Attach lightweight heuristic error flags to guide manual linguistic review."""
    flags: list[str] = []
    hyp_clean = hyp_vi.strip()
    if not hyp_clean:
        return ["empty_output"]

    if src_en.strip().lower() == hyp_clean.lower() and len(src_en.strip()) >= 8:
        flags.append("untranslated_copy")

    ref_len = max(len(ref_vi.split()), 1)
    hyp_len = len(hyp_clean.split())
    ratio = hyp_len / ref_len
    if ratio < 0.55:
        flags.append("under_translation_omission")
    elif ratio > 1.75:
        flags.append("over_translation_hallucination")

    if _REPEAT_NGRAM_RE.search(hyp_clean):
        flags.append("repetition_loop")

    return flags


class ErrorAnalyzer:
    """Produces length-bucket/domain slice metrics and top improved/regressed/worst samples."""

    def __init__(self, eval_config: EvalConfig) -> None:
        self.eval_config = eval_config

    def analyze(
        self,
        sources: list[str],
        references: list[str],
        hypotheses: list[str],
        domains: list[str] | None = None,
        baseline_hypotheses: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run full slice and qualitative error diagnostics."""
        n = len(sources)
        if not (len(references) == len(hypotheses) == n):
            raise ValueError("sources, references, and hypotheses must have matching lengths.")

        # 1. Source length-bucket slices
        length_slices: dict[str, Any] = {}
        src_word_counts = [len(s.split()) for s in sources]
        for label, min_len, max_len in self.eval_config.length_buckets:
            indices = [i for i, wc in enumerate(src_word_counts) if min_len <= wc <= max_len]
            if not indices:
                length_slices[label] = {"num_samples": 0, "bleu": None, "chrf": None}
                continue
            sub_metrics = compute_corpus_metrics(
                hypotheses=[hypotheses[i] for i in indices],
                references=[references[i] for i in indices],
                sacrebleu_tokenize=self.eval_config.sacrebleu_tokenize,
                compute_chrf=True,
                compute_ter=False,
            )
            length_slices[label] = {
                "num_samples": len(indices),
                "bleu": sub_metrics["bleu"],
                "chrf": sub_metrics.get("chrf"),
            }

        # 2. Domain slices
        domain_slices: dict[str, Any] = {}
        if domains and len(domains) == n:
            for domain in sorted(set(domains)):
                indices = [i for i, d in enumerate(domains) if d == domain]
                sub_metrics = compute_corpus_metrics(
                    hypotheses=[hypotheses[i] for i in indices],
                    references=[references[i] for i in indices],
                    sacrebleu_tokenize=self.eval_config.sacrebleu_tokenize,
                    compute_chrf=True,
                    compute_ter=False,
                )
                domain_slices[domain] = {
                    "num_samples": len(indices),
                    "bleu": sub_metrics["bleu"],
                    "chrf": sub_metrics.get("chrf"),
                }

        # 3. Per-sentence scoring and heuristic error taxonomy
        flag_counter: Counter[str] = Counter()
        scored_rows: list[dict[str, Any]] = []
        for i in range(n):
            sent_chrf = compute_sentence_chrf(hypotheses[i], references[i])
            flags = _diagnose_sample(sources[i], references[i], hypotheses[i])
            flag_counter.update(flags)
            row: dict[str, Any] = {
                "index": i,
                "src_en": sources[i],
                "ref_vi": references[i],
                "hyp_vi": hypotheses[i],
                "sent_chrf": sent_chrf,
                "src_words": src_word_counts[i],
                "error_flags": flags,
            }
            if baseline_hypotheses is not None and len(baseline_hypotheses) == n:
                base_chrf = compute_sentence_chrf(baseline_hypotheses[i], references[i])
                row["baseline_hyp_vi"] = baseline_hypotheses[i]
                row["baseline_sent_chrf"] = base_chrf
                row["delta_chrf"] = round(sent_chrf - base_chrf, 4)
            scored_rows.append(row)

        top_k = self.eval_config.error_top_k
        worst_samples = sorted(scored_rows, key=lambda r: r["sent_chrf"])[:top_k]
        best_samples = sorted(scored_rows, key=lambda r: r["sent_chrf"], reverse=True)[:top_k]

        most_improved: list[dict[str, Any]] = []
        most_regressed: list[dict[str, Any]] = []
        if baseline_hypotheses is not None and len(baseline_hypotheses) == n:
            most_improved = sorted(scored_rows, key=lambda r: r["delta_chrf"], reverse=True)[:top_k]
            most_regressed = sorted(scored_rows, key=lambda r: r["delta_chrf"])[:top_k]

        return {
            "length_buckets": length_slices,
            "domain_slices": domain_slices,
            "heuristic_error_counts": dict(flag_counter),
            "worst_samples": worst_samples,
            "best_samples": best_samples,
            "most_improved_vs_baseline": most_improved,
            "most_regressed_vs_baseline": most_regressed,
        }
