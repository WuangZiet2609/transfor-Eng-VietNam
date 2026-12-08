"""Paired bootstrap resampling significance test comparing candidate vs. baseline translations."""

from __future__ import annotations

from typing import Any

import numpy as np
import sacrebleu


def run_paired_bootstrap_test(
    baseline_hypotheses: list[str],
    candidate_hypotheses: list[str],
    references: list[str],
    n_resamples: int = 1000,
    seed: int = 42,
    sacrebleu_tokenize: str = "13a",
) -> dict[str, Any]:
    """Perform paired bootstrap resampling for BLEU and chrF2++ deltas with 95% CIs and p-values."""
    n = len(references)
    if not (len(baseline_hypotheses) == len(candidate_hypotheses) == n):
        raise ValueError("baseline, candidate, and reference lists must have identical lengths.")
    if n == 0:
        return {"error": "empty_corpus"}

    bleu_metric = sacrebleu.metrics.BLEU(tokenize=sacrebleu_tokenize)
    chrf_metric = sacrebleu.metrics.CHRF(word_order=2)

    base_bleu = float(bleu_metric.corpus_score(baseline_hypotheses, [references]).score)
    cand_bleu = float(bleu_metric.corpus_score(candidate_hypotheses, [references]).score)
    obs_bleu_delta = cand_bleu - base_bleu

    base_chrf = float(chrf_metric.corpus_score(baseline_hypotheses, [references]).score)
    cand_chrf = float(chrf_metric.corpus_score(candidate_hypotheses, [references]).score)
    obs_chrf_delta = cand_chrf - base_chrf

    # Precompute per-sentence sufficient statistics for fast paired bootstrap resampling
    base_bleu_stats = bleu_metric._extract_corpus_statistics(baseline_hypotheses, [references])
    cand_bleu_stats = bleu_metric._extract_corpus_statistics(candidate_hypotheses, [references])
    base_chrf_stats = chrf_metric._extract_corpus_statistics(baseline_hypotheses, [references])
    cand_chrf_stats = chrf_metric._extract_corpus_statistics(candidate_hypotheses, [references])

    rng = np.random.default_rng(seed)
    bleu_deltas = np.empty(n_resamples, dtype=np.float64)
    chrf_deltas = np.empty(n_resamples, dtype=np.float64)
    cand_wins_bleu = 0
    cand_wins_chrf = 0

    for i in range(n_resamples):
        indices = rng.integers(0, n, size=n)

        b_bleu = float(bleu_metric._aggregate_and_compute([base_bleu_stats[j] for j in indices]).score)
        c_bleu = float(bleu_metric._aggregate_and_compute([cand_bleu_stats[j] for j in indices]).score)
        d_bleu = c_bleu - b_bleu
        bleu_deltas[i] = d_bleu
        if d_bleu > 0:
            cand_wins_bleu += 1

        b_chrf = float(chrf_metric._aggregate_and_compute([base_chrf_stats[j] for j in indices]).score)
        c_chrf = float(chrf_metric._aggregate_and_compute([cand_chrf_stats[j] for j in indices]).score)
        d_chrf = c_chrf - b_chrf
        chrf_deltas[i] = d_chrf
        if d_chrf > 0:
            cand_wins_chrf += 1

    # One-sided bootstrap p-value testing H0: candidate <= baseline (or reverse if delta < 0)
    if obs_bleu_delta >= 0:
        p_bleu = (n_resamples - cand_wins_bleu + 1) / (n_resamples + 1)
    else:
        p_bleu = (cand_wins_bleu + 1) / (n_resamples + 1)

    if obs_chrf_delta >= 0:
        p_chrf = (n_resamples - cand_wins_chrf + 1) / (n_resamples + 1)
    else:
        p_chrf = (cand_wins_chrf + 1) / (n_resamples + 1)

    return {
        "n_samples": n,
        "n_resamples": n_resamples,
        "bleu": {
            "baseline": round(base_bleu, 4),
            "candidate": round(cand_bleu, 4),
            "delta": round(obs_bleu_delta, 4),
            "ci_95_low": round(float(np.percentile(bleu_deltas, 2.5)), 4),
            "ci_95_high": round(float(np.percentile(bleu_deltas, 97.5)), 4),
            "p_value": round(float(p_bleu), 5),
            "significant_at_0_05": bool(p_bleu < 0.05),
        },
        "chrf": {
            "baseline": round(base_chrf, 4),
            "candidate": round(cand_chrf, 4),
            "delta": round(obs_chrf_delta, 4),
            "ci_95_low": round(float(np.percentile(chrf_deltas, 2.5)), 4),
            "ci_95_high": round(float(np.percentile(chrf_deltas, 97.5)), 4),
            "p_value": round(float(p_chrf), 5),
            "significant_at_0_05": bool(p_chrf < 0.05),
        },
    }
