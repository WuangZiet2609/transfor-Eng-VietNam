"""Stateless corpus and sentence-level NMT evaluation metrics (SacreBLEU, chrF2++, TER, optional semantic)."""

from __future__ import annotations

from typing import Any

import sacrebleu

from nmt.utils.logging import get_logger

logger = get_logger(__name__)


def compute_sentence_chrf(hypothesis: str, reference: str) -> float:
    """Compute sentence-level chrF2++ score (0-100) for qualitative ranking and error analysis."""
    metric = sacrebleu.metrics.CHRF(word_order=2)
    return round(float(metric.sentence_score(hypothesis, [reference]).score), 4)


def compute_corpus_metrics(
    hypotheses: list[str],
    references: list[str],
    sources: list[str] | None = None,
    sacrebleu_tokenize: str = "13a",
    compute_chrf: bool = True,
    compute_ter: bool = True,
    compute_bertscore: bool = False,
    bertscore_model: str = "xlm-roberta-base",
    compute_comet: bool = False,
    comet_model: str = "Unbabel/wmt22-comet-da",
) -> dict[str, Any]:
    """Compute standardized corpus metrics plus exact SacreBLEU signatures for reproducibility."""
    if len(hypotheses) != len(references):
        raise ValueError(
            f"Length mismatch: hypotheses ({len(hypotheses)}) != references ({len(references)})"
        )
    if not hypotheses:
        return {"num_samples": 0, "bleu": 0.0, "chrf": 0.0, "ter": 0.0}

    bleu_metric = sacrebleu.metrics.BLEU(tokenize=sacrebleu_tokenize)
    bleu_res = bleu_metric.corpus_score(hypotheses, [references])

    results: dict[str, Any] = {
        "num_samples": len(hypotheses),
        "bleu": round(float(bleu_res.score), 4),
        "bleu_bp": round(float(bleu_res.bp), 4),
        "bleu_precisions": [round(float(p), 4) for p in bleu_res.precisions],
        "bleu_signature": str(bleu_metric.get_signature()),
    }

    if compute_chrf:
        chrf_metric = sacrebleu.metrics.CHRF(word_order=2)
        chrf_res = chrf_metric.corpus_score(hypotheses, [references])
        results["chrf"] = round(float(chrf_res.score), 4)
        results["chrf_signature"] = str(chrf_metric.get_signature())

    if compute_ter:
        ter_metric = sacrebleu.metrics.TER()
        ter_res = ter_metric.corpus_score(hypotheses, [references])
        results["ter"] = round(float(ter_res.score), 4)
        results["ter_signature"] = str(ter_metric.get_signature())

    if compute_bertscore:
        try:
            from bert_score import score as bert_score_fn

            _, _, f1 = bert_score_fn(
                hypotheses,
                references,
                model_type=bertscore_model,
                lang="vi",
                verbose=False,
            )
            results["bertscore_f1"] = round(float(f1.mean().item()) * 100.0, 4)
            results["bertscore_model"] = bertscore_model
        except ImportError:
            logger.warning("Skipping BERTScore: optional package `bert-score` is not installed.")

    if compute_comet:
        if sources is None or len(sources) != len(hypotheses):
            logger.warning("Skipping COMET: source sentences are required and must match hypotheses.")
        else:
            try:
                from comet import download_model, load_from_checkpoint

                ckpt_path = download_model(comet_model)
                model = load_from_checkpoint(ckpt_path)
                comet_inputs = [
                    {"src": s, "mt": h, "ref": r}
                    for s, h, r in zip(sources, hypotheses, references, strict=True)
                ]
                comet_out = model.predict(comet_inputs, batch_size=16, progress_bar=False)
                results["comet"] = round(float(comet_out.system_score) * 100.0, 4)
                results["comet_model"] = comet_model
            except ImportError:
                logger.warning("Skipping COMET: optional package `unbabel-comet` is not installed.")

    return results
