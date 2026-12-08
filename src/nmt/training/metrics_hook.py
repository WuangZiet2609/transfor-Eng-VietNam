"""Generation-based validation metric hook (`SacreBLEU` & `chrF2++`) for Seq2SeqTrainer."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from transformers import EvalPrediction, PreTrainedTokenizerBase

from nmt.evaluation.metrics import compute_corpus_metrics
from nmt.models.base import BaseModelAdapter


def build_compute_metrics_fn(
    tokenizer: PreTrainedTokenizerBase,
    adapter: BaseModelAdapter,
    sacrebleu_tokenize: str = "13a",
) -> Callable[[EvalPrediction | tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Build a `compute_metrics` callback decoding generated IDs and -100-masked labels."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def compute_metrics(eval_preds: EvalPrediction | tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        if isinstance(eval_preds, tuple):
            preds, labels = eval_preds
        else:
            preds, labels = eval_preds.predictions, eval_preds.label_ids

        if isinstance(preds, tuple):
            preds = preds[0]

        preds_arr = np.asarray(preds)
        labels_arr = np.asarray(labels)

        # Guard against negative/masked token IDs before batch decoding
        preds_arr = np.where(preds_arr != -100, preds_arr, pad_id)
        labels_arr = np.where(labels_arr != -100, labels_arr, pad_id)

        decoded_preds = tokenizer.batch_decode(preds_arr, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels_arr, skip_special_tokens=True)

        cleaned_preds = adapter.clean_decoded_output(decoded_preds)
        cleaned_labels = adapter.clean_decoded_output(decoded_labels)

        scores = compute_corpus_metrics(
            hypotheses=cleaned_preds,
            references=cleaned_labels,
            sacrebleu_tokenize=sacrebleu_tokenize,
            compute_chrf=True,
            compute_ter=False,
        )

        gen_lengths = [int(np.count_nonzero(row != pad_id)) for row in preds_arr]
        avg_gen_len = round(float(np.mean(gen_lengths)), 2) if gen_lengths else 0.0

        return {
            "bleu": float(scores["bleu"]),
            "chrf": float(scores.get("chrf", 0.0)),
            "gen_len": avg_gen_len,
        }

    return compute_metrics
