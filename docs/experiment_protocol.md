# English–Vietnamese Neural Machine Translation (En–Vi NMT) — Experiment Protocol

This document standardizes how experiments are executed, compared, and promoted so all reported results are fair, reproducible, and auditable.

## 1. Reproducibility Requirements
- Every experiment MUST start from a versioned dataset created by `scripts/prepare_data.py` with a recorded `dataset_fingerprint` in `data/processed/<dataset>/data_manifest.json`.
- Fix global seed (`seed: 42` in `configs/base.yaml`) across splits, training, and bootstrap significance testing.
- Never edit `config_resolved.yaml` or `run_metadata.json` inside `experiments/runs/<run_id>/` after run creation.

## 2. Standard Experimental Progression

### Phase A — Zero-Shot Pretrained Baselines
Evaluate every candidate pretrained architecture on the exact same held-out test split and `DecodingConfig` (`num_beams=4`, `length_penalty=1.0`, `no_repeat_ngram_size=3`):

```bash
python3 scripts/evaluate.py \
  --data-config configs/data/iwslt15_envi.yaml \
  --model-config configs/models/envit5_base.yaml \
  --eval-config configs/evaluation/standard_eval.yaml \
  --tag baseline
```

Record the resulting `predictions.jsonl` path to use as `--baseline-preds` in paired significance tests.

### Phase B — Controlled Fine-Tuning (Full & LoRA)
- **Full Fine-Tuning** (`configs/training/full_finetune.yaml`): Compact models (`Helsinki-NLP/opus-mt-en-vi`, `VietAI/envit5-translation`).
- **LoRA Fine-Tuning** (`configs/training/lora_finetune.yaml`): Larger models (`facebook/nllb-200-distilled-600M`) or consumer VRAM budgets.
- Keep effective batch size constant (`per_device_train_batch_size * gradient_accumulation_steps = 32` or `64`) when comparing across GPUs.

### Phase C — Held-Out Evaluation & Statistical Significance
Evaluate each fine-tuned run using `--baseline-preds` so `BenchmarkEvaluator` automatically runs paired bootstrap resampling (1,000 resamples) and extracts top improved/regressed translations:

```bash
python3 scripts/evaluate.py \
  --run-id <FINETUNED_RUN_ID> \
  --data-config configs/data/iwslt15_envi.yaml \
  --eval-config configs/evaluation/standard_eval.yaml \
  --baseline-preds experiments/runs/<BASELINE_RUN_ID>/eval/iwslt15_envi_test/predictions.jsonl
```

### Phase D — Cross-Run Comparison & Promotion
Generate the leaderboard and promote only a statistically verified model:

```bash
python3 scripts/compare_runs.py --all-evaluated --baseline-run-id <BASELINE_RUN_ID>
python3 scripts/promote_model.py --run-id <BEST_RUN_ID>
```

## 3. Reporting Checklist
For any academic report or project presentation, report:
1. Dataset name, raw vs. cleaned row counts, split sizes, and `dataset_fingerprint`.
2. Exact SacreBLEU signature (`metrics.json -> metrics.bleu_signature`).
3. Corpus `SacreBLEU`, `chrF2++`, `TER` (plus optional `BERTScore`/`COMET`).
4. Paired bootstrap ΔBLEU, 95% confidence interval, and $p$-value vs. pretrained baseline.
5. Length-bucket breakdown (`short`, `medium`, `long`, `very_long`) and latency (`p50`/`p95` ms).
6. Qualitative error analysis examples covering improvements and remaining failure modes.
