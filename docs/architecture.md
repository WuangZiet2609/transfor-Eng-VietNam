# English–Vietnamese Neural Machine Translation (En–Vi NMT) — Complete Architecture Design

> [!NOTE]
> The workspace (`/home/viet/Documents/Python/AI Nâng cao`) is currently empty and contains no requirements document. This architecture is designed around standard research and engineering requirements for an end-to-end **English–Vietnamese Neural Machine Translation** system (dataset engineering, pretrained Seq2Seq model integration, fine-tuning, rigorous evaluation, and an interactive translation application) using a **model-agnostic, dataset-agnostic, config-driven** design. Please review and confirm or adjust the open choices in **Section 11** before implementation begins.

---

## 1. Modular Project Architecture

### Architectural Principles
1. **Strict Separation of Concerns**: Data engineering, model definitions, training, inference, evaluation, experiment tracking, and serving live in isolated Python subpackages under `src/nmt/`. None of the ML core modules depend on web or UI frameworks.
2. **Configuration-Driven Reproducibility**: All dataset paths, model IDs, preprocessing thresholds, hyperparameters, decoding parameters, and serving settings live in composable YAML configs (`configs/`) validated into typed schemas (`Pydantic` / dataclasses).
3. **Model-Agnostic Adapter Pattern**: Model-specific formatting differences across En–Vi pretrained architectures (`VietAI/envit5-translation`, `Helsinki-NLP/opus-mt-en-vi`, `facebook/nllb-200-distilled-600M`, `vinai/vinai-translate-en2vi-v2`) are isolated inside `src/nmt/models/adapters.py`. Training, inference, and evaluation interact only with a unified adapter interface.
4. **Acyclic Dependency Graph (DAG)**: Dependencies flow strictly downward from orchestration/apps to core engines to foundations, preventing circular imports and allowing independent unit testing.
5. **Hardware & Deployment Portability**: Automatic device/dtype selection (`CUDA bf16/fp16`, `MPS`, `CPU`), configurable Full Fine-Tuning vs. PEFT/LoRA, and clean separation between the FastAPI inference service and frontend UI.

### Layered System Diagram

```mermaid
flowchart TD
    subgraph L4["Layer 4: Orchestration & Entrypoints"]
        SCR["scripts/ (CLI Pipelines)"]
        NB["notebooks/ (EDA & Visual Analysis)"]
    end

    subgraph L3["Layer 3: Translation Application"]
        UI["nmt.app.ui (Streamlit Web UI)"]
        API["nmt.app.api (FastAPI REST Server)"]
        CLI["nmt.app.cli (Terminal Translator)"]
    end

    subgraph L2["Layer 2: Execution Engines"]
        TRN["nmt.training (Fine-Tuning Engine)"]
        EVL["nmt.evaluation (Benchmark & Analysis)"]
        INF["nmt.inference (Segmentation & Decoding)"]
    end

    subgraph L1["Layer 1: Core Domain Modules"]
        DAT["nmt.data (En-Vi Dataset Pipeline)"]
        MOD["nmt.models (Adapters, Factory, LoRA)"]
        TRK["nmt.tracking (Runs, Checkpoints, Registry)"]
    end

    subgraph L0["Layer 0: Foundations"]
        CFG["nmt.config (YAML Loader & Schemas)"]
        UTL["nmt.utils (Seed, Logging, Device, IO)"]
    end

    subgraph STO["Persistent Storage"]
        DATA_DIR["data/ (raw, interim, processed)"]
        CKPT_DIR["checkpoints/ (cache, runs, production)"]
        EXP_DIR["experiments/ (registry, runs, comparisons)"]
    end

    SCR --> DAT
    SCR --> TRN
    SCR --> EVL
    SCR --> TRK
    UI --> API
    API --> INF
    API --> TRK
    CLI --> INF
    CLI --> TRK
    EVL --> INF
    EVL --> DAT
    EVL --> TRK
    TRN --> DAT
    TRN --> MOD
    TRN --> TRK
    TRN --> EVL
    INF --> MOD
    DAT --> CFG
    DAT --> UTL
    MOD --> CFG
    MOD --> UTL
    TRK --> CFG
    TRK --> UTL
    DAT --> DATA_DIR
    TRK --> CKPT_DIR
    TRK --> EXP_DIR
```

> [!IMPORTANT]
> **Acyclic Boundary Between `training` and `evaluation`**: `nmt.training` imports only pure, stateless metric computation helpers from `nmt.evaluation.metrics` for validation scoring during epochs. Meanwhile, `nmt.evaluation.evaluator` imports `nmt.inference.translator` and never imports `nmt.training`, preserving a strict DAG.

### Recommended Core Technology Stack
- **Language & Packaging**: Python 3.10+, `pyproject.toml` (`src/` layout)
- **Deep Learning & NMT**: PyTorch, Hugging Face `transformers`, `datasets`, `accelerate`, `peft` (optional LoRA), `safetensors`, `sentencepiece`
- **Evaluation**: `sacrebleu` (BLEU, chrF2++, TER, paired bootstrap significance), optional `bert-score` / `unbabel-comet`
- **Configuration & Validation**: `PyYAML`, `pydantic` v2
- **Experiment Telemetry**: TensorBoard + structured JSONL/CSV ledgers (optional W&B hook)
- **Application & Serving**: FastAPI + Uvicorn (REST API), Streamlit (interactive Web UI), Typer/Click (CLI)
- **Testing**: `pytest`, `httpx` / FastAPI `TestClient`

---

## 2. Responsibility of Each Module

| Module | Single Responsibility | Key Public Abstractions | Explicit Non-Responsibilities |
| :--- | :--- | :--- | :--- |
| **`nmt.config`** | Load, merge (`base` + domain + CLI overrides), resolve paths, and strictly validate all project configurations. | `AppConfig`, `DataConfig`, `ModelConfig`, `TrainConfig`, `EvalConfig`, `ServingConfig`, `load_config()` | Does not execute ML logic, download weights, or mutate filesystem artifacts. |
| **`nmt.utils`** | Provide deterministic cross-cutting utilities shared across all layers. | `set_global_seed()`, `get_logger()`, `resolve_device_and_dtype()`, `sha256_file()`, `atomic_write_json()` | Contains zero domain-specific NMT, dataset, or HTTP logic. |
| **`nmt.data`** | Ingest raw En–Vi parallel corpora, normalize Vietnamese & English text, filter noisy pairs, perform leakage-safe splits, tokenize, and version processed datasets. | `DatasetPipeline`, `EnViCleaner`, `PairFilter`, `LeakageSafeSplitter`, `TokenizationPipeline`, `DataManifest` | Does not initialize models for training/inference or write model checkpoints. |
| **`nmt.models`** | Abstract pretrained Seq2Seq architectures, model-specific prompt/language-code conventions, optional LoRA wrapping, and checkpoint/adapter loading. | `BaseModelAdapter`, `EnViT5Adapter`, `MarianMTAdapter`, `NLLBAdapter`, `VinAITranslateAdapter`, `ModelFactory` | Does not run training loops, evaluate corpora, or manage HTTP routes. |
| **`nmt.inference`** | Execute end-to-end translation from raw English text/documents to clean Vietnamese output with segmentation, length-sorted batching, decoding controls, and post-processing. | `Translator`, `DocumentSegmenter`, `DecodingConfig`, `VietnamesePostProcessor`, `TranslationResult` | Does not train weights, manage experiment registries, or parse HTTP requests. |
| **`nmt.training`** | Orchestrate fine-tuning (Full or LoRA), mixed precision, gradient accumulation, generation-based validation, early stopping, resume-from-checkpoint, and epoch telemetry. | `NMTFineTuner`, `ValidationMetricsHook`, `SampleTranslationCallback`, `EarlyStoppingConfig` | Does not implement raw text cleaning, final test-set statistical testing, or web serving. |
| **`nmt.evaluation`** | Run reproducible offline evaluations comparing Baseline vs. Fine-Tuned models across lexical/semantic metrics, latency/VRAM profiles, statistical significance, and error slices. | `BenchmarkEvaluator`, `MetricSuite`, `SignificanceTester`, `ErrorAnalyzer`, `LatencyProfiler`, `ReportGenerator` | Does not update model weights or serve live user traffic. |
| **`nmt.tracking`** | Manage unique run IDs, capture immutable run metadata snapshots, enforce checkpoint retention policies, maintain `experiments/registry.json`, and handle production promotion. | `RunManager`, `CheckpointManager`, `ExperimentRegistry`, `ModelPromotionService` | Does not implement PyTorch forward/backward passes or text tokenization. |
| **`nmt.app`** | Expose translation capabilities and experiment insights to end users via a decoupled FastAPI backend, Streamlit web UI, and terminal CLI. | FastAPI app (`server.py`), `ModelManager`, REST schemas, `APIClient`, Streamlit views, CLI commands | Does not hardcode model preprocessing quirks, training logic, or raw dataset transformations. |
| **`scripts/`** | Provide thin, scriptable CLI entrypoints for every pipeline stage (data prep, train, eval, compare, promote, serve). | `prepare_data.py`, `train.py`, `evaluate.py`, `compare_runs.py`, `promote_model.py`, `run_app.py` | Contains no reusable core business logic (delegates everything to `src/nmt/`). |
| **`tests/`** | Verify correctness, En–Vi text edge cases, schema integrity, pipeline smoke runs, and API contracts automatically. | Unit test suite (`tests/unit/`) and integration test suite (`tests/integration/`) | Never depends on large multi-GB downloads or full training epochs (uses tiny fixtures/mocks). |

---

## 3. Dataset Processing Pipeline

### Pipeline Flow

```mermaid
flowchart LR
    RAW["Stage 1: Raw Ingestion (HF Datasets, TSV, JSONL, .en/.vi)"]
    NORM["Stage 2: En-Vi Normalization (Unicode NFC, Tone Rules, Whitespace)"]
    FILT["Stage 3: Quality Filtering & Deduplication"]
    SPLIT["Stage 4: Leakage-Safe Splitting (Train / Val / Test)"]
    TOK["Stage 5: Model-Aware Tokenization & Dynamic Collation"]
    VER["Stage 6: Processed Parquet + data_manifest.json"]

    RAW --> NORM --> FILT --> SPLIT --> TOK --> VER
```

### Detailed Stage Design

1. **Stage 1 — Multi-Source Ingestion & Canonical Schema (`loaders.py`)**
   - Supports Hugging Face datasets (e.g., `iwslt2015`, `mt_eng_vietnamese`, `phomt`, `opus100`) as well as local parallel `.en`/`.vi` files, TSV, and JSONL.
   - Standardizes every record into a canonical schema saved under `data/interim/`:
     - `id: str` (deterministic hash of source + dataset)
     - `src_en: str` (English source sentence)
     - `tgt_vi: str` (Vietnamese reference translation)
     - `source_dataset: str` (provenance tag, e.g., `iwslt15`, `phomt`)
     - `domain: str` (e.g., `ted_talks`, `news`, `general`)
     - `orig_split: str | None` (preserves official benchmark splits when available)

2. **Stage 2 — English–Vietnamese Text Normalization (`cleaners.py`)**
   - **Unicode NFC Normalization** (mandatory): Converts any `NFD` decomposed Vietnamese characters (base vowel + combining accent codepoints) into precomposed `NFC` forms so SentencePiece/BPE tokenizers and `chrF`/`BLEU` treat identical words identically.
   - **Vietnamese Tone-Mark Standardization** (configurable): Optionally harmonizes old-style vs. new-style diacritic placement (e.g., `hòa` vs. `hoà`, `thúy` vs. `thuý`) using a deterministic rule table so target style stays consistent.
   - **Text Hygiene**: Unescapes HTML entities (`&quot;`, `&amp;`, `&#39;`), removes control/zero-width characters (`\u200b`, `\ufeff`), strips residual markup tags, normalizes curly quotes/dashes (optional), and collapses redundant whitespace.

3. **Stage 3 — Quality Filtering & Deduplication (`filters.py`)**
   - **Empty / Corrupt Guard**: Drops null, empty, or punctuation-only rows.
   - **Deduplication**: Removes exact `(src_en, tgt_vi)` duplicates and resolves conflicting duplicates (normalized `src_en` mapped to multiple contradictory noisy targets).
   - **Length Bounds**: Filters overly short fragments (e.g., `< 2` tokens) and extreme outliers (`> max_filter_tokens`, e.g., 256 words).
   - **En–Vi Asymmetry-Aware Length Ratio Filter**: Because Vietnamese is an isolating language with whitespace-separated syllables (typically **1.25x–1.45x** more whitespace tokens than English), the ratio filter uses asymmetric bounds (default `0.40 <= len(vi_words) / len(en_words) <= 3.0`, plus character-ratio check) to catch truncated translations or misaligned parallel rows without discarding valid Vietnamese expansions.
   - **Copy & Noise Detection**: Filters rows where `normalize(src_en) == normalize(tgt_vi)` (untranslated English leakage, except short numeric/entity strings), extreme digit/URL ratios, and optional fast language-ID checks (`langid`).
   - Every dropped record increments a structured rejection counter by reason for auditability.

4. **Stage 4 — Leakage-Safe Splitting (`splitter.py`)**
   - If the dataset provides official benchmark splits (e.g., IWSLT'15 `train` / `tst2012` / `tst2013` or PhoMT `train` / `dev` / `test`), those splits are respected while actively scrubbing any `train` examples whose normalized `src_en` overlaps with `validation` or `test`.
   - For custom corpora without predefined splits, records are grouped by normalized `src_en` first and then split deterministically (`seed`) with stratification by `domain` and source length bucket into `train` / `validation` / `test` (e.g., `80/10/10` or `90/5/5`).

5. **Stage 5 — Model-Aware Tokenization & Collation (`tokenizer_pipeline.py`)**
   - Applies the active `BaseModelAdapter.format_pair(src_en, tgt_vi)` (e.g., `"en: "` / `"vi: "` prefixes for EnViT5; `src_lang="eng_Latn"` / `tgt_lang="vie_Latn"` for NLLB; direct strings for MarianMT).
   - Tokenizes inputs and labels with configurable `max_source_length` (e.g., `128` or `256`) and `max_target_length` (calibrated >= `1.35 * max_source_length`, e.g., `192` or `320`).
   - Uses `DataCollatorForSeq2Seq` for dynamic per-batch padding (avoiding static pad waste) with pad tokens masked to `-100` in `labels`.
   - Optionally caches tokenized Hugging Face Arrow datasets under `data/processed/<dataset_name>/tokenized_cache/<hash>/`.

6. **Stage 6 — Dataset Versioning & Manifest (`pipeline.py`)**
   - Writes clean, model-agnostic Parquet splits (`train.parquet`, `validation.parquet`, `test.parquet`) under `data/processed/<dataset_name>/`.
   - Writes `data_manifest.json` containing: dataset SHA-256 checksum, config snapshot, raw vs. cleaned row counts, drop-reason breakdown, En/Vi token length percentiles (`p50`, `p95`, `p99`), and fixed probe indices for qualitative epoch monitoring.

---

## 4. Model Loading & Inference Pipeline

### Inference Flow

```mermaid
flowchart LR
    IN["Raw English Input (Single / Batch / Doc)"]
    SEG["Document Segmenter (Paragraphs & Token-Safe Chunks)"]
    ADP["Model Adapter (Prefix / Lang Tokens)"]
    BAT["Length-Sorted Micro-Batcher"]
    GEN["Seq2Seq Model.generate (Beam / Sampling, fp16/bf16)"]
    POST["Vietnamese Post-Processor (Strip Prefix, Reassemble, NFC)"]
    OUT["TranslationResult (Text, Latency, Tokens, Model Meta)"]

    IN --> SEG --> ADP --> BAT --> GEN --> POST --> OUT
```

### Model Abstraction & Loading (`src/nmt/models/`)
- **Unified `BaseModelAdapter` Interface (`base.py`, `adapters.py`)**:
  - `format_source(texts: list[str]) -> list[str]` — injects model-required prefixes (e.g., `"en: "` for `VietAI/envit5-translation`).
  - `format_target(texts: list[str]) -> list[str]` — formats targets during training (e.g., `"vi: "` for EnViT5).
  - `configure_tokenizer(tokenizer)` — sets `src_lang` / `tgt_lang` for multilingual tokenizers (`NLLB-200`, `mBART-50`, `VinAI-Translate`).
  - `get_generation_kwargs(tokenizer, decoding_cfg)` — resolves `forced_bos_token_id` or `decoder_start_token_id` cleanly.
  - `clean_decoded_output(texts: list[str]) -> list[str]` — strips model-specific output prefixes (e.g., leading `"vi: "`) and stray special tokens.
- **`ModelFactory` Loading Modes (`factory.py`)**:
  1. **Pretrained Baseline Mode**: Loads Hugging Face Hub model ID or local `checkpoints/pretrained_cache/` snapshot for zero-shot evaluation or fine-tuning initialization.
  2. **Local Full Fine-Tuned Mode**: Loads weights (`model.safetensors`), tokenizer, and `generation_config.json` from `checkpoints/runs/<run_id>/best/` or `checkpoints/production/`.
  3. **Base + LoRA Adapter Mode**: Loads base pretrained weights and attaches PEFT adapters from `adapter_model.safetensors`; supports optional `merge_and_unload()` at inference time for zero latency overhead.
- **Hardware & Memory Safety**:
  - Uses `resolve_device_and_dtype()` (`cuda` -> `bf16` on compute capability >= 8.0 else `fp16`; `mps` -> `fp16`/`fp32`; `cpu` -> `fp32`).
  - Always sets `model.eval()` and wraps forward generation inside `torch.inference_mode()`.

### Inference Engine Pipeline (`src/nmt/inference/`)
1. **Input Guard & Document Segmentation (`segmenter.py`)**:
   - Normalizes input to NFC; short-circuits empty/whitespace strings.
   - Splits multi-paragraph inputs on newline boundaries, then splits paragraphs into sentence chunks using a boundary-aware English sentence splitter (handling abbreviations like `Dr.`, `U.S.`, decimals, and URLs).
   - Enforces a token budget (`<= max_source_length - safety_margin`) by subdividing overly long sentences on clause punctuation so long passages are never silently truncated.
2. **Length-Sorted Micro-Batching (`translator.py`)**:
   - Sorts all active chunks by approximate token length prior to batching (dramatically reducing padding overhead on batches with mixed short/long sentences), executes batched `model.generate(...)`, and restores exact original chunk indices.
3. **Configurable Decoding (`decoding.py`)**:
   - Exposes a validated `DecodingConfig` with presets (`fast_greedy`, `balanced_beam`, `high_quality_beam`):
     - `num_beams` (default `4` or `5`)
     - `max_new_tokens` (dynamically bounded relative to source length or explicit ceiling)
     - `length_penalty` (default `1.0`)
     - `no_repeat_ngram_size` (default `3`, mitigates repetition loops)
     - `early_stopping` (`True`)
     - Optional stochastic parameters (`do_sample`, `temperature`, `top_p`)
4. **Vietnamese Post-Processing & Reassembly (`postprocessor.py`)**:
   - Invokes adapter cleanup (stripping `"vi: "` prefixes if present), enforces Unicode NFC, fixes punctuation spacing around Vietnamese quotes/parentheses, and reassembles chunks back into the original paragraph layout.
5. **Structured Output (`TranslationResult`)**:
   - Returns `translated_text`, `source_text`, `model_id`, `checkpoint_version`, `decoding_config`, `num_source_tokens`, `num_target_tokens`, `latency_ms`, and optional chunk-level details.

---

## 5. Fine-Tuning Pipeline

### Fine-Tuning Lifecycle

```mermaid
flowchart TD
    CFG["Load & Validate Merged YAML Config"]
    INIT["RunManager: Create Run ID, Seed, Snapshot Config & Git SHA"]
    DATA["Load Processed Splits & Dynamic Seq2Seq Collator"]
    MDL["ModelFactory: Load Pretrained Model (+ Optional LoRA & Grad Ckpt)"]
    TRN["Seq2Seq Training Loop (Mixed Precision, Grad Accum, Label Smoothing)"]
    VAL["Periodic Generation Validation (SacreBLEU + chrF2++ + Fixed Probe Samples)"]
    DEC{"Improved Val Metric?"}
    SAVE["CheckpointManager: Save Best-K & Last Checkpoints"]
    STOP{"Early Stopping or Max Epochs?"}
    FIN["Export Best Checkpoint + Register Run in experiments/registry.json"]

    CFG --> INIT --> DATA --> MDL --> TRN --> VAL --> DEC
    DEC -- Yes --> SAVE --> STOP
    DEC -- No --> STOP
    STOP -- Continue --> TRN
    STOP -- Done --> FIN
```

### Key Fine-Tuning Design Decisions
- **Dual Fine-Tuning Strategies** (toggled via `configs/training/`):
  - **Full Fine-Tuning (`full_finetune.yaml`)**: Updates all weights; recommended for `Helsinki-NLP/opus-mt-en-vi` (~74M) and `VietAI/envit5-translation` (~275M) when GPU memory permits.
  - **PEFT / LoRA Fine-Tuning (`lora_finetune.yaml`)**: Freezes base weights and trains low-rank adapters (`r=16`, `lora_alpha=32`, `lora_dropout=0.05` on attention/FFN projections); enables fine-tuning larger models (`NLLB-200-600M`, `mBART-50`) on 8–16 GB GPUs while storing lightweight adapter checkpoints.
- **Optimization & Stability Controls**:
  - Optimizer: `AdamW` with decoupled weight decay (e.g., `0.01`).
  - Scheduler: Linear or cosine warmup (`warmup_ratio=0.05–0.10`).
  - Regularization: Label smoothing (`0.1`) and gradient norm clipping (`max_grad_norm=1.0`).
  - Memory Efficiency: Configurable `bf16`/`fp16`, `gradient_accumulation_steps` to preserve a constant effective batch size (e.g., 64–128 sequences) across different GPUs, and optional `gradient_checkpointing`.
- **Generation-Based Validation (`metrics_hook.py`)**:
  - Rather than selecting checkpoints solely by validation cross-entropy loss (which can diverge from translation fluency), the trainer runs `predict_with_generate=True` every epoch or `eval_steps` using fast beam/greedy decoding and computes **`SacreBLEU`** and **`chrF2++`** on the validation split.
  - Model selection (`metric_for_best_model`) defaults to `eval_bleu` (or `eval_chrf`).
- **Callbacks & Observability (`callbacks.py`)**:
  - **Early Stopping Callback**: Halts training after `patience` consecutive evaluations without >= `min_delta` gain.
  - **Sample Translation Callback**: Translates a fixed set of 10–15 curated validation sentences after every evaluation and logs them to `val_samples/epoch_<n>.jsonl` and TensorBoard text tab for qualitative monitoring.
  - **Structured Telemetry Callback**: Streams step/epoch losses, LR, grad norms, and validation metrics to both `train_metrics.jsonl` and TensorBoard.
- **Fault Tolerance & Resumability**:
  - Supports `--resume-from <checkpoint_path>` restoring model weights, optimizer state, LR scheduler state, RNG states, and global step cleanly after preemption or Colab disconnects.

---

## 6. Evaluation Pipeline

### Evaluation & Diagnostic Architecture

```mermaid
flowchart LR
    TEST["Held-Out Test Set (data/processed/.../test.parquet)"]
    BASE["Baseline Pretrained Model"]
    FT["Fine-Tuned Checkpoint(s)"]
    INF["Shared Inference Pipeline (Identical Decoding Config)"]
    MET["Metric Suite (SacreBLEU, chrF2++, TER, Optional Semantic)"]
    PROF["Latency & VRAM Profiler"]
    SIG["Paired Bootstrap Significance Test"]
    ERR["Slice & Qualitative Error Analyzer"]
    REP["Reports: metrics.json, predictions.jsonl, report.md, plots"]

    TEST --> INF
    BASE --> INF
    FT --> INF
    INF --> MET --> REP
    INF --> PROF --> REP
    INF --> SIG --> REP
    INF --> ERR --> REP
```

### Evaluation Protocol & Metrics
1. **Apples-to-Apples Benchmarking**:
   - Every candidate model (zero-shot pretrained baseline, full fine-tuned checkpoint, LoRA checkpoint) is evaluated on the exact same held-out `test.parquet`, through the exact same `Translator` and `DecodingConfig`, preventing pipeline-mismatch bias.
2. **Primary Lexical & Character Metrics (`metrics.py`)**:
   - **SacreBLEU** (corpus-level, saving the exact SacreBLEU version & signature string, e.g., `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:...`, plus optional `tok:intl` for publication consistency).
   - **chrF2++** (character n-grams + word bigrams; sensitive to Vietnamese diacritic/tone correctness and morphological/compound boundaries).
   - **TER** (Translation Edit Rate — lower is better; directly correlates with human post-editing effort).
3. **Optional Semantic Metrics (Pluggable)**:
   - **BERTScore** (multilingual backbone e.g. `xlm-roberta-base`) or **COMET** (`Unbabel/wmt22-comet-da`), enabled via `configs/evaluation/standard_eval.yaml` to measure semantic adequacy when valid Vietnamese paraphrases differ lexically from a single reference.
4. **Statistical Significance (`significance.py`)**:
   - Runs **paired bootstrap resampling** (e.g., 1,000 resamples via SacreBLEU) between the Fine-Tuned model and the Pretrained Baseline to report $p$-values and 95% confidence intervals, confirming gains are statistically significant rather than noise.
5. **Performance Profiling (`profiler.py`)**:
   - Measures warmup-excluded `p50` / `p95` latency (`ms/sentence`), throughput (`sentences/sec`, `tokens/sec`), peak GPU VRAM / CPU RAM, and checkpoint disk footprint.
6. **Diagnostic & Error Analysis (`error_analysis.py`)**:
   - **Length-Bucket Slices**: Computes BLEU & chrF2++ across source length brackets (`1–10`, `11–25`, `26–50`, `>50` tokens) to detect long-sentence degradation.
   - **Domain Slices**: Breakdown by `domain` tag if multi-domain data is used.
   - **Qualitative Extraction**: Uses sentence-level `chrF` to automatically surface:
     - Top-20 most improved translations (Fine-tuned > Baseline).
     - Top-20 regressions (Fine-tuned < Baseline).
     - Bottom-20 worst predictions flagged with heuristic diagnostics (untranslated copy, severe length mismatch, repeated n-gram loop).
7. **Automated Reporting (`reporter.py`)**:
   - Generates `metrics.json`, per-sentence `predictions.jsonl`, `error_analysis.json`, and a human-readable `report.md` ready for project documentation/slides.

---

## 7. Translation Application Architecture

### Decoupled 3-Tier Serving Design

```mermaid
flowchart LR
    subgraph Clients["User Interfaces"]
        WEB["Streamlit Web UI (Single, Compare, Batch, Dashboard)"]
        CLI["Terminal CLI (Interactive / Pipe / File)"]
        EXT["External HTTP Clients (curl / scripts)"]
    end

    subgraph Backend["FastAPI Serving Layer (nmt.app.api)"]
        RT["REST Router (/translate, /batch, /compare, /models, /health)"]
        MM["ModelManager (Registry Loader, LRU Cache, Thread Lock)"]
    end

    subgraph Core["Inference & Storage"]
        TR["nmt.inference.Translator"]
        REG["experiments/registry.json & checkpoints/"]
    end

    WEB -- HTTP JSON --> RT
    EXT -- HTTP JSON --> RT
    RT --> MM
    MM --> TR
    MM --> REG
    CLI --> TR
    CLI --> REG
```

### Component Breakdown
1. **Serving Backend — FastAPI (`src/nmt/app/api/`)**:
   - **`ModelManager`**: Reads `checkpoints/production/` and `experiments/registry.json`, preloads the default production model at startup via FastAPI `lifespan`, and caches up to `max_loaded_models` (default `2` — e.g., Baseline + Fine-Tuned) with thread-safe locking so side-by-side comparison works smoothly without OOM.
   - **REST API Contract (`routes.py`, `schemas.py`)**:
     - `GET /health` — Service liveness check.
     - `GET /ready` — Readiness status, active device, loaded models, memory info.
     - `GET /api/v1/models` — Lists registered models (Baseline & Fine-Tuned) with test BLEU/chrF2++ metadata.
     - `POST /api/v1/translate` — Translates single text/document with selectable `model_key` and `decoding` overrides (`num_beams`, `max_new_tokens`, `length_penalty`).
     - `POST /api/v1/translate/batch` — Batch translates an array of English texts (with server-side batch size limits).
     - `POST /api/v1/compare` — Translates the same English input through two models (e.g., `baseline` vs. `production`) and returns side-by-side outputs, latencies, and token stats.
     - `POST /api/v1/translate/file` — Accepts `.txt` or `.csv` uploads, translates rows in batches, and streams back the translated file.
   - Includes request input validation (max character limits), structured request logging, and graceful error responses (`400`, `404`, `422`, `503`).

2. **Interactive Web Frontend — Streamlit (`src/nmt/app/ui/`)**:
   - Communicates cleanly with FastAPI through `api_client.py` (with an optional local in-process fallback mode for quick single-process demos).
   - **Four Focused Tabs**:
     1. **Translate**: English input textarea, Vietnamese output pane, model picker, collapsible decoding controls (beam search width, max tokens, repetition penalty), copyable output, token & latency badges.
     2. **Compare Models (Baseline vs. Fine-Tuned)**: Side-by-side translation cards demonstrating fine-tuning improvements interactively with visual diff/latency metrics.
     3. **Batch File Translation**: Upload `.txt` or `.csv` (select source column), view progress bar & sample preview table, download translated output.
     4. **Experiment Dashboard**: Reads `experiments/registry.json` and comparison summaries to display the model leaderboard, BLEU/chrF2++ progression, and evaluation metadata.

3. **Terminal CLI (`src/nmt/app/cli.py`)**:
   - Supports one-shot translation (`nmt translate "Hello world"`), interactive REPL, Unix stdin/stdout piping, and bulk file translation without starting a web server.

---

## 8. Checkpoint & Experimental Results Storage Design

### Storage Segregation Strategy
- **Git-Tracked (Lightweight, Source of Truth)**: `src/`, `configs/`, `scripts/`, `tests/`, `docs/`, `notebooks/` (cleaned), and optionally summary tables under `experiments/comparisons/`.
- **Git-Ignored (Heavy / Generated Artifacts)**: `data/raw/`, `data/interim/`, `data/processed/`, `checkpoints/`, and `experiments/runs/` (full logs, predictions, TensorBoard binaries).

### Canonical Run Naming Convention
Every training or evaluation run receives a deterministic, lexicographically sortable `run_id`:
```text
<YYYYMMDD_HHMMSS>_<model_short>_<mode>_<dataset_short>[_<tag>]
```
Examples:
- `20261203_103000_envit5_full_iwslt15_baseline`
- `20261203_141500_nllb600m_lora_phomt_r16`

### Checkpoint Storage Hierarchy (`checkpoints/`)
```text
checkpoints/
├── pretrained_cache/                    # Optional pinned Hugging Face downloads for offline use
├── runs/
│   └── <run_id>/
│       ├── best/                        # Best validation-metric checkpoint (inference-ready)
│       │   ├── model.safetensors        # (or adapter_model.safetensors + adapter_config.json for LoRA)
│       │   ├── config.json
│       │   ├── generation_config.json
│       │   ├── tokenizer files...
│       │   └── checkpoint_meta.json     # Run ID, step/epoch, val BLEU/chrF, base model, SHA-256
│       ├── last/                        # Latest checkpoint with optimizer/scheduler/RNG for resuming
│       └── step-<N>/                    # Rolling Top-K snapshots controlled by save_total_limit (default K=2)
└── production/
    ├── current/                         # Immutable promoted copy (or symlink) served by Translation App
    └── production_manifest.json         # Promoted run_id, promotion timestamp, test BLEU/chrF, checksum
```

### Experimental Results Storage Hierarchy (`experiments/`)
```text
experiments/
├── registry.json                        # Central indexed ledger of all runs (atomic writes)
├── runs/
│   └── <run_id>/
│       ├── config_resolved.yaml         # Frozen fully-merged config for 100% reproducibility
│       ├── run_metadata.json            # Git SHA, dirty flag, hardware/GPU, library versions, seed, duration
│       ├── train_metrics.jsonl          # Per-step/epoch loss, LR, grad norm, val BLEU & chrF2++
│       ├── tensorboard/                 # TensorBoard event logs
│       ├── val_samples/                 # Epoch-by-epoch qualitative outputs on fixed probe sentences
│       │   └── epoch_01.jsonl ...
│       └── eval/
│           └── <split_name>/            # e.g., iwslt15_test / phomt_test
│               ├── metrics.json         # SacreBLEU (+ signature), chrF2++, TER, semantic, latency, p-values
│               ├── predictions.jsonl    # Per-sentence src, ref, hyp, sent_chrf, token lengths
│               ├── error_analysis.json  # Length/domain slice metrics, best/worst/regression samples
│               └── report.md            # Human-readable benchmark summary
└── comparisons/
    └── <comparison_id>/                 # Cross-run evaluation summary
        ├── leaderboard.csv              # Side-by-side table of all compared runs
        ├── comparison_report.md         # Narrative comparison & significance matrix
        └── charts/                      # Saved PNG/SVG plots (BLEU by length bucket, latency vs BLEU)
```

### Retention, Integrity & Promotion Policy
- **Disk Hygiene**: `CheckpointManager` enforces `save_total_limit` (retaining only Top-K best validation checkpoints + `last/` during training) and optionally prunes optimizer states from `last/` once training succeeds.
- **Crash-Safe Registry Updates**: All writes to `experiments/registry.json` and manifests use atomic write-to-temp + `os.replace()` to prevent JSON corruption on interruption.
- **Explicit Promotion Gate**: `scripts/promote_model.py` validates that a candidate `run_id` has completed test-set evaluation before copying/linking `checkpoints/runs/<run_id>/best/` into `checkpoints/production/current/` and updating `production_manifest.json`.

---

## 9. Complete Project Directory Structure

```text
en-vi-nmt/
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── Makefile
├── README.md
├── configs/
│   ├── base.yaml
│   ├── data/
│   │   ├── iwslt15_envi.yaml
│   │   └── phomt_envi.yaml
│   ├── models/
│   │   ├── envit5_base.yaml
│   │   ├── opus_mt_en_vi.yaml
│   │   └── nllb_200_distilled_600m.yaml
│   ├── training/
│   │   ├── full_finetune.yaml
│   │   └── lora_finetune.yaml
│   ├── evaluation/
│   │   └── standard_eval.yaml
│   └── app/
│       └── serving.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── checkpoints/
│   ├── pretrained_cache/
│   ├── runs/
│   └── production/
├── experiments/
│   ├── registry.json
│   ├── runs/
│   └── comparisons/
├── src/
│   └── nmt/
│       ├── __init__.py
│       ├── config/
│       │   ├── __init__.py
│       │   ├── schemas.py
│       │   └── loader.py
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── logging.py
│       │   ├── seed.py
│       │   ├── device.py
│       │   └── io.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── loaders.py
│       │   ├── cleaners.py
│       │   ├── filters.py
│       │   ├── splitter.py
│       │   ├── tokenizer_pipeline.py
│       │   └── pipeline.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── adapters.py
│       │   ├── peft_utils.py
│       │   └── factory.py
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── segmenter.py
│       │   ├── postprocessor.py
│       │   ├── decoding.py
│       │   └── translator.py
│       ├── training/
│       │   ├── __init__.py
│       │   ├── metrics_hook.py
│       │   ├── callbacks.py
│       │   └── trainer.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── metrics.py
│       │   ├── significance.py
│       │   ├── error_analysis.py
│       │   ├── profiler.py
│       │   ├── reporter.py
│       │   └── evaluator.py
│       ├── tracking/
│       │   ├── __init__.py
│       │   ├── run_manager.py
│       │   ├── checkpoint_manager.py
│       │   └── registry.py
│       └── app/
│           ├── __init__.py
│           ├── cli.py
│           ├── api/
│           │   ├── __init__.py
│           │   ├── schemas.py
│           │   ├── model_manager.py
│           │   ├── routes.py
│           │   └── server.py
│           └── ui/
│               ├── __init__.py
│               ├── api_client.py
│               └── streamlit_app.py
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── compare_runs.py
│   ├── promote_model.py
│   └── run_app.py
├── notebooks/
│   ├── 01_eda_dataset.ipynb
│   └── 02_error_analysis_viz.ipynb
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_config.py
│   │   ├── test_data_cleaning.py
│   │   ├── test_model_adapters.py
│   │   ├── test_segmenter_postprocessor.py
│   │   └── test_metrics.py
│   └── integration/
│       ├── test_data_pipeline.py
│       ├── test_inference_pipeline.py
│       ├── test_training_smoke.py
│       └── test_api_endpoints.py
└── docs/
    ├── architecture.md
    └── experiment_protocol.md
```

---

## 10. Detailed Specification of Every Directory and Important File

### 10.1 Project Root & Configuration Files

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`en-vi-nmt/`** | Root workspace housing all source code, configs, pipelines, tests, docs, and runtime artifact directories. | User/developer commands, config overrides, datasets. | Trained models, evaluation reports, running translation app. | Python 3.10+, virtual environment. |
| **`pyproject.toml`** | PEP 621 project metadata, build configuration (`src/` layout), core/optional dependency groups (`dev`, `eval-semantic`, `app`), CLI console entrypoints, and linter/pytest settings. | Package metadata & version specs. | Installable `nmt` package (`pip install -e .`) and CLI scripts. | `setuptools` / `hatchling`. |
| **`requirements.txt`** | Pinned lock-style dependency list for deterministic environment setup (local, Docker, Colab, Kaggle). | Versioned Python library constraints. | Reproducible Python runtime environment. | `pip`. |
| **`.env.example`** | Template documenting environment variables (`HF_HOME`, `HF_TOKEN`, `NMT_DEVICE`, `NMT_API_HOST`, `NMT_API_PORT`, `WANDB_API_KEY`). | Developer environment secrets/paths (copied to `.env`). | Runtime environment configuration without hardcoding secrets. | `python-dotenv` (optional). |
| **`.gitignore`** | Prevents committing raw/processed datasets, heavy checkpoints, TensorBoard logs, `.env`, caches, and Python build artifacts. | Repository file tree. | Clean, lightweight Git repository. | Git. |
| **`Makefile`** | Standardized command shortcuts (`make data`, `make train`, `make eval`, `make serve-api`, `make serve-ui`, `make test`, `make lint`). | CLI targets & optional config variables. | Invokes corresponding `scripts/` and `pytest` commands. | `make`, Python env, `scripts/`. |
| **`README.md`** | Quickstart guide, installation instructions, pipeline usage examples, architecture summary, and benchmark results table. | Project documentation & final evaluation metrics. | Human-readable project onboarding guide. | `docs/architecture.md`, `experiments/comparisons/`. |

---

### 10.2 Configuration Directory (`configs/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`configs/`** | Hierarchical YAML configuration hub separating global defaults from dataset, model, training, evaluation, and app profiles. | Edited by researcher/developer per experiment. | Consumed by `nmt.config.loader` to construct typed `AppConfig`. | `PyYAML`, `nmt.config.schemas`. |
| **`configs/base.yaml`** | Global defaults: project root paths, global seed, logging level, device policy, and storage roots (`data/`, `checkpoints/`, `experiments/`). | Static project defaults. | Base configuration dictionary merged beneath profile configs. | None. |
| **`configs/data/`** | Dataset profile presets specifying source location, cleaning options, filter thresholds, and split ratios. | Dataset parameters. | `DataConfig` overrides. | `configs/base.yaml`. |
| **`configs/data/iwslt15_envi.yaml`** | Concrete preset for IWSLT'15 English–Vietnamese (TED talks) including official `train`/`tst2012`/`tst2013` split mappings and En–Vi ratio bounds. | Dataset ID/paths & filtering rules. | `DataConfig` for IWSLT'15 pipeline runs. | `configs/base.yaml`. |
| **`configs/data/phomt_envi.yaml`** | Concrete preset for PhoMT (large-scale Vietnamese–English corpus) with memory-safe streaming/chunked filtering settings. | Dataset ID/paths & filtering rules. | `DataConfig` for PhoMT pipeline runs. | `configs/base.yaml`. |
| **`configs/models/`** | Pretrained Seq2Seq model presets encapsulating adapter types, token length limits, and default decoding parameters. | HF model IDs & adapter settings. | `ModelConfig` overrides. | `configs/base.yaml`. |
| **`configs/models/envit5_base.yaml`** | Config for `VietAI/envit5-translation` (`adapter: envit5`, `"en: "`/`"vi: "` prefixes, `max_source_length: 256`, `max_target_length: 320`). | Model architecture settings. | `ModelConfig` for EnViT5. | `nmt.models.adapters`. |
| **`configs/models/opus_mt_en_vi.yaml`** | Config for `Helsinki-NLP/opus-mt-en-vi` (`adapter: marian`, compact ~74M fast baseline/fine-tune profile). | Model architecture settings. | `ModelConfig` for MarianMT. | `nmt.models.adapters`. |
| **`configs/models/nllb_200_distilled_600m.yaml`** | Config for `facebook/nllb-200-distilled-600M` (`adapter: nllb`, `src_lang: eng_Latn`, `tgt_lang: vie_Latn`). | Model architecture settings. | `ModelConfig` for NLLB-200. | `nmt.models.adapters`. |
| **`configs/training/`** | Fine-tuning hyperparameter profiles separating full fine-tuning from parameter-efficient LoRA recipes. | Optimizer, LR, batch size, scheduler, checkpoint policy. | `TrainConfig` overrides. | `configs/base.yaml`. |
| **`configs/training/full_finetune.yaml`** | Full-parameter fine-tuning recipe (e.g., `lr: 3e-5`, warmup `0.05`, label smoothing `0.1`, `bf16/fp16`, early stopping on `eval_bleu`). | Hyperparameters. | `TrainConfig` for full fine-tuning. | `nmt.training.trainer`. |
| **`configs/training/lora_finetune.yaml`** | PEFT/LoRA fine-tuning recipe (`r: 16`, `lora_alpha: 32`, target modules, higher `lr: 2e-4`, gradient checkpointing). | LoRA & optimization hyperparameters. | `TrainConfig` for LoRA fine-tuning. | `nmt.models.peft_utils`, `nmt.training.trainer`. |
| **`configs/evaluation/`** | Evaluation suite presets specifying metric toggles, SacreBLEU tokenizer options, bootstrap resamples, and slice definitions. | Metric & profiling settings. | `EvalConfig` overrides. | `configs/base.yaml`. |
| **`configs/evaluation/standard_eval.yaml`** | Standard offline evaluation profile enabling SacreBLEU, chrF2++, TER, length-bucket error analysis, latency profiling, and optional BERTScore/COMET. | Evaluation parameters. | `EvalConfig` consumed by `scripts/evaluate.py`. | `nmt.evaluation`. |
| **`configs/app/`** | Serving & UI deployment settings. | Host/port, model cache limits, default decoding presets. | `ServingConfig` overrides. | `configs/base.yaml`. |
| **`configs/app/serving.yaml`** | FastAPI host/port, CORS origins, `max_loaded_models`, default `production` + `baseline` model aliases, max input chars, and Streamlit API base URL. | Runtime serving settings. | `ServingConfig` consumed by API and UI. | `nmt.app`. |

---

### 10.3 Storage Directories (`data/`, `checkpoints/`, `experiments/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`data/`** | Local data lake segregated into immutable raw data, standardized interim tables, and clean processed splits. | Downloaded or user-supplied parallel corpora. | Versioned training/validation/test datasets. | `nmt.data`. |
| **`data/raw/`** | Read-only storage for original downloaded archives or parallel `.en`/`.vi`/TSV/JSONL corpora before any modification. | External corpora / Hugging Face raw exports. | Unmodified raw records read by `loaders.py`. | None (external sources). |
| **`data/interim/`** | Standardized intermediate Parquet files with unified canonical schema (`id`, `src_en`, `tgt_vi`, `source_dataset`, `domain`) prior to filtering/splitting. | Output of `nmt.data.loaders`. | Canonical tables read by `cleaners.py` and `filters.py`. | `pyarrow` / `datasets`. |
| **`data/processed/`** | Clean, leakage-safe `train.parquet`, `validation.parquet`, `test.parquet`, `data_manifest.json`, and optional model-specific tokenized Arrow caches. | Output of `nmt.data.pipeline`. | Consumed by `nmt.training`, `nmt.evaluation`, and EDA notebooks. | `nmt.data.pipeline`. |
| **`checkpoints/`** | Persistent storage for pretrained snapshots, per-run training checkpoints, and the promoted production model. | Model weights, tokenizers, adapter weights, optimizer states. | Inference-ready checkpoints and resumable training states. | `nmt.tracking.checkpoint_manager`, `nmt.models.factory`. |
| **`checkpoints/pretrained_cache/`** | Optional local mirror of base Hugging Face models for reproducible offline runs. | Hugging Face Hub downloads. | Local base model directories. | `transformers`, `huggingface_hub`. |
| **`checkpoints/runs/`** | Per-run subdirectories (`<run_id>/best/`, `last/`, `step-<N>/`) storing safetensors weights, tokenizers, and `checkpoint_meta.json`. | Written by `nmt.training.trainer` via `CheckpointManager`. | Loaded by `nmt.evaluation`, `promote_model.py`, or resume runs. | `nmt.training`, `nmt.tracking`. |
| **`checkpoints/production/`** | Stable pointer (`current/` + `production_manifest.json`) to the verified, promoted model served by the Translation App. | Written exclusively by `scripts/promote_model.py`. | Loaded at startup by `nmt.app.api.model_manager` and CLI. | `nmt.tracking.registry`. |
| **`experiments/`** | Central archive of all experimental runs, metrics, predictions, TensorBoard events, and cross-run benchmark comparisons. | Telemetry from training & evaluation runs. | Reproducible audit trail, leaderboards, and evaluation reports. | `nmt.tracking`, `nmt.evaluation`. |
| **`experiments/registry.json`** | Structured JSON index cataloging every run (ID, model, mode, dataset fingerprint, val/test BLEU & chrF2++, checkpoint path, status). | Atomic updates from `nmt.tracking.registry`. | Queried by `compare_runs.py`, `promote_model.py`, FastAPI `/models`, and Streamlit dashboard. | `nmt.utils.io`. |
| **`experiments/runs/`** | Per-run folders (`<run_id>/`) containing `config_resolved.yaml`, `run_metadata.json`, `train_metrics.jsonl`, `tensorboard/`, `val_samples/`, and `eval/<split>/`. | Written by `RunManager`, `NMTFineTuner`, and `BenchmarkEvaluator`. | Consumed by TensorBoard, `compare_runs.py`, and error analysis notebooks. | `nmt.tracking`, `nmt.training`, `nmt.evaluation`. |
| **`experiments/comparisons/`** | Cross-experiment benchmark artifacts (`leaderboard.csv`, `comparison_report.md`, `charts/`). | Aggregated from multiple `experiments/runs/<run_id>/eval/` records. | Final comparative tables and plots for reporting and model selection. | `scripts/compare_runs.py`, `nmt.evaluation.reporter`. |

---

### 10.4 Source Package — Core Foundations (`src/nmt/`, `config/`, `utils/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`src/`** | Standard Python `src/` layout root isolating installable package code from scripts and root artifacts. | Source modules. | Importable `nmt` Python package. | `pyproject.toml`. |
| **`src/nmt/`** | Top-level namespace package for the English–Vietnamese NMT library. | Subpackages. | Unified Python API (`import nmt`). | Python stdlib + project deps. |
| **`src/nmt/__init__.py`** | Exposes package version (`__version__`) and top-level convenience exports. | Package metadata. | `nmt.__version__`. | None. |
| **`src/nmt/config/`** | Configuration validation and hierarchical YAML composition package. | YAML files in `configs/` + CLI override strings. | Validated `AppConfig` objects. | `pydantic`, `PyYAML`. |
| **`src/nmt/config/__init__.py`** | Re-exports `AppConfig` schemas and `load_config()`. | Internal config modules. | Public `nmt.config` API. | `schemas.py`, `loader.py`. |
| **`src/nmt/config/schemas.py`** | Defines strongly-typed Pydantic v2 models (`DataConfig`, `ModelConfig`, `LoRAConfig`, `TrainConfig`, `DecodingConfig`, `EvalConfig`, `ServingConfig`, `AppConfig`) with range/path validators. | Raw merged config dicts. | Validated immutable config dataclasses (or descriptive validation errors). | `pydantic`, `pathlib`. |
| **`src/nmt/config/loader.py`** | Deep-merges `base.yaml` + selected profile YAML files + dot-notation CLI overrides (e.g., `train.learning_rate=2e-5`) and supports serializing `config_resolved.yaml`. | List of YAML paths + optional CLI key-value overrides. | Validated `AppConfig` instance & resolved YAML string. | `PyYAML`, `schemas.py`. |
| **`src/nmt/utils/`** | Shared low-level utilities used across all domain packages. | Primitive parameters, file paths, log messages. | Seeds, loggers, device tuples, hashes, safe file writes. | Python stdlib, `torch`, `numpy`. |
| **`src/nmt/utils/__init__.py`** | Re-exports common helpers (`set_global_seed`, `get_logger`, `resolve_device_and_dtype`, etc.). | Internal utility modules. | Public `nmt.utils` API. | `logging.py`, `seed.py`, `device.py`, `io.py`. |
| **`src/nmt/utils/logging.py`** | Configures structured console + optional file logging with timestamps, module names, and run-ID context. | Log level, optional log file path. | Configured `logging.Logger` instances. | Python `logging`. |
| **`src/nmt/utils/seed.py`** | Deterministically seeds Python `random`, `numpy`, `torch` (CPU/CUDA), and `transformers` RNGs. | Integer `seed` + deterministic flag. | Reproducible random state across runs. | `random`, `os`, `numpy`, `torch`. |
| **`src/nmt/utils/device.py`** | Auto-detects best compute device (`cuda`, `mps`, `cpu`), optimal mixed-precision dtype (`bf16`/`fp16`/`fp32`), and hardware telemetry (GPU name, VRAM). | Preferred device/precision strings from config. | `(torch.device, torch.dtype)` and hardware info dict. | `torch`. |
| **`src/nmt/utils/io.py`** | Atomic JSON/JSONL/YAML readers & writers (`write -> .tmp -> os.replace`), SHA-256 file/directory hashing, and safe directory creation. | Paths and serializable Python objects. | Crash-safe persisted files and hex digest strings. | `json`, `hashlib`, `os`, `pathlib`, `PyYAML`. |

---

### 10.5 Source Package — Dataset Processing (`src/nmt/data/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`src/nmt/data/`** | End-to-end English–Vietnamese parallel dataset ingestion, normalization, filtering, splitting, and tokenization package. | Raw corpora + `DataConfig` + tokenizer/adapter. | Clean Parquet splits, `data_manifest.json`, tokenized `DatasetDict`. | `datasets`, `pyarrow`, `pandas`, `nmt.config`, `nmt.utils`. |
| **`src/nmt/data/__init__.py`** | Re-exports `DatasetPipeline`, `EnViCleaner`, `PairFilter`, and `TokenizationPipeline`. | Internal data modules. | Public `nmt.data` API. | `pipeline.py`, `cleaners.py`, `filters.py`, `tokenizer_pipeline.py`. |
| **`src/nmt/data/loaders.py`** | Implements format-specific corpus loaders (Hugging Face Hub, parallel `.en`/`.vi` text files, TSV, JSONL) normalizing everything into canonical interim records. | `DataConfig` source specs + raw files/HF dataset names. | Standardized `Dataset` / DataFrame (`id`, `src_en`, `tgt_vi`, `source_dataset`, `domain`, `orig_split`). | `datasets`, `pandas`, `nmt.utils.io`. |
| **`src/nmt/data/cleaners.py`** | En–Vi text normalizer enforcing Unicode `NFC`, optional Vietnamese tone-mark harmonization, HTML unescaping, control-char stripping, and whitespace normalization. | Raw `src_en` and `tgt_vi` strings + normalization config. | Normalized, clean `(src_en, tgt_vi)` pairs. | `unicodedata`, `html`, `re`. |
| **`src/nmt/data/filters.py`** | Quality filtering & deduplication engine enforcing min/max lengths, asymmetric En–Vi length ratios, source-copy rejection, symbol noise limits, and optional language-ID verification. | Cleaned parallel table + filter thresholds. | Filtered table + structured rejection statistics dict (counts by drop reason). | `pandas`, `re`, optional `langid`. |
| **`src/nmt/data/splitter.py`** | Leakage-safe dataset splitter preserving official splits (while scrubbing train-vs-eval source overlap) or creating stratified group splits by normalized `src_en`. | Filtered parallel table + split ratios + seed. | Disjoint `train`, `validation`, and `test` DataFrames with zero source leakage. | `pandas`, `numpy`, `nmt.utils.seed`. |
| **`src/nmt/data/tokenizer_pipeline.py`** | Applies active `BaseModelAdapter` prefixes/language tokens, tokenizes source & target batches, constructs `DataCollatorForSeq2Seq`, and manages hashed disk cache. | Processed Parquet splits + `BaseModelAdapter` + tokenizer + `ModelConfig`. | Tokenized `DatasetDict` + `DataCollatorForSeq2Seq`. | `datasets`, `transformers`, `nmt.models.base`, `nmt.utils.io`. |
| **`src/nmt/data/pipeline.py`** | High-level orchestrator chaining `loaders -> cleaners -> filters -> splitter`, writing Parquet artifacts, and emitting `data_manifest.json` with hashes and length histograms. | `DataConfig` + global seed. | `data/processed/<name>/{train,validation,test}.parquet` + `data_manifest.json`. | `loaders.py`, `cleaners.py`, `filters.py`, `splitter.py`, `nmt.utils`. |

---

### 10.6 Source Package — Models & Adapters (`src/nmt/models/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`src/nmt/models/`** | Model-agnostic Seq2Seq loading, En–Vi formatting adapters, and PEFT/LoRA integration layer. | `ModelConfig`, optional `LoRAConfig`, pretrained ID or local checkpoint path. | Ready-to-train or ready-to-infer `(model, tokenizer, adapter)` bundles. | `torch`, `transformers`, `peft`, `nmt.config`, `nmt.utils`. |
| **`src/nmt/models/__init__.py`** | Re-exports `ModelFactory`, `BaseModelAdapter`, and `get_adapter()`. | Internal model modules. | Public `nmt.models` API. | `base.py`, `adapters.py`, `factory.py`. |
| **`src/nmt/models/base.py`** | Defines abstract `BaseModelAdapter` contract (`format_source`, `format_target`, `configure_tokenizer`, `get_generation_kwargs`, `clean_decoded_output`) and `LoadedModelBundle` dataclass. | Raw text lists, tokenizer, decoding config. | Formatted strings and generation keyword args. | `abc`, `dataclasses`, `transformers`. |
| **`src/nmt/models/adapters.py`** | Concrete adapter implementations and registry (`EnViT5Adapter`, `MarianMTAdapter`, `NLLBAdapter`, `VinAITranslateAdapter`) handling model-specific En–Vi prefixes, language codes, and BOS tokens. | Adapter key (e.g., `"envit5"`, `"marian"`, `"nllb"`, `"vinai"`) + texts/tokenizers. | Model-compatible inputs, generation kwargs, and prefix-stripped Vietnamese outputs. | `base.py`, `transformers`. |
| **`src/nmt/models/peft_utils.py`** | Wraps Seq2Seq models with LoRA adapters (`get_peft_model`), detects LoRA checkpoints on disk, loads `PeftModel`, logs trainable parameter percentages, and supports `merge_and_unload()`. | Base `PreTrainedModel`, `LoRAConfig`, or LoRA checkpoint path. | LoRA-wrapped model (training) or merged/attached inference model. | `peft`, `transformers`, `nmt.config.schemas`. |
| **`src/nmt/models/factory.py`** | Single factory entrypoint (`ModelFactory.load(...)`) resolving pretrained Hub models, local full fine-tuned checkpoints, or base + LoRA adapters onto the target device/dtype with optional gradient checkpointing. | `ModelConfig`, checkpoint path (optional), `LoRAConfig` (optional), mode (`train`/`eval`/`infer`). | `LoadedModelBundle(model, tokenizer, adapter, device, dtype, metadata)`. | `adapters.py`, `peft_utils.py`, `nmt.utils.device`, `transformers`. |

---

### 10.7 Source Package — Inference Engine (`src/nmt/inference/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`src/nmt/inference/`** | Production-ready translation engine handling long documents, micro-batching, configurable decoding, and Vietnamese post-processing. | Raw English text(s) + `LoadedModelBundle` + `DecodingConfig`. | Structured `TranslationResult` object(s). | `torch`, `transformers`, `nmt.models`, `nmt.config`, `nmt.utils`. |
| **`src/nmt/inference/__init__.py`** | Re-exports `Translator`, `DecodingConfig`, and `TranslationResult`. | Internal inference modules. | Public `nmt.inference` API. | `translator.py`, `decoding.py`. |
| **`src/nmt/inference/segmenter.py`** | Paragraph-preserving English sentence splitter and token-budget chunker ensuring long documents are split cleanly without mid-word truncation and can be losslessly reassembled. | Raw English text, tokenizer, `max_source_length`. | List of `TextChunk` records with paragraph/sentence reconstruction indices. | `re`, `dataclasses`, `transformers`. |
| **`src/nmt/inference/postprocessor.py`** | Applies adapter prefix removal, Unicode NFC enforcement, Vietnamese punctuation/whitespace cleanup, and chunk-to-paragraph reassembly. | Decoded chunk strings + original chunk layout metadata + `BaseModelAdapter`. | Clean, properly formatted Vietnamese translation string(s). | `unicodedata`, `re`, `nmt.models.base`. |
| **`src/nmt/inference/decoding.py`** | Defines decoding presets (`fast_greedy`, `balanced_beam`, `high_quality_beam`) and merges user overrides into validated Hugging Face `GenerationConfig` kwargs. | `DecodingConfig` + optional per-request overrides + `BaseModelAdapter`. | Validated dict of kwargs for `model.generate()`. | `nmt.config.schemas`, `nmt.models.base`. |
| **`src/nmt/inference/translator.py`** | Core `Translator` class implementing `translate(text)`, `translate_batch(texts)`, and `translate_file(in_path, out_path)` with length-sorted micro-batching, `torch.inference_mode()`, and latency/token telemetry. | Single string, list of strings, or file path + optional `DecodingConfig`. | `TranslationResult` / `list[TranslationResult]` containing Vietnamese text, token counts, latency, and model metadata. | `segmenter.py`, `decoding.py`, `postprocessor.py`, `nmt.models.base`, `torch`. |

---

### 10.8 Source Package — Fine-Tuning Engine (`src/nmt/training/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`src/nmt/training/`** | Manages the complete Seq2Seq fine-tuning lifecycle (Full or LoRA) with generation-based validation, early stopping, qualitative sample logging, and resumability. | `AppConfig`, tokenized datasets, `LoadedModelBundle`, `RunManager`, `CheckpointManager`. | Trained checkpoints in `checkpoints/runs/<run_id>/` and telemetry in `experiments/runs/<run_id>/`. | `torch`, `transformers`, `accelerate`, `nmt.data`, `nmt.models`, `nmt.tracking`, `nmt.evaluation.metrics`. |
| **`src/nmt/training/__init__.py`** | Re-exports `NMTFineTuner`. | Internal training modules. | Public `nmt.training` API. | `trainer.py`. |
| **`src/nmt/training/metrics_hook.py`** | Builds the `compute_metrics(eval_preds)` callback for `Seq2SeqTrainer`: decodes predicted token IDs & `-100`-masked labels, applies adapter cleanup, and returns validation `SacreBLEU`, `chrF2++`, and avg generated length. | `(predictions, label_ids)` numpy arrays + tokenizer + `BaseModelAdapter`. | Dict of scalar validation metrics (`bleu`, `chrf`, `gen_len`). | `numpy`, `nmt.models.base`, `nmt.evaluation.metrics`. |
| **`src/nmt/training/callbacks.py`** | Custom Trainer callbacks: `JsonlTelemetryCallback` (writes `train_metrics.jsonl`), `SampleTranslationCallback` (logs fixed probe En->Vi translations per epoch), and checkpoint metadata hook. | Trainer state, logs, model, fixed validation probe sentences. | Appended `train_metrics.jsonl` entries, `val_samples/epoch_XX.jsonl`, TensorBoard text logs. | `transformers`, `nmt.utils.io`, `nmt.models.base`. |
| **`src/nmt/training/trainer.py`** | `NMTFineTuner` orchestrator: configures `Seq2SeqTrainingArguments`, attaches `EarlyStoppingCallback` & custom callbacks, handles `--resume-from`, executes `.train()`, exports `best/` checkpoint with `checkpoint_meta.json`, and updates `ExperimentRegistry`. | `AppConfig`, optional `resume_from` path. | Completed `RunSummary` (best metrics, best checkpoint path, run duration). | `metrics_hook.py`, `callbacks.py`, `nmt.data`, `nmt.models`, `nmt.tracking`, `transformers`. |

---

### 10.9 Source Package — Evaluation & Diagnostics (`src/nmt/evaluation/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`src/nmt/evaluation/`** | Offline benchmarking, statistical significance testing, efficiency profiling, and linguistic error analysis suite. | Test Parquet split, candidate model(s)/checkpoint(s), `EvalConfig`. | `metrics.json`, `predictions.jsonl`, `error_analysis.json`, `report.md`, comparison artifacts. | `sacrebleu`, optional `bert_score`/`comet`, `nmt.inference`, `nmt.data`, `nmt.tracking`. |
| **`src/nmt/evaluation/__init__.py`** | Re-exports `BenchmarkEvaluator`, `compute_corpus_metrics()`, and `ReportGenerator`. | Internal evaluation modules. | Public `nmt.evaluation` API. | `evaluator.py`, `metrics.py`, `reporter.py`. |
| **`src/nmt/evaluation/metrics.py`** | Stateless metric functions computing corpus & sentence `SacreBLEU` (preserving exact signature), `chrF2++`, `TER`, and optional `BERTScore` / `COMET`. | Lists of hypothesis strings, reference strings (and sources for COMET). | Structured metric dicts (corpus scores + per-sentence scores). | `sacrebleu`, optional `bert_score`, `comet`. |
| **`src/nmt/evaluation/significance.py`** | Performs paired bootstrap resampling comparing a candidate fine-tuned system against a baseline system on the same test set. | Baseline hypotheses, candidate hypotheses, references, `n_resamples`. | Delta BLEU/chrF, 95% confidence interval, $p$-value, and statistical significance flag. | `sacrebleu`, `numpy`. |
| **`src/nmt/evaluation/error_analysis.py`** | Computes length-bucket and domain-slice metrics, identifies top-K improvements/regressions vs. baseline, and flags worst-K failures with heuristic error tags (copy, length mismatch, repetition). | Sources, references, candidate hypotheses, optional baseline hypotheses, domain metadata. | `error_analysis.json` dict with slice tables and curated qualitative examples. | `metrics.py`, `pandas`, `re`. |
| **`src/nmt/evaluation/profiler.py`** | Benchmarks inference latency (`p50`, `p95`, `ms/sentence`), throughput (`sent/sec`, `tok/sec`), peak GPU VRAM / CPU RAM, and checkpoint size on disk. | `Translator` + warm-up & benchmark sample sentences + checkpoint path. | Efficiency profile dict included in `metrics.json`. | `time`, `torch`, `psutil` (optional), `nmt.inference`. |
| **`src/nmt/evaluation/reporter.py`** | Renders single-run `report.md` and multi-run `leaderboard.csv` / `comparison_report.md` plus optional Matplotlib charts (length-bucket BLEU, latency vs. quality). | Metric dicts, significance outputs, error analysis summaries, registry entries. | Markdown reports, CSV leaderboards, PNG/SVG plots. | `pandas`, optional `matplotlib`, `nmt.utils.io`. |
| **`src/nmt/evaluation/evaluator.py`** | `BenchmarkEvaluator` orchestrator loading test splits, running `Translator`, computing all metrics/profiles/error slices, persisting outputs under `experiments/runs/<run_id>/eval/<split>/`, and updating `ExperimentRegistry`. | `AppConfig`, `run_id` / checkpoint path, optional baseline predictions path for paired comparison. | Persisted evaluation artifact bundle + updated registry entry. | `metrics.py`, `significance.py`, `error_analysis.py`, `profiler.py`, `reporter.py`, `nmt.inference`, `nmt.tracking`. |

---

### 10.10 Source Package — Tracking & Storage Management (`src/nmt/tracking/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`src/nmt/tracking/`** | Reproducible experiment lifecycle, checkpoint retention, central registry indexing, and production promotion logic. | `AppConfig`, run IDs, metric summaries, checkpoint directories. | Structured folders and atomic JSON/YAML metadata in `checkpoints/` and `experiments/`. | `nmt.config`, `nmt.utils`, Python stdlib (`subprocess`, `shutil`). |
| **`src/nmt/tracking/__init__.py`** | Re-exports `RunManager`, `CheckpointManager`, and `ExperimentRegistry`. | Internal tracking modules. | Public `nmt.tracking` API. | `run_manager.py`, `checkpoint_manager.py`, `registry.py`. |
| **`src/nmt/tracking/run_manager.py`** | Generates canonical `run_id`, initializes `experiments/runs/<run_id>/` and `checkpoints/runs/<run_id>/`, saves `config_resolved.yaml`, and records `run_metadata.json` (git SHA, dirty status, library versions, GPU, seed). | `AppConfig`, optional tag/explicit `run_id`. | `RunContext` containing resolved directory paths and metadata. | `nmt.utils.io`, `nmt.utils.device`, `nmt.config.loader`. |
| **`src/nmt/tracking/checkpoint_manager.py`** | Enforces Top-K + `last/` retention rules, writes `checkpoint_meta.json` (SHA-256 digest, step/epoch, val scores, LoRA vs. full type), prunes stale optimizer states, and handles promotion into `checkpoints/production/`. | Checkpoint paths, metric scores, retention config. | Cleanly pruned `checkpoints/runs/<run_id>/` and verified `checkpoints/production/current/` + `production_manifest.json`. | `shutil`, `nmt.utils.io`. |
| **`src/nmt/tracking/registry.py`** | Thread/crash-safe CRUD interface over `experiments/registry.json` supporting run registration, status/metric updates, leaderboard queries, and resolving model aliases (`production`, `baseline`, or `<run_id>`). | Run summaries, eval metrics, query filters. | Updated `experiments/registry.json` and structured run records. | `nmt.utils.io`, `pydantic`. |

---

### 10.11 Source Package — Translation Application (`src/nmt/app/`)

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`src/nmt/app/`** | User-facing application layer containing the terminal CLI, FastAPI REST server, and Streamlit interactive web UI. | End-user text, files, HTTP requests, `ServingConfig`. | Vietnamese translations via terminal, JSON API, or web interface. | `nmt.inference`, `nmt.tracking`, `fastapi`, `uvicorn`, `streamlit`, `httpx`, `typer`. |
| **`src/nmt/app/__init__.py`** | Marks `nmt.app` subpackage. | None. | Package namespace. | None. |
| **`src/nmt/app/cli.py`** | Command-line translation utility supporting single-text translation, interactive REPL, stdin piping, file translation, and listing registered models. | CLI args/flags (`--model`, `--beams`, `--input-file`, `--output-file`) or stdin. | Translated Vietnamese text to stdout or output file. | `typer` (or `argparse`), `nmt.inference.translator`, `nmt.tracking.registry`. |
| **`src/nmt/app/api/`** | Decoupled FastAPI backend serving translation, comparison, batch/file translation, and model metadata endpoints. | HTTP requests + `ServingConfig`. | JSON responses and translated file downloads. | `fastapi`, `uvicorn`, `pydantic`, `nmt.inference`, `nmt.tracking`. |
| **`src/nmt/app/api/__init__.py`** | Exports FastAPI app factory `create_app()`. | Internal API modules. | Public `nmt.app.api` interface. | `server.py`. |
| **`src/nmt/app/api/schemas.py`** | Pydantic request/response contracts (`TranslateRequest`, `TranslateResponse`, `BatchTranslateRequest`, `CompareRequest`, `CompareResponse`, `ModelInfo`, `HealthResponse`). | Raw JSON HTTP payloads. | Validated request objects and OpenAPI-documented JSON schemas. | `pydantic`. |
| **`src/nmt/app/api/model_manager.py`** | Thread-safe LRU model loader & cache mapping logical model keys (`production`, `baseline`, `<run_id>`) to live `Translator` instances while respecting `max_loaded_models` VRAM limits. | `ServingConfig`, `ExperimentRegistry`, requested `model_key`. | Active `Translator` instance + model metadata; clean eviction/GC on cache overflow. | `threading`, `collections.OrderedDict`, `torch`, `nmt.models.factory`, `nmt.inference.translator`, `nmt.tracking.registry`. |
| **`src/nmt/app/api/routes.py`** | FastAPI `APIRouter` implementing `/health`, `/ready`, `/api/v1/models`, `/api/v1/translate`, `/api/v1/translate/batch`, `/api/v1/compare`, and `/api/v1/translate/file`. | Validated Pydantic requests / uploaded files + `ModelManager` dependency. | Structured translation responses, comparison payloads, or downloadable `.txt`/`.csv` streams. | `fastapi`, `schemas.py`, `model_manager.py`, `nmt.inference.decoding`. |
| **`src/nmt/app/api/server.py`** | FastAPI application factory (`create_app()`), lifespan startup/shutdown hooks (preload default model, release GPU memory on shutdown), CORS middleware, exception handlers, and Uvicorn runner. | `ServingConfig`. | Running HTTP/REST API server (`http://host:port`, Swagger UI at `/docs`). | `fastapi`, `uvicorn`, `routes.py`, `model_manager.py`, `nmt.config`. |
| **`src/nmt/app/ui/`** | Interactive web interface decoupling presentation from model execution. | User interactions in browser + backend API URL. | Rendered interactive web app. | `streamlit`, `httpx`, `pandas`. |
| **`src/nmt/app/ui/__init__.py`** | Marks `nmt.app.ui` subpackage. | None. | Package namespace. | None. |
| **`src/nmt/app/ui/api_client.py`** | Typed HTTP client wrapping FastAPI endpoints with timeout handling, retry/error formatting, and health polling. | FastAPI base URL + user inputs/files. | Parsed Python response dicts/models or user-friendly error objects. | `httpx`, `nmt.app.api.schemas`. |
| **`src/nmt/app/ui/streamlit_app.py`** | Multi-tab Streamlit frontend: (1) Single Translate with decoding controls, (2) Side-by-Side Baseline vs. Fine-Tuned Compare, (3) Batch `.txt`/`.csv` Upload & Export, (4) Experiment Leaderboard Dashboard. | User text/files/sliders + `api_client.py` responses + `experiments/registry.json`. | Interactive browser UI for translation demos and result exploration. | `streamlit`, `pandas`, `api_client.py`. |

---

### 10.12 Orchestration Scripts, Notebooks, Tests & Documentation

| Path | Purpose | Inputs | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **`scripts/`** | Thin executable entrypoints bridging CLI flags and YAML configs to `src/nmt/` pipelines. | CLI args (`--config`, `--override`, `--run-id`, etc.). | Pipeline execution artifacts & exit codes. | `src/nmt/`. |
| **`scripts/prepare_data.py`** | Runs the end-to-end dataset ingestion, cleaning, filtering, splitting, and manifest generation pipeline. | `--data-config configs/data/<name>.yaml` + optional overrides. | `data/processed/<name>/*.parquet` + `data_manifest.json`. | `nmt.config`, `nmt.data.pipeline`. |
| **`scripts/train.py`** | Launches a full or LoRA fine-tuning run with optional checkpoint resumption. | `--data-config`, `--model-config`, `--train-config`, optional `--resume-from`, `--tag`. | Trained checkpoints in `checkpoints/runs/<run_id>/`, logs in `experiments/runs/<run_id>/`, updated `registry.json`. | `nmt.config`, `nmt.training.trainer`. |
| **`scripts/evaluate.py`** | Evaluates either a pretrained baseline model or a fine-tuned checkpoint on a processed split, optionally running paired significance & error comparison against a baseline. | `--model-config` or `--run-id`, `--data-config`, `--eval-config`, optional `--baseline-preds`. | `experiments/runs/<run_id>/eval/<split>/{metrics.json, predictions.jsonl, error_analysis.json, report.md}`. | `nmt.config`, `nmt.evaluation.evaluator`. |
| **`scripts/compare_runs.py`** | Aggregates metrics across multiple completed runs from `registry.json`, runs pairwise significance checks, and builds comparative tables & charts. | List of `--run-ids` (or `--all-evaluated`) + `--split`. | `experiments/comparisons/<id>/{leaderboard.csv, comparison_report.md, charts/}`. | `nmt.tracking.registry`, `nmt.evaluation.significance`, `nmt.evaluation.reporter`. |
| **`scripts/promote_model.py`** | Verifies test evaluation completeness & checksums for a chosen `run_id`, then promotes its `best/` checkpoint into `checkpoints/production/current/`. | `--run-id <run_id>` (and optional `--dry-run`). | Updated `checkpoints/production/current/`, `production_manifest.json`, and `registry.json` promoted flag. | `nmt.tracking.checkpoint_manager`, `nmt.tracking.registry`. |
| **`scripts/run_app.py`** | Convenience launcher to start the FastAPI server, Streamlit UI, or both together for local development/demo. | `--mode {api,ui,both}`, `--app-config configs/app/serving.yaml`. | Running local API and/or web UI processes. | `uvicorn`, `streamlit`, `nmt.app`. |
| **`notebooks/`** | Exploratory and visualization notebooks kept strictly separate from production pipelines. | Processed datasets & evaluation JSONL/JSON outputs. | Exploratory plots, data quality checks, and presentation visuals. | `jupyter`, `pandas`, `matplotlib`, `nmt.utils`. |
| **`notebooks/01_eda_dataset.ipynb`** | Interactive audit of raw vs. cleaned En–Vi corpora: length distributions, En/Vi ratio scatter plots, drop-reason charts, and sample inspection. | `data/processed/<name>/*.parquet` + `data_manifest.json`. | EDA figures and data insights. | `pandas`, `matplotlib`/`seaborn`. |
| **`notebooks/02_error_analysis_viz.ipynb`** | Visual comparison of Baseline vs. Fine-Tuned models: training curves, length-bucket BLEU heatmaps, and qualitative error taxonomy review. | `experiments/runs/<run_id>/` & `experiments/comparisons/`. | Diagnostic charts for final report/presentation. | `pandas`, `matplotlib`/`seaborn`. |
| **`tests/`** | Automated verification suite guarding data integrity, model adapters, metrics, pipelines, and serving contracts. | Synthetic tiny En–Vi fixtures & mocked/tiny Seq2Seq models. | `pytest` pass/fail report & coverage metrics. | `pytest`, `httpx`, `src/nmt/`. |
| **`tests/conftest.py`** | Shared pytest fixtures: tiny En–Vi sample parallel dataset, temporary storage directories, mock/tiny Seq2Seq model bundle, and FastAPI `TestClient`. | Pytest runtime. | Reusable isolated fixtures for unit & integration tests. | `pytest`, `tmp_path`, `fastapi.testclient`. |
| **`tests/unit/`** | Fast, isolated unit tests running in seconds on CPU with zero network calls. | Individual functions & classes. | Unit verification results. | `pytest`. |
| **`tests/unit/test_config.py`** | Validates YAML merging, CLI override parsing, and rejection of invalid schema parameters. | Sample YAML snippets & overrides. | Config loader correctness verification. | `nmt.config`. |
| **`tests/unit/test_data_cleaning.py`** | Tests Unicode NFC conversion (NFD->NFC Vietnamese diacritics), tone normalization, asymmetric En–Vi length-ratio filtering, deduplication, and zero-leakage splitting. | Edge-case En–Vi pairs (NFD diacritics, HTML, duplicates, untranslated copies). | Data hygiene correctness verification. | `nmt.data.{cleaners,filters,splitter}`. |
| **`tests/unit/test_model_adapters.py`** | Verifies prompt/prefix formatting (`en: `/`vi: `), language code configuration, and prefix stripping across EnViT5, MarianMT, NLLB, and VinAI adapters. | Sample strings & mock tokenizers. | Adapter contract compliance verification. | `nmt.models.adapters`. |
| **`tests/unit/test_segmenter_postprocessor.py`** | Verifies paragraph preservation, sentence splitting around abbreviations, token-budget chunking, and faithful Vietnamese reassembly. | Multi-paragraph & overly long English documents. | Segmentation/reassembly integrity verification. | `nmt.inference.{segmenter,postprocessor}`. |
| **`tests/unit/test_metrics.py`** | Verifies deterministic `SacreBLEU`, `chrF2++`, `TER`, paired bootstrap significance, and length-bucket slicing on known reference fixtures. | Fixed reference/hypothesis toy corpora. | Metric calculation accuracy verification. | `nmt.evaluation.{metrics,significance,error_analysis}`. |
| **`tests/integration/`** | End-to-end smoke tests verifying cross-module wiring on tiny synthetic data/models. | Temporary workspaces + tiny fixtures. | End-to-end pipeline contract verification. | `pytest`, `src/nmt/`. |
| **`tests/integration/test_data_pipeline.py`** | Runs full `DatasetPipeline` on a synthetic raw corpus and verifies Parquet outputs, zero split overlap, and `data_manifest.json` schema. | Synthetic raw TSV/JSONL fixtures. | Verified processed dataset & manifest. | `nmt.data.pipeline`. |
| **`tests/integration/test_inference_pipeline.py`** | Runs `Translator` end-to-end with a tiny local randomly-initialized Seq2Seq model across single, batch, and multi-paragraph inputs. | Tiny Seq2Seq model fixture + sample English texts. | Verified `TranslationResult` outputs & order preservation. | `nmt.inference.translator`, `nmt.models`. |
| **`tests/integration/test_training_smoke.py`** | Executes a 1-epoch / 2-step smoke fine-tune (both full and LoRA) on 8 synthetic pairs, confirming checkpoint creation, `registry.json` update, and checkpoint reload. | Tiny model + 8 synthetic pairs. | Verified training + tracking + reload round-trip. | `nmt.training`, `nmt.tracking`. |
| **`tests/integration/test_api_endpoints.py`** | Exercises `/health`, `/ready`, `/models`, `/translate`, `/translate/batch`, `/compare`, and `/translate/file` via `TestClient` with a mocked `ModelManager`. | HTTP payloads & sample uploaded files. | Verified status codes, schemas, and error handling. | `fastapi.testclient`, `nmt.app.api`. |
| **`docs/`** | Project architecture records and experimental methodology documentation. | Design specifications & experiment plans. | Maintained technical reference documents. | Markdown / Mermaid. |
| **`docs/architecture.md`** | Persistent repository copy of this approved architecture blueprint (updated as the system evolves). | Approved design document. | Team/grading architectural reference. | None. |
| **`docs/experiment_protocol.md`** | Standardized experimental guidelines: baseline setup, hyperparameter sweep checklist, fair evaluation rules, and ablation reporting template. | Research protocol & evaluation standards. | Reproducible experiment execution handbook. | `configs/`. |

---

## 11. Open Decisions & Confirmation Before Implementation

Before I begin implementing the codebase, please review this architecture and confirm or specify any project-specific requirements:

1. **Primary Pretrained Base Model(s)**: Which base model(s) should be configured as the primary default? (Recommended starting pair: `VietAI/envit5-translation` or `Helsinki-NLP/opus-mt-en-vi` for fast iteration, plus `facebook/nllb-200-distilled-600M` if multilingual comparison is desired.)
2. **Primary Dataset(s)**: Which En–Vi corpus will you use (e.g., **IWSLT'15 En–Vi**, **PhoMT**, **MTet**, or a custom domain dataset)?
3. **Translation Direction**: Strictly **English → Vietnamese (En→Vi)**, or should we also support **bidirectional En↔Vi**?
4. **Hardware & Fine-Tuning Mode**: Will training run on a local NVIDIA GPU (how much VRAM?), Google Colab/Kaggle, or CPU? This determines whether Full Fine-Tuning or LoRA is the default preset.
5. **Application UI & Serving**: Does **FastAPI + Streamlit** fit your requirements, or do you prefer **Gradio** (or CLI-only)?
6. **Optional Semantic Metrics**: Should we include only fast CPU-friendly metrics (`SacreBLEU`, `chrF2++`, `TER`) by default, or also install heavier neural metrics (`BERTScore` / `COMET`)?
