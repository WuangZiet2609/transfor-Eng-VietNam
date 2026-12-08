# English–Vietnamese Neural Machine Translation (En–Vi NMT)

A modular, config-driven English–Vietnamese Neural Machine Translation system supporting dataset engineering, model-agnostic Seq2Seq fine-tuning (Full & LoRA), reproducible evaluation with statistical significance testing, checkpoint/experiment tracking, and a decoupled FastAPI + Streamlit + CLI translation application.

## Architecture Overview

See [docs/architecture.md](docs/architecture.md) for the full layered design, pipeline diagrams, and directory specifications, and [docs/experiment_protocol.md](docs/experiment_protocol.md) for reproducible benchmarking guidelines.

## Quickstart

### Chạy thử mô hình có sẵn và ghi báo cáo

Sau khi cài thư viện, chạy từ thư mục gốc trên Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/run_baseline.py
```

Lệnh dùng MarianMT trên CPU để dịch ba câu mẫu. Lần đầu cần Internet để tải mô hình từ Hugging Face. Bạn có thể truyền câu tiếng Anh của mình, mỗi câu trong một cặp dấu ngoặc kép:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/run_baseline.py "Hello, how are you?" "I live in Vietnam."
```

Mỗi lần chạy ghi thêm vào `baocao.txt` ở thư mục gốc theo thứ tự gọi mô hình, nạp mô hình, truyền từng câu tiếng Anh và nhận bản dịch tiếng Việt. Báo cáo ghi thời gian chạy và lỗi nếu có. Đây là bước dịch thử bằng mô hình gốc. Bước 3 bên dưới chạy đánh giá trên tập test để lấy BLEU và chrF.

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Prepare Dataset

```bash
python3 scripts/prepare_data.py --data-config configs/data/iwslt15_envi.yaml
```

### 3. Evaluate Pretrained Baseline

```bash
python3 scripts/evaluate.py \
  --data-config configs/data/iwslt15_envi.yaml \
  --model-config configs/models/envit5_base.yaml \
  --eval-config configs/evaluation/standard_eval.yaml \
  --tag baseline
```

### 4. Fine-Tune (Full or LoRA)

```bash
# Full fine-tuning (e.g., EnViT5 or MarianMT)
python3 scripts/train.py \
  --data-config configs/data/iwslt15_envi.yaml \
  --model-config configs/models/envit5_base.yaml \
  --train-config configs/training/full_finetune.yaml \
  --tag envit5_iwslt15

# Parameter-efficient LoRA fine-tuning (e.g., NLLB-200-600M)
python3 scripts/train.py \
  --data-config configs/data/iwslt15_envi.yaml \
  --model-config configs/models/nllb_200_distilled_600m.yaml \
  --train-config configs/training/lora_finetune.yaml \
  --tag nllb_lora
```

### 5. Evaluate Fine-Tuned Run & Compare

```bash
python3 scripts/evaluate.py \
  --run-id <RUN_ID> \
  --data-config configs/data/iwslt15_envi.yaml \
  --eval-config configs/evaluation/standard_eval.yaml

python3 scripts/compare_runs.py --all-evaluated
```

### 6. Promote Best Checkpoint & Launch Translation App

```bash
python3 scripts/promote_model.py --run-id <RUN_ID>
python3 scripts/run_app.py --mode both --app-config configs/app/serving.yaml
```

### 7. Terminal CLI Translation

```bash
nmt translate "Artificial intelligence is transforming modern software engineering."
```

### 8. Run Automated Tests

```bash
pytest
```
