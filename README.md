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

### Fine-tune MarianMT trên một phần PhoMT bằng CPU

Chấp nhận điều khoản truy cập trên trang PhoMT chính thức của VinAI, tải bộ dữ liệu và giải nén vào `data/raw/PhoMT`. Thư mục `detokenization` cần chứa `train/train.en` và `train/train.vi`, `dev/dev.en` và `dev/dev.vi`, `test/test.en` và `test/test.vi`. Nếu giải nén ở nơi khác, dùng `--data-dir "đường dẫn đến thư mục PhoMT hoặc detokenization"`. [PhoMT trên Hugging Face](https://huggingface.co/datasets/vinai/PhoMT)

Chạy lệnh sau trong PowerShell từ thư mục gốc của dự án.

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/train_phomt_cpu.py
```

Mặc định lệnh dùng CPU và chạy 1 epoch với tối đa 200 cặp train, 30 cặp validation và 50 cặp test. Số mẫu thực tế được ghi sau khi làm sạch. Script đọc tối đa bốn lần số mẫu yêu cầu từ đầu mỗi tập chính thức rồi lấy mẫu với seed cố định trong phần đã đọc. Có thể đổi số mẫu bằng `--train-samples`, `--val-samples`, `--test-samples` và số epoch bằng `--epochs`.

Script dùng cùng tập test và cấu hình dịch để tính BLEU và chrF2++ cho MarianMT gốc và checkpoint fine-tune. `baocao.txt` ghi thêm số mẫu, cấu hình, loss, điểm validation, điểm test trước và sau, cùng đường dẫn checkpoint dưới `checkpoints/runs/<RUN_ID>/best`.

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

## Phân tích lỗi dịch trên PhoMT

Trên cùng 50 cặp câu test PhoMT, MarianMT gốc đạt **BLEU 26,40** và **chrF2++ 45,43**. Sau 3 epoch fine-tune, checkpoint tốt nhất đạt **BLEU 27,69** và **chrF2++ 46,50**. Các nhận xét dưới đây đối chiếu câu nguồn, bản dịch tham chiếu và đầu ra của hai mô hình theo mã mẫu. Đường dẫn đến hai tệp `predictions.jsonl` nằm trong [sổ theo dõi thí nghiệm](experiments/registry.json).

| Mã mẫu | Loại lỗi | Nhận xét |
| --- | --- | --- |
| `phomt_test_103` | Chọn sai từ, đã sửa | Mô hình gốc dịch *birthmark* thành “giảm bớt”, làm sai ý câu. Sau fine-tune, mô hình dịch đúng là “vết bớt” và diễn đạt được mối liên hệ với các mạch máu tụ lại. |
| `phomt_test_68` | Chọn từ sai ngữ cảnh, sửa được một phần | Sau fine-tune, *chart* trong ngữ cảnh iTunes được dịch tự nhiên hơn từ “biểu đồ” thành “bảng xếp hạng”. Cả hai mô hình vẫn dịch *track* thành “đường đua” trong câu nói về một ca khúc. |
| `phomt_test_185` | Bỏ sót và đổi ý chính | Cả hai bản dịch làm mất hành động khử trùng. Đồng thời, chúng biến các địa điểm mà người nghi nhiễm từng ghé thành hành động đi thăm nghi phạm. |
| `phomt_test_130` | Sai tên riêng và thêm thông tin | Cả hai bản dịch nhầm tổ chức *Human Rights Watch* với một hội đồng nhân quyền. Bản fine-tune còn thêm “Hoa Kỳ” vào tên tổ chức. |

Điểm tổng thể tăng trên phần test này. Các ví dụ cho thấy fine-tune có thể cải thiện cách chọn từ theo ngữ cảnh, trong khi lỗi bỏ sót hành động và lỗi tên riêng vẫn xuất hiện. Điểm từng câu cũng nhạy với cách diễn đạt. Ở `phomt_test_47`, chrF2++ giảm dù việc đổi “Vì thế” thành “Do đó” vẫn giữ nghĩa.

Ứng dụng(streamlit) hiện tại có bốn chức năng chính được mô tả:
- Translate: Dịch câu hoặc đoạn văn.
- Compare Models: So sánh kết quả dịch của hai mô hình.
- Batch File Translation: Dịch hàng loạt thông qua file TXT, CSV.
- Experiment Dashboard: Theo dõi các kết quả thí nghiệm.