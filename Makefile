PYTHON ?= python3
DATA_CONFIG ?= configs/data/iwslt15_envi.yaml
MODEL_CONFIG ?= configs/models/envit5_base.yaml
TRAIN_CONFIG ?= configs/training/full_finetune.yaml
EVAL_CONFIG ?= configs/evaluation/standard_eval.yaml
APP_CONFIG ?= configs/app/serving.yaml

.PHONY: install install-dev data train eval compare promote serve-web serve-api serve-ui serve-all test lint clean

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev,viz]"

data:
	$(PYTHON) scripts/prepare_data.py --data-config $(DATA_CONFIG)

train:
	$(PYTHON) scripts/train.py --data-config $(DATA_CONFIG) --model-config $(MODEL_CONFIG) --train-config $(TRAIN_CONFIG)

eval:
	$(PYTHON) scripts/evaluate.py --data-config $(DATA_CONFIG) --model-config $(MODEL_CONFIG) --eval-config $(EVAL_CONFIG)

compare:
	$(PYTHON) scripts/compare_runs.py --all-evaluated

promote:
	@test -n "$(RUN_ID)" || (echo "Usage: make promote RUN_ID=<run_id>" && exit 1)
	$(PYTHON) scripts/promote_model.py --run-id $(RUN_ID)

serve-web:
	$(PYTHON) scripts/run_app.py --mode web --app-config $(APP_CONFIG)

serve-api:
	$(PYTHON) scripts/run_app.py --mode api --app-config $(APP_CONFIG)

serve-ui:
	$(PYTHON) scripts/run_app.py --mode ui --app-config $(APP_CONFIG)

serve-all:
	$(PYTHON) scripts/run_app.py --mode both --app-config $(APP_CONFIG)

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src scripts tests

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
