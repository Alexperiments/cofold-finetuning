BENCHMARK := benchmarks/ca2-rf3-finetune-v1
MANIFEST := $(BENCHMARK)/manifest.json
DATASET ?= data/ca2
CHECKPOINTS ?= checkpoints
RUNS ?= runs
BASE_NAME := rf3_foundry_01_24_latest_remapped.ckpt
BASE := $(CHECKPOINTS)/$(BASE_NAME)
UPDATE ?= $(CHECKPOINTS)/structure.pt
OMP_NUM_THREADS ?= 2
UV ?= uv

GPU_UV := UV_PROJECT_ENVIRONMENT=.venv-rf3 $(UV)
CPU_UV := UV_PROJECT_ENVIRONMENT=.venv-eval $(UV)
GPU_PYTHON := OMP_NUM_THREADS=$(OMP_NUM_THREADS) $(GPU_UV) run --locked --only-group rf3 python
CPU_PYTHON := $(CPU_UV) run --locked --only-group eval python

.PHONY: help setup-gpu setup-cpu checkpoint train predict score

help:
	@echo "make setup-gpu  Install RF3 and fetch the checkpoint and CA2 data"
	@echo "make train      Fine-tune RF3 and save the structure update"
	@echo "make predict    Generate frozen and tuned predictions for both splits"
	@echo "make setup-cpu  Install the scoring tools and fetch CA2 data"
	@echo "make score      Score the four prediction directories"

setup-gpu: checkpoint
	$(GPU_UV) sync --locked --python 3.12 --only-group rf3
	$(GPU_PYTHON) scripts/fetch_ca2.py "$(MANIFEST)" "$(DATASET)"

setup-cpu:
	$(CPU_UV) sync --locked --python 3.11 --only-group eval
	$(CPU_PYTHON) scripts/fetch_ca2.py "$(MANIFEST)" "$(DATASET)"

checkpoint:
	@set -eu; \
	mkdir -p "$(CHECKPOINTS)"; \
	expected=$$(awk -v name="$(BASE_NAME)" '$$2 == name {print $$1}' "$(BENCHMARK)/checkpoints.sha256"); \
	if [ -f "$(BASE)" ]; then \
		printf '%s  %s\n' "$$expected" "$(BASE)" | sha256sum -c -; \
	else \
		tmp=$$(mktemp "$(BASE).XXXXXX"); \
		trap 'rm -f "$$tmp"' EXIT; \
		curl --fail --location --output "$$tmp" "https://files.ipd.uw.edu/pub/rf3/$(BASE_NAME)"; \
		printf '%s  %s\n' "$$expected" "$$tmp" | sha256sum -c -; \
		mv "$$tmp" "$(BASE)"; \
	fi

train:
	$(GPU_PYTHON) scripts/train_rf3.py "$(MANIFEST)" "$(DATASET)/references" "$(BASE)" "$(UPDATE)"

predict:
	@set -e; \
	for split in validation test; do \
		$(GPU_PYTHON) scripts/predict_rf3.py "$(MANIFEST)" rf3 "$(BASE)" "$(RUNS)/frozen-$$split" --split "$$split"; \
		$(GPU_PYTHON) scripts/predict_rf3.py "$(MANIFEST)" rf3 "$(BASE)" "$(RUNS)/tuned-$$split" --split "$$split" --structure-update "$(UPDATE)"; \
	done

score:
	@set -e; \
	for split in validation test; do \
		for arm in frozen tuned; do \
			run="$(RUNS)/$$arm-$$split"; \
			$(CPU_PYTHON) scripts/score_ca2.py "$(MANIFEST)" "$(DATASET)/references" "$(DATASET)/ccd" "$$run" --split "$$split" --predictions "$$run"; \
		done; \
	done
