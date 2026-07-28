#!/usr/bin/env bash
set -euo pipefail

export HF_HOME="${HF_HOME:-/cache/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN

python -m pip install --disable-pip-version-check -q -r requirements.txt
torchrun --standalone --nproc_per_node=8 train.py --config configs/experiment.json
