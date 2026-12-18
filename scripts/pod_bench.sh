#!/usr/bin/env bash
# Time and check the engine on a fresh Linux GPU pod: uv, PyTorch from the PyTorch index, the d62-1211 Turbo models from
# Hugging Face. Run from the repository folder; results land in ./pod-out. Pass real text-encoder outputs as $1 (a
# conditions file, see check.py) for sprite numbers that mean something. BATCHES and MODELS override the batch sizes and
# the models timed.
set -euo pipefail
COND=${1:-}
BATCHES=${BATCHES:-1 64 256 1024}
MODELS=${MODELS:-student-2-step student-5-step student-10-step student-20-step guidance-40-step}
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1 UV_HTTP_TIMEOUT=120 PYTHONPATH=.
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x .venv/bin/python ] || uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
uv pip install --python .venv/bin/python numpy safetensors pillow huggingface_hub pytest
M=models/pytorch/d62-1211
MODELS="$MODELS" .venv/bin/python - <<'PY'
import os
from huggingface_hub import hf_hub_download
for n in os.environ["MODELS"].split():
    hf_hub_download("ThalisAI/solstice-62m-pixel-art", f"pytorch/d62-1211/{n}.safetensors", local_dir="models")
PY
mkdir -p pod-out
nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,power.limit --format=csv,noheader | tee pod-out/card.txt
[ -n "${SKIP_TESTS:-}" ] || .venv/bin/python -m pytest -q tests | tail -2
C=${COND:+--conditions $COND}
.venv/bin/python -m solstice_flare.check $M/student-5-step.safetensors $C 2>&1 | grep -v "knobs\|warn_once" | tee pod-out/check.log
.venv/bin/python -m solstice_flare.bench $C --batches $BATCHES --json pod-out/bench.json \
  $(for m in $MODELS; do echo $M/$m.safetensors; done) 2>&1 | grep --line-buffered -v "knobs\|warn_once" | tee pod-out/bench.log
