#!/usr/bin/env bash
# Large cards: pod_bench.sh for the fast models up to a large batch, then the slow models up to a smaller one
# (a 40-step graph per step at 16384 sprites takes minutes per call). Run from the repository folder.
set -euo pipefail
COND=${1:-}
BATCHES="${FAST_BATCHES:-1 64 256 1024 4096 16384}" MODELS="student-2-step student-5-step" bash scripts/pod_bench.sh $COND
mv pod-out/bench.json pod-out/bench-fast.json; mv pod-out/bench.log pod-out/bench-fast.log
export PYTHONUNBUFFERED=1 PYTHONPATH=. HF_HUB_DISABLE_XET=1
.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
for n in ("student-20-step", "guidance-40-step"):
    hf_hub_download("ThalisAI/solstice-62m-pixel-art", f"pytorch/d62-1211/{n}.safetensors", local_dir="models")
PY
M=models/pytorch/d62-1211
.venv/bin/python -m solstice_flare.bench $M/student-20-step.safetensors $M/guidance-40-step.safetensors ${COND:+--conditions $COND} \
  --batches ${SLOW_BATCHES:-1 64 256 1024 4096} --json pod-out/bench-slow.json 2>&1 | grep --line-buffered -v "knobs\|warn_once" | tee pod-out/bench-slow.log
