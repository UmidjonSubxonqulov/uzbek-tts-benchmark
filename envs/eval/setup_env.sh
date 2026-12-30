#!/usr/bin/env bash
# Creates envs/eval/.venv (Python 3.12) for the evaluation toolkit (eval/). Run on the cluster LOGIN node from
# anywhere (it cds to the repo root); it needs network (PyPI, download.pytorch.org). No model is downloaded here:
# judge weights come from `python -m eval.download` (eval/README.md). Idempotent. Steps:
#   1. uv venv envs/eval/.venv -p 3.12
#   2. torch 2.14.1+cu132 / torchaudio 2.11.1+cu132 from the PyTorch cu132 index (only these two)
#   3. envs/eval/requirements.in from PyPI (keeps the cu132 builds of step 2)
#   4. python -m eval.judges check-env  (imports incl. GigaAM's module-level ones; no model) -> envs/eval/check_env.json
#   5. uv pip freeze > envs/eval/requirements.lock
#   6. CPU tests of the toolkit (tests/test_eval_*.py; tiny random models, no weights)
# Usage: bash envs/eval/setup_env.sh [--no-tests]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RUN_TESTS=1
[ "${1:-}" = "--no-tests" ] && RUN_TESTS=0

UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
[ -x "$UV" ] || { echo "uv not found (set UV=/path/to/uv)"; exit 2; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
ENV_DIR="$ROOT/envs/eval"
PY="$ENV_DIR/.venv/bin/python"
TORCH_INDEX=https://download.pytorch.org/whl/cu132
# D-023: few BLAS / OpenMP threads also for the import checks and tests on the shared login node
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" \
  MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
log() { echo "[$(date -u +%FT%TZ)] $*"; }

log "1/6 venv (Python 3.12)"
[ -x "$PY" ] || "$UV" venv "$ENV_DIR/.venv" -p 3.12
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'

log "2/6 torch / torchaudio cu132"
"$UV" pip install -p "$PY" --index-url "$TORCH_INDEX" "torch==2.14.1" "torchaudio==2.11.1"
"$PY" -c 'import torch, torchaudio; assert torch.__version__ == "2.14.1+cu132", torch.__version__; assert torchaudio.__version__.startswith("2.11.1"), torchaudio.__version__; print("torch", torch.__version__, "cuda", torch.version.cuda)'

log "3/6 requirements (PyPI)"
"$UV" pip install -p "$PY" -r "$ENV_DIR/requirements.in"
"$PY" -c 'import torch, transformers; assert torch.__version__ == "2.14.1+cu132", torch.__version__; assert transformers.__version__ == "5.21.0", transformers.__version__; print("transformers", transformers.__version__)'

log "4/6 check-env"
HF_HUB_OFFLINE=1 "$PY" -m eval.judges check-env --write "$ENV_DIR/check_env.json"

log "5/6 lock"
"$UV" pip freeze -p "$PY" > "$ENV_DIR/requirements.lock"
wc -l "$ENV_DIR/requirements.lock"

if [ "$RUN_TESTS" = 1 ]; then
  log "6/6 CPU tests"
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 "$PY" -m pytest -q -p no:cacheprovider tests/test_eval_textnorm.py \
    tests/test_eval_metrics.py tests/test_eval_stats.py tests/test_eval_score.py tests/test_eval_select.py \
    tests/test_eval_judges.py
fi
log "done: envs/eval ready"
