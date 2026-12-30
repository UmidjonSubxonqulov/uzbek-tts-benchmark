#!/usr/bin/env bash
# Creates envs/trackc/omnivoice/.venv (Python 3.12) for the OmniVoice adapter of recipes/trackc (Track C, D-034).
# Run on the cluster LOGIN node from anywhere (it cds to the repo root); it needs network (PyPI,
# download.pytorch.org). No model is downloaded here: the weights come from
# `python -m recipes.trackc.run download --model omnivoice` (recipes/trackc/README.md). Idempotent. Steps:
#   1. uv venv envs/trackc/omnivoice/.venv -p 3.12
#   2. torch 2.14.1+cu132 / torchaudio 2.11.1+cu132 from the PyTorch cu132 index (only these two)
#   3. envs/trackc/omnivoice/requirements.in from PyPI (keeps the cu132 builds of step 2); with
#      --transformers 5.3.0 (decision D9 fallback) transformers / huggingface-hub / tokenizers are resolved for 5.3.0
#   4. omnivoice 0.2.1 from its wheel with --no-deps --require-hashes (omnivoice.hashes.txt)
#   5. python -m recipes.trackc.run check-env -> envs/trackc/omnivoice/check_env.json (+ omnivoice_source.json:
#      every installed omnivoice file against the wheel RECORD); HF_HUB_OFFLINE=1, no weights needed
#   6. uv pip freeze > envs/trackc/omnivoice/requirements.lock
#   7. CPU tests tests/test_trackc_*.py (fakes; no weights, no GPU)
# Usage: bash envs/trackc/omnivoice/setup_env.sh [--no-tests] [--transformers 5.3.0]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
RUN_TESTS=1
TRANSFORMERS_PIN=5.21.0
while [ $# -gt 0 ]; do
  case "$1" in
    --no-tests) RUN_TESTS=0; shift ;;
    --transformers)
      [ $# -ge 2 ] || { echo "--transformers needs a version"; exit 2; }
      TRANSFORMERS_PIN="$2"; shift 2 ;;
    *) echo "usage: bash envs/trackc/omnivoice/setup_env.sh [--no-tests] [--transformers 5.3.0]"; exit 2 ;;
  esac
done
case "$TRANSFORMERS_PIN" in
  5.21.0|5.3.0) ;;
  *) echo "--transformers must be 5.21.0 (pin) or 5.3.0 (D9 fallback), got $TRANSFORMERS_PIN"; exit 2 ;;
esac

UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
[ -x "$UV" ] || { echo "uv not found (set UV=/path/to/uv)"; exit 2; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
ENV_DIR="$ROOT/envs/trackc/omnivoice"
PY="$ENV_DIR/.venv/bin/python"
TORCH_INDEX=https://download.pytorch.org/whl/cu132
# D-023 / D-024: few BLAS / OpenMP threads also for the import checks and tests on the shared login node
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" \
  MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export HF_HUB_DISABLE_TELEMETRY=1
log() { echo "[$(date -u +%FT%TZ)] $*"; }

log "1/7 venv (Python 3.12)"
[ -x "$PY" ] || "$UV" venv "$ENV_DIR/.venv" -p 3.12
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'

log "2/7 torch / torchaudio cu132"
"$UV" pip install -p "$PY" --index-url "$TORCH_INDEX" "torch==2.14.1" "torchaudio==2.11.1"
"$PY" -c 'import torch, torchaudio; assert torch.__version__ == "2.14.1+cu132", torch.__version__; assert torchaudio.__version__.startswith("2.11.1"), torchaudio.__version__; print("torch", torch.__version__, "cuda", torch.version.cuda)'

log "3/7 requirements (PyPI), transformers $TRANSFORMERS_PIN"
if [ "$TRANSFORMERS_PIN" = 5.21.0 ]; then
  "$UV" pip install -p "$PY" -r "$ENV_DIR/requirements.in"
else
  REQ="$(mktemp)"
  trap 'rm -f "$REQ"' EXIT
  grep -v -E '^(transformers|huggingface-hub|tokenizers)==' "$ENV_DIR/requirements.in" > "$REQ"
  echo "transformers==$TRANSFORMERS_PIN" >> "$REQ"
  "$UV" pip install -p "$PY" -r "$REQ"
fi
TRANSFORMERS_PIN="$TRANSFORMERS_PIN" "$PY" -c 'import os, torch, transformers; assert torch.__version__ == "2.14.1+cu132", torch.__version__; assert transformers.__version__ == os.environ["TRANSFORMERS_PIN"], transformers.__version__; from transformers import HiggsAudioV2TokenizerModel; print("transformers", transformers.__version__)'

log "4/7 omnivoice 0.2.1 (--no-deps, hash-checked wheel)"
"$UV" pip install -p "$PY" --no-deps --require-hashes -r "$ENV_DIR/omnivoice.hashes.txt"
"$PY" -c 'import importlib.metadata as m; v = m.version("omnivoice"); assert v == "0.2.1", v; print("omnivoice", v)'

log "5/7 check-env"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -m recipes.trackc.run check-env --system trackc_omnivoice_design \
  --write "$ENV_DIR/check_env.json"

log "6/7 lock"
"$UV" pip freeze -p "$PY" > "$ENV_DIR/requirements.lock"
wc -l "$ENV_DIR/requirements.lock"

if [ "$RUN_TESTS" = 1 ]; then
  log "7/7 CPU tests"
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 "$PY" -m pytest -q -p no:cacheprovider tests/test_trackc_*.py
fi
log "done: envs/trackc/omnivoice ready (omnivoice 0.2.1, transformers $TRANSFORMERS_PIN)"
