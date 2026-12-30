#!/usr/bin/env bash
# Creates envs/metrics/.venv (uv-managed CPython 3.12) for the PREREG 5.4 metrics (eval/metrics54*.py: UTMOSv2,
# WORLD MCD-DTW / log-F0 / V/UV, ECAPA, durations). Run on the cluster LOGIN node from anywhere (it cds to the repo
# root); it needs network (PyPI, download.pytorch.org, GitHub for utmosv2, the python-build-standalone release).
# No model is downloaded here: weights come from `python -m eval.metrics54_download` (eval/README.md section 7).
# envs/eval stays untouched (frozen by D-039 section 2). Idempotent. Steps:
#   1. uv venv -p 3.12 --python-preference only-managed: python-build-standalone ships Python.h (needed to build
#      pyworld / pysptk); /usr/bin/python3.12 (envs/eval) has none. -> envs/metrics/python_source.txt
#   2. torch 2.14.1 / torchaudio 2.11.1 / torchvision 0.29.1 +cu132 from the PyTorch cu132 index
#   3. envs/metrics/requirements.in from PyPI + utmosv2 @ cc2700db (keeps the +cu132 builds of step 2)
#   4. pyworld 0.3.5 / pysptk 1.0.1 from sha256-verified sdists, built with gcc / g++ against
#      envs/metrics/build-constraints.txt (fallback for pysptk only: cython 0.29.37) -> envs/metrics/build_ext.log
#   5. python -m eval.metrics54 check-env (imports and tiny calls, no weights) -> envs/metrics/check_env.json
#   6. uv pip freeze > envs/metrics/requirements.lock
#   7. CPU tests tests/test_metrics54_*.py (fakes plus the real pyworld / pysptk / speechbrain / utmosv2 paths)
# Usage: bash envs/metrics/setup_env.sh [--no-tests]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RUN_TESTS=1
[ "${1:-}" = "--no-tests" ] && RUN_TESTS=0

UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
[ -x "$UV" ] || { echo "uv not found (set UV=/path/to/uv)"; exit 2; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
export HF_HUB_DISABLE_TELEMETRY=1
# D-023: few BLAS / OpenMP threads also for the import checks, builds and tests on the shared login node
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" \
  MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-4}" \
  NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$ROOT/.cache/numba}"
ENV_DIR="$ROOT/envs/metrics"
PY="$ENV_DIR/.venv/bin/python"
TORCH_INDEX=https://download.pytorch.org/whl/cu132
UTMOSV2_COMMIT=cc2700db57bb83ee13dc31ebe1b868c254e15d09
log() { echo "[$(date -u +%FT%TZ)] $*"; }

check_torch() {
  "$PY" -c 'import torch, torchvision, torchaudio; assert torch.__version__ == "2.14.1+cu132", torch.__version__; assert torchvision.__version__ == "0.29.1+cu132", torchvision.__version__; assert torchaudio.__version__.startswith("2.11.1"), torchaudio.__version__; print("torch", torch.__version__, "torchvision", torchvision.__version__, "torchaudio", torchaudio.__version__, "cuda", torch.version.cuda)'
}

log "1/7 venv (uv-managed CPython 3.12)"
if [ ! -x "$PY" ]; then
  "$UV" venv "$ENV_DIR/.venv" --python-preference only-managed -p 3.12 \
    || "$UV" venv "$ENV_DIR/.venv" -p 3.12 --managed-python
fi
"$PY" - > "$ENV_DIR/python_source.txt" <<'PYEOF'
import sys
import sysconfig
from pathlib import Path

assert sys.version_info[:2] == (3, 12), sys.version
inc = Path(sysconfig.get_paths()["include"], "Python.h")
assert inc.is_file(), f"no Python.h at {inc}: pyworld / pysptk cannot be built"
print(f"executable {sys.executable}")
print(f"base_prefix {sys.base_prefix}")
print(f"version {sys.version.split()[0]}")
print(f"python_h {inc}")
print(f"sysconfig_CC {sysconfig.get_config_var('CC')}")
print(f"sysconfig_CXX {sysconfig.get_config_var('CXX')}")
PYEOF
cat "$ENV_DIR/python_source.txt"

log "2/7 torch / torchaudio / torchvision cu132"
"$UV" pip install -p "$PY" --index-url "$TORCH_INDEX" "torch==2.14.1" "torchaudio==2.11.1" "torchvision==0.29.1"
check_torch

log "3/7 requirements (PyPI + utmosv2 @ ${UTMOSV2_COMMIT:0:8})"
"$UV" pip install -p "$PY" -r "$ENV_DIR/requirements.in"
check_torch
"$PY" - "$UTMOSV2_COMMIT" <<'PYEOF'
import json
import sys
from importlib import metadata

import transformers

assert transformers.__version__ == "5.21.0", transformers.__version__
info = json.loads(metadata.distribution("utmosv2").read_text("direct_url.json") or "{}")
commit = (info.get("vcs_info") or {}).get("commit_id")
assert commit == sys.argv[1], f"utmosv2 installed from {commit}, pinned {sys.argv[1]}"
print("transformers", transformers.__version__, "utmosv2", commit)
PYEOF

log "4/7 pyworld 0.3.5 / pysptk 1.0.1 from verified sdists"
if "$PY" -c 'import pyworld, pysptk; assert pyworld.__version__ == "0.3.5", pyworld.__version__; assert pysptk.__version__ == "1.0.1", pysptk.__version__' 2>/dev/null; then
  log "   already installed"
else
  SD="$ROOT/.cache/metrics_sdist"; mkdir -p "$SD"
  fetch() { curl -sSfL --retry 3 -o "$SD/$1" "https://files.pythonhosted.org/packages/source/${1:0:1}/$2/$1"
            echo "$3  $SD/$1" | sha256sum -c -; }
  fetch pyworld-0.3.5.tar.gz pyworld 1b93e53cddb67a0e4faa34d6cf919ac6c662feb1c8c0ed901d71b595ab396aa3
  fetch pysptk-1.0.1.tar.gz  pysptk  78b1c9338bf795a41cdc3ff03fcd4699c401c323f54630bb71a19710078d0b3f
  command -v g++ > /dev/null || { log "   g++ not found: pyworld compiles WORLD's C++ sources"; exit 3; }
  { echo "== $(date -u +%FT%TZ) gcc: $(gcc --version | head -1); g++: $(g++ --version | head -1)"
    echo "== build constraints:"; cat "$ENV_DIR/build-constraints.txt"; } > "$ENV_DIR/build_ext.log"
  echo "== pyworld 0.3.5" >> "$ENV_DIR/build_ext.log"
  CC=gcc CXX=g++ "$UV" pip install -p "$PY" --build-constraint "$ENV_DIR/build-constraints.txt" \
    "$SD/pyworld-0.3.5.tar.gz" >> "$ENV_DIR/build_ext.log" 2>&1
  echo "== pysptk 1.0.1" >> "$ENV_DIR/build_ext.log"
  if ! CC=gcc CXX=g++ "$UV" pip install -p "$PY" --build-constraint "$ENV_DIR/build-constraints.txt" \
      "$SD/pysptk-1.0.1.tar.gz" >> "$ENV_DIR/build_ext.log" 2>&1; then
    # recorded fallback (also to go into DECISIONS if it is used): Cython 0.29.37 for pysptk only
    FALLBACK="$ENV_DIR/.venv/build-constraints-pysptk-fallback.txt"
    sed 's/^cython==.*/cython==0.29.37/' "$ENV_DIR/build-constraints.txt" > "$FALLBACK"
    echo "== pysptk 1.0.1 FALLBACK cython==0.29.37 (the cython 3.2.9 build failed above)" >> "$ENV_DIR/build_ext.log"
    CC=gcc CXX=g++ "$UV" pip install -p "$PY" --build-constraint "$FALLBACK" \
      "$SD/pysptk-1.0.1.tar.gz" >> "$ENV_DIR/build_ext.log" 2>&1
  fi
  echo "== done" >> "$ENV_DIR/build_ext.log"
fi
"$PY" -c 'import pyworld, pysptk; print("pyworld", pyworld.__version__, "pysptk", pysptk.__version__)'
check_torch

log "5/7 check-env"
HF_HUB_OFFLINE=1 "$PY" -m eval.metrics54 check-env --write "$ENV_DIR/check_env.json" > /dev/null \
  || { log "   check-env FAILED: see $ENV_DIR/check_env.json"; exit 4; }

log "6/7 lock"
"$UV" pip freeze -p "$PY" > "$ENV_DIR/requirements.lock"
wc -l "$ENV_DIR/requirements.lock"

if [ "$RUN_TESTS" = 1 ]; then
  log "7/7 CPU tests"
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 "$PY" -m pytest -q -p no:cacheprovider tests/test_metrics54_*.py
fi
log "done: envs/metrics ready"
