#!/usr/bin/env bash
# Creates envs/vits/.venv (Python 3.11) for the RQ2 recipes (recipes/m3m5_vits: M3 VITS scratch, M5 MMS-VITS
# fine-tune). Run on the cluster LOGIN node from anywhere (it cds to the repo root); it needs network (PyPI,
# download.pytorch.org, and for a uv-managed Python the python-build-standalone release). Idempotent. Steps:
#   1. uv venv envs/vits/.venv -p 3.11 --managed-python: a uv-managed CPython ships include/python3.11/Python.h;
#      the system Python 3.11 that envs/matcha got has none, so its Cython build failed (envs/matcha/build_ext.log).
#   2. torch 2.14.1+cu132 (PyTorch cu132 index) + envs/vits/requirements.in (PyPI), one uv call.
#   3. a .pth file puts the repo root on sys.path (recipes, third_party, frontend).
#   4. MAS (monotonic alignment search), first that works:
#      a. third_party/finetune_hf_vits/monotonic_align/core.pyx (upstream, verbatim) compiled with gcc into the
#         venv as `uztts_vits_mas.core` (needs Python.h; the build dir is inside the venv, the repo stays clean);
#      b. the prebuilt glow-tts orientation core.cpython-311 .so of the sha256-verified matcha-tts 0.0.7.0 cp311
#         wheel (the binary envs/matcha uses) as `uztts_glow_mas.core`; the recipe transposes (recipes/m3m5_vits/mas.py);
#      c. none: training uses the exact numpy port (slower, about 0.25-0.5 s per batch).
#      check-env compares the chosen implementation with a line-by-line port of core.pyx on random inputs.
#   5. python -m recipes.m3m5_vits.run check-env -> envs/vits/check_env.json
#   6. uv pip freeze > envs/vits/requirements.lock
#   7. CPU tests: tests/test_recipes_vits.py tests/test_recipes_vits_integration.py (real finetune-hf-vits code,
#      tiny model, synthetic audio; about a minute)
# Usage: bash envs/vits/setup_env.sh [--no-tests]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RUN_TESTS=1
[ "${1:-}" = "--no-tests" ] && RUN_TESTS=0

UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
[ -x "$UV" ] || { echo "uv not found (set UV=/path/to/uv)"; exit 2; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/hf}" HF_HUB_DISABLE_TELEMETRY=1
ENV_DIR="$ROOT/envs/vits"
PY="$ENV_DIR/.venv/bin/python"
TORCH_INDEX=https://download.pytorch.org/whl/cu132
log() { echo "[$(date -u +%FT%TZ)] $*"; }

log "1/7 venv (uv-managed CPython 3.11)"
if [ ! -x "$PY" ]; then
  "$UV" venv "$ENV_DIR/.venv" -p 3.11 --managed-python \
    || "$UV" venv "$ENV_DIR/.venv" -p 3.11 --python-preference only-managed \
    || { log "   WARNING: no uv-managed Python; falling back to any 3.11 (the MAS build may lack Python.h)";
         "$UV" venv "$ENV_DIR/.venv" -p 3.11; }
fi
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
INC="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
if [ -f "$INC/Python.h" ]; then HAVE_H=1; else HAVE_H=0; fi
log "   $("$PY" -c 'import sys; print(sys.version.split()[0], sys.base_prefix)'); Python.h: $HAVE_H ($INC)"

log "2/7 torch cu132 + pinned requirements"
"$UV" pip install -p "$PY" --index-strategy unsafe-best-match --extra-index-url "$TORCH_INDEX" \
  "torch==2.14.1+cu132" -r "$ENV_DIR/requirements.in"
"$PY" -c 'import torch, numpy, transformers; assert torch.__version__ == "2.14.1+cu132", torch.__version__; assert numpy.__version__ == "1.26.4", numpy.__version__; assert transformers.__version__ == "4.46.3", transformers.__version__; print("torch", torch.__version__, "cuda", torch.version.cuda, "numpy", numpy.__version__, "transformers", transformers.__version__)'

log "3/7 repo on sys.path"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$ROOT" > "$SITE/uztts_vits_repo.pth"
"$PY" -c 'import recipes.m3m5_vits.pins, third_party.finetune_hf_vits; print("repo importable")'

log "4/7 monotonic alignment search"
MAS_SOURCE=""
if "$PY" -c 'import uztts_vits_mas.core' 2>/dev/null; then
  MAS_SOURCE="$(cat "$ENV_DIR/mas_source.txt" 2>/dev/null || echo "existing uztts_vits_mas")"
elif [ "$HAVE_H" = 1 ] && command -v "${CC:-gcc}" > /dev/null; then
  BUILD="$ENV_DIR/.venv/uztts_build"
  rm -rf "$BUILD"
  mkdir -p "$BUILD/uztts_vits_mas"
  cp third_party/finetune_hf_vits/monotonic_align/core.pyx "$BUILD/uztts_vits_mas/core.pyx"
  : > "$BUILD/uztts_vits_mas/__init__.py"
  log "   building core.pyx with $("${CC:-gcc}" --version | head -1)"
  if (cd "$BUILD" && CC="${CC:-gcc}" "$PY" - "$SITE" > "$ENV_DIR/build_ext.log" 2>&1 <<'PYEOF'
import sys

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

# upstream monotonic_align/setup.py: setup(..., ext_modules=cythonize("core.pyx"), include_dirs=[numpy.get_include()])
ext = Extension("uztts_vits_mas.core", ["uztts_vits_mas/core.pyx"], include_dirs=[numpy.get_include()])
setup(name="uztts_vits_mas", ext_modules=cythonize([ext]),
      script_args=["build_ext", "--build-lib", sys.argv[1], "--build-temp", "tmp"])
PYEOF
  ); then
    cp "$BUILD/uztts_vits_mas/__init__.py" "$SITE/uztts_vits_mas/__init__.py"
    MAS_SOURCE="cython: third_party/finetune_hf_vits/monotonic_align/core.pyx built with $("${CC:-gcc}" --version | head -1), Cython $("$PY" -c 'import Cython; print(Cython.__version__)')"
  else
    log "   build failed, see $ENV_DIR/build_ext.log"
  fi
fi
if [ -z "$MAS_SOURCE" ] && ! "$PY" -c 'import uztts_glow_mas.core' 2>/dev/null; then
  log "   no VITS extension: installing the prebuilt glow-tts .so of the matcha-tts 0.0.7.0 cp311 wheel"
  if "$PY" - "$SITE" <<'PYEOF'
import hashlib, io, json, os, sys, urllib.request, zipfile
site = sys.argv[1]
WANT = "ed09fde55a5f9771d336bf2b7bd0542f5758e0689895073d083df0235a7d7696"
NAME = "matcha_tts-0.0.7.0-cp311-cp311-manylinux1_x86_64.whl"
meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/matcha-tts/0.0.7.0/json", timeout=60))
url = next(f["url"] for f in meta["urls"] if f["filename"] == NAME)
data = urllib.request.urlopen(url, timeout=120).read()
got = hashlib.sha256(data).hexdigest()
assert got == WANT, f"wheel sha256 {got} != {WANT}"
z = zipfile.ZipFile(io.BytesIO(data))
member = next(n for n in z.namelist() if n.startswith("matcha/utils/monotonic_align/core.cpython-311") and n.endswith(".so"))
pyx = z.read("matcha/utils/monotonic_align/core.pyx")
assert hashlib.sha256(pyx).hexdigest() == "b768c96a6b256831a41599d685d510d2ab384f88239ed30e01748f32d65aab4c", "core.pyx differs"
os.makedirs(f"{site}/uztts_glow_mas", exist_ok=True)
open(f"{site}/uztts_glow_mas/__init__.py", "w").close()
blob = z.read(member)
open(f"{site}/uztts_glow_mas/{os.path.basename(member)}", "wb").write(blob)
print("prebuilt", member, hashlib.sha256(blob).hexdigest())
PYEOF
  then MAS_SOURCE="glow_so: prebuilt .so of the matcha-tts 0.0.7.0 cp311 wheel (sha256-verified), transposed"; fi
elif [ -z "$MAS_SOURCE" ]; then
  MAS_SOURCE="$(cat "$ENV_DIR/mas_source.txt" 2>/dev/null || echo "existing uztts_glow_mas")"
fi
if [ -z "$MAS_SOURCE" ]; then
  log "   WARNING: no compiled MAS; training uses the exact numpy port (recipes/m3m5_vits/mas.py, slower)"
  MAS_SOURCE="numpy port (no compiler / headers, no prebuilt .so)"
fi
echo "$MAS_SOURCE" > "$ENV_DIR/mas_source.txt"
log "   MAS: $MAS_SOURCE"

log "5/7 check-env"
HF_HUB_OFFLINE=1 "$PY" -m recipes.m3m5_vits.run check-env --write "$ENV_DIR/check_env.json"

log "6/7 lock"
"$UV" pip freeze -p "$PY" > "$ENV_DIR/requirements.lock"
wc -l "$ENV_DIR/requirements.lock"

if [ "$RUN_TESTS" = 1 ]; then
  log "7/7 CPU tests"
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" "$PY" -m pytest -q -p no:cacheprovider \
    tests/test_recipes_vits.py tests/test_recipes_vits_integration.py
fi
log "done: envs/vits ready ($MAS_SOURCE)"
