#!/usr/bin/env bash
# Creates envs/matcha/.venv (Python 3.11) for M4 Matcha-TTS and the shared HiFi-GAN. Run on the cluster LOGIN node
# from anywhere (it cds to the repo root); it needs network (PyPI, download.pytorch.org, codeload.github.com).
# Idempotent: finished steps are skipped or are no-ops. Steps:
#   1. uv venv envs/matcha/.venv -p 3.11
#   2. torch 2.14.1+cu132 / torchaudio 2.11.1+cu132 (PyTorch cu132 index) + envs/matcha/requirements.in (PyPI)
#   3. Matcha-TTS source checkout at commit 289ef51 (= PyPI 0.0.7.2) -> envs/matcha/src/Matcha-TTS, verified
#      file by file against recipes/m4_matcha/matcha_289ef51.sha256 (GitHub archives are not byte-stable).
#      It is put on sys.path with a .pth file; Matcha's install_requires (gradio, optuna, notebook, ...) are NOT
#      installed: training never imports them (research notes A.2).
#   4. monotonic_align (Cython MAS): built in place with gcc if available; else the prebuilt cp311 .so from the
#      PyPI matcha-tts 0.0.7.0 wheel (identical core.pyx), sha256-verified; else the recipe uses its exact numpy port.
#   5. python -m recipes.m4_matcha.run check-env  (imports, stub, MAS, mel identity) -> envs/matcha/check_env.json
#   6. uv pip freeze > envs/matcha/requirements.lock
#   7. CPU tests of the recipes (tests/test_recipes_*.py)
# Usage: bash recipes/m4_matcha/setup_env.sh [--no-tests]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RUN_TESTS=1
[ "${1:-}" = "--no-tests" ] && RUN_TESTS=0

UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
[ -x "$UV" ] || { echo "uv not found (set UV=/path/to/uv)"; exit 2; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
ENV_DIR="$ROOT/envs/matcha"
PY="$ENV_DIR/.venv/bin/python"
MATCHA_COMMIT=289ef5157814b567400e26ed43b4d708d06a5cf6
SRC="$ENV_DIR/src/Matcha-TTS"
TORCH_INDEX=https://download.pytorch.org/whl/cu132
log() { echo "[$(date -u +%FT%TZ)] $*"; }

log "1/7 venv (Python 3.11)"
[ -x "$PY" ] || "$UV" venv "$ENV_DIR/.venv" -p 3.11
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'

log "2/7 torch cu132 + pinned requirements"
"$UV" pip install -p "$PY" --index-strategy unsafe-best-match --extra-index-url "$TORCH_INDEX" \
  "torch==2.14.1+cu132" "torchaudio==2.11.1+cu132" -r "$ENV_DIR/requirements.in"
"$PY" -c 'import torch, numpy; assert torch.__version__ == "2.14.1+cu132", torch.__version__; assert numpy.__version__ == "1.26.4", numpy.__version__; print("torch", torch.__version__, "cuda", torch.version.cuda, "numpy", numpy.__version__)'

log "3/7 Matcha-TTS source @ $MATCHA_COMMIT"
if [ ! -f "$SRC/UZTTS_COMMIT" ] || [ "$(cat "$SRC/UZTTS_COMMIT")" != "$MATCHA_COMMIT" ]; then
  mkdir -p "$ENV_DIR/src"
  TGZ="$ENV_DIR/src/Matcha-TTS-$MATCHA_COMMIT.tar.gz"
  if [ ! -s "$TGZ" ]; then
    curl -fsSL --retry 3 -o "$TGZ.part" "https://codeload.github.com/shivammehta25/Matcha-TTS/tar.gz/$MATCHA_COMMIT"
    [ -s "$TGZ.part" ] || { echo "empty Matcha tarball"; exit 1; }
    mv "$TGZ.part" "$TGZ"
  fi
  rm -rf "$SRC" "$ENV_DIR/src/Matcha-TTS-$MATCHA_COMMIT"
  tar -xzf "$TGZ" -C "$ENV_DIR/src"
  mv "$ENV_DIR/src/Matcha-TTS-$MATCHA_COMMIT" "$SRC"
  (cd "$SRC" && sha256sum -c --quiet "$ROOT/recipes/m4_matcha/matcha_289ef51.sha256")
  printf '%s\n' "$MATCHA_COMMIT" > "$SRC/UZTTS_COMMIT"
  printf '{"commit": "%s", "tarball_sha256": "%s", "fetched_at": "%s"}\n' "$MATCHA_COMMIT" \
    "$(sha256sum "$TGZ" | cut -d' ' -f1)" "$(date -u +%FT%TZ)" > "$ENV_DIR/matcha_source.json"
else
  (cd "$SRC" && sha256sum -c --quiet "$ROOT/recipes/m4_matcha/matcha_289ef51.sha256")
fi
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n%s\n' "$SRC" "$ROOT" > "$SITE/uztts_matcha.pth"   # Matcha checkout + our repo (frontend, recipes)
"$PY" -c 'import matcha, pathlib; print("matcha from", pathlib.Path(matcha.__file__).parent)'

log "4/7 monotonic_align extension"
SO_GLOB="$SRC/matcha/utils/monotonic_align/core.cpython-311-*.so"
MAS_SOURCE=none
if compgen -G "$SO_GLOB" > /dev/null; then
  MAS_SOURCE="$(cat "$ENV_DIR/mas_source.txt" 2>/dev/null || echo existing)"
elif command -v gcc > /dev/null || command -v cc > /dev/null; then
  log "   compiler found: $( (gcc --version || cc --version) 2>/dev/null | head -1)"
  if (cd "$SRC" && "$PY" setup.py build_ext --inplace > "$ENV_DIR/build_ext.log" 2>&1); then
    MAS_SOURCE="built in place with $( (gcc --version || cc --version) 2>/dev/null | head -1), Cython $("$PY" -c 'import Cython; print(Cython.__version__)')"
  else
    log "   build failed, see $ENV_DIR/build_ext.log"
  fi
fi
if ! compgen -G "$SO_GLOB" > /dev/null; then
  log "   no compiled extension: trying the prebuilt cp311 .so from the matcha-tts 0.0.7.0 wheel"
  if "$PY" - "$SRC" <<'PYEOF'
import hashlib, io, json, sys, urllib.request, zipfile
src = sys.argv[1]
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
out = f"{src}/{member}"
open(out, "wb").write(z.read(member))
print("prebuilt", member, hashlib.sha256(z.read(member)).hexdigest())
PYEOF
  then MAS_SOURCE="prebuilt .so from the matcha-tts 0.0.7.0 cp311 wheel (sha256-verified)"; fi
fi
if compgen -G "$SO_GLOB" > /dev/null; then
  echo "$MAS_SOURCE" > "$ENV_DIR/mas_source.txt"
  "$PY" -c 'import matcha.utils.monotonic_align.core as c; print("MAS extension", c.__file__)'
else
  log "   WARNING: no compiled MAS; training will use the exact numpy port (recipes/m4_matcha/mas.py, slower)"
  echo "numpy port (no compiler, no prebuilt .so)" > "$ENV_DIR/mas_source.txt"
fi

log "5/7 check-env"
"$PY" -m recipes.m4_matcha.run check-env --write "$ENV_DIR/check_env.json"

log "6/7 lock"
"$UV" pip freeze -p "$PY" > "$ENV_DIR/requirements.lock"
wc -l "$ENV_DIR/requirements.lock"

if [ "$RUN_TESTS" = 1 ]; then
  log "7/7 CPU tests"
  CUDA_VISIBLE_DEVICES= "$PY" -m pytest -q -p no:cacheprovider tests/test_recipes_matcha.py \
    tests/test_recipes_hifigan.py tests/test_recipes_integration.py
fi
log "done: envs/matcha ready ($(cat "$ENV_DIR/mas_source.txt"))"
