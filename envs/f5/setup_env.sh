#!/usr/bin/env bash
# Creates envs/f5/.venv (Python 3.11) for recipes/m6_f5 (F5-TTS v1 Base fine-tune, RQ3-F5). Run on the cluster
# LOGIN node from anywhere (it cds to the repo root); it needs network (PyPI, download.pytorch.org,
# codeload.github.com). Idempotent: finished steps are skipped or are no-ops. Steps:
#   1. uv venv envs/f5/.venv -p 3.11
#   2. torch 2.14.1+cu132 / torchaudio 2.11.1+cu132 (PyTorch cu132 index) + envs/f5/requirements.in (PyPI) in ONE
#      uv call, constrained by envs/f5/requirements.lock (uv pip compile for linux / py3.11, see its header)
#   3. F5-TTS source at commit e37d184 (= tag 1.2.0; src/ byte-identical to the PyPI f5-tts 1.2.0 wheel) ->
#      envs/f5/src/F5-TTS, every file checked against recipes/m6_f5/f5tts_e37d184.sha256 (GitHub archives are not
#      byte-stable, so the archive itself is not pinned) and no extra file allowed. F5's own dependencies (gradio,
#      torchcodec, bitsandbytes, wandb, transformers, ...) are NOT installed; see envs/f5/requirements.in.
#   4. vocos 0.1.0 (wheel) + encodec 0.1.1 (sdist) with --no-deps --require-hashes (their deps are in step 2)
#   5. a .pth file puts <checkout>/src (namespace package f5_tts) and the repo root (frontend, recipes) on sys.path
#   6. python -m recipes.m6_f5.run check-env -> envs/f5/check_env.json (after `run.py download`, run it again
#      with --load-weights to load the pretrained checkpoint and Vocos once)
#   7. uv pip freeze -> envs/f5/requirements.freeze.txt, compared with the lock (differences are printed)
#   8. CPU tests tests/test_recipes_f5.py and tests/test_recipes_f5_integration.py (real F5 code, tiny model)
# Usage: bash envs/f5/setup_env.sh [--no-tests]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RUN_TESTS=1
[ "${1:-}" = "--no-tests" ] && RUN_TESTS=0

UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
[ -x "$UV" ] || { echo "uv not found (set UV=/path/to/uv)"; exit 2; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
ENV_DIR="$ROOT/envs/f5"
PY="$ENV_DIR/.venv/bin/python"
F5_COMMIT=e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac
SHA_LIST="$ROOT/recipes/m6_f5/f5tts_e37d184.sha256"
SRC="$ENV_DIR/src/F5-TTS"
TORCH_INDEX=https://download.pytorch.org/whl/cu132
log() { echo "[$(date -u +%FT%TZ)] $*"; }

log "1/8 venv (Python 3.11)"
[ -x "$PY" ] || "$UV" venv "$ENV_DIR/.venv" -p 3.11
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'

log "2/8 torch cu132 + pinned requirements (constraints: requirements.lock)"
CONSTRAINT=()
[ -f "$ENV_DIR/requirements.lock" ] && CONSTRAINT=(-c "$ENV_DIR/requirements.lock")
"$UV" pip install -p "$PY" --index-strategy unsafe-best-match --extra-index-url "$TORCH_INDEX" \
  "torch==2.14.1+cu132" "torchaudio==2.11.1+cu132" -r "$ENV_DIR/requirements.in" "${CONSTRAINT[@]}"
"$PY" -c 'import torch, torchaudio; assert torch.__version__ == "2.14.1+cu132", torch.__version__; assert torchaudio.__version__ == "2.11.1+cu132", torchaudio.__version__; print("torch", torch.__version__, "cuda", torch.version.cuda)'

log "3/8 F5-TTS source @ $F5_COMMIT"
if [ ! -f "$SRC/UZTTS_COMMIT" ] || [ "$(cat "$SRC/UZTTS_COMMIT")" != "$F5_COMMIT" ]; then
  mkdir -p "$ENV_DIR/src"
  TGZ="$ENV_DIR/src/F5-TTS-$F5_COMMIT.tar.gz"
  if [ ! -s "$TGZ" ]; then
    curl -fsSL --retry 3 -o "$TGZ.part" "https://codeload.github.com/SWivid/F5-TTS/tar.gz/$F5_COMMIT"
    [ -s "$TGZ.part" ] || { echo "empty F5-TTS tarball"; exit 1; }
    mv "$TGZ.part" "$TGZ"
  fi
  rm -rf "$SRC" "$ENV_DIR/src/F5-TTS-$F5_COMMIT"
  tar -xzf "$TGZ" -C "$ENV_DIR/src"
  mv "$ENV_DIR/src/F5-TTS-$F5_COMMIT" "$SRC"
  (cd "$SRC" && sha256sum -c --quiet "$SHA_LIST")
  N_FILES="$(cd "$SRC" && find . -type f | wc -l)"
  [ "$N_FILES" = "$(grep -c . "$SHA_LIST")" ] || { echo "F5 checkout has $N_FILES files, the list $(grep -c . "$SHA_LIST")"; exit 1; }
  printf '%s\n' "$F5_COMMIT" > "$SRC/UZTTS_COMMIT"
  printf '{"commit": "%s", "version": "1.2.0", "tarball_sha256": "%s", "files_verified": %s, "fetched_at": "%s"}\n' \
    "$F5_COMMIT" "$(sha256sum "$TGZ" | cut -d' ' -f1)" "$N_FILES" "$(date -u +%FT%TZ)" > "$ENV_DIR/f5_source.json"
else
  (cd "$SRC" && sha256sum -c --quiet "$SHA_LIST")
fi

log "4/8 vocos 0.1.0 + encodec 0.1.1 (--no-deps, hash-checked)"
NODEPS="$(mktemp)"
trap 'rm -f "$NODEPS"' EXIT
cat > "$NODEPS" <<'EOF'
vocos==0.1.0 --hash=sha256:0ac13eaef68596074301e912d781399b3defa4b4ca60b6bc52c8a4b9209ca235
encodec==0.1.1 --hash=sha256:36dde98ccfe6c51a15576476cadfcb3b35a63507b8b8555abd69889a6fba6772
EOF
"$UV" pip install -p "$PY" --no-deps --require-hashes -r "$NODEPS"

log "5/8 sys.path (.pth): F5 src + repo root"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n%s\n' "$SRC/src" "$ROOT" > "$SITE/uztts_f5.pth"
"$PY" -c 'import importlib.util as u; s = u.find_spec("f5_tts"); print("f5_tts from", list(s.submodule_search_locations))'

log "6/8 check-env"
"$PY" -m recipes.m6_f5.run check-env --write "$ENV_DIR/check_env.json"

log "7/8 freeze"
"$UV" pip freeze -p "$PY" > "$ENV_DIR/requirements.freeze.txt"
wc -l "$ENV_DIR/requirements.freeze.txt"
if [ -f "$ENV_DIR/requirements.lock" ]; then
  # every locked pin must be installed exactly (vocos / encodec are installed on top, --no-deps)
  MISMATCH="$(grep -E '^[A-Za-z0-9_.-]+==' "$ENV_DIR/requirements.lock" | sed 's/ .*//' | tr 'A-Z_' 'a-z-' | sort \
    | comm -23 - <(tr 'A-Z_' 'a-z-' < "$ENV_DIR/requirements.freeze.txt" | sort) || true)"
  [ -z "$MISMATCH" ] && log "   freeze matches requirements.lock" || { log "   WARNING: not installed as locked:"; echo "$MISMATCH"; }
fi

if [ "$RUN_TESTS" = 1 ]; then
  log "8/8 CPU tests"
  CUDA_VISIBLE_DEVICES= "$PY" -m pytest -q -p no:cacheprovider tests/test_recipes_f5.py \
    tests/test_recipes_f5_integration.py
fi
log "done: envs/f5 ready (F5-TTS $F5_COMMIT)"
