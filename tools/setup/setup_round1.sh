#!/bin/bash
# Login-node setup round 1 (D-018): sequential network/install steps, one process.
set -uo pipefail
P=${UZTTS_ROOT:-$(cd "$(dirname "$0")/../.." && pwd -P)}
cd "$P"
export UV_CACHE_DIR="$HOME/.cache/uv"
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p models/hifigan/universal_v1
cd models/hifigan/universal_v1
log "1 generator from Matcha GitHub release"
if [ ! -s g_02500000 ]; then curl -fsSL --retry 3 -o g_02500000.part https://github.com/shivammehta25/Matcha-TTS-checkpoints/releases/download/v1.0/g_02500000 && mv g_02500000.part g_02500000; fi
sha256sum g_02500000
log "2 discriminator: official Google Drive via gdown"
uv pip install -q -p "$P/envs/data/.venv/bin/python" gdown
if [ ! -s do_02500000 ]; then
  "$P/envs/data/.venv/bin/gdown" 1O63eHZR9t1haCdRHQcEgMfMNxiOciSru -O do_02500000.drive 2>&1 | tail -3
  if [ -s do_02500000.drive ]; then mv do_02500000.drive do_02500000; echo "source=google_drive" > do_02500000.source;
  else
    log "drive failed; HF mirror AlexAlexBabarika/hifigan-universal-v1 @ f3a56e96"
    curl -fsSL --retry 3 -o do_02500000.part https://huggingface.co/AlexAlexBabarika/hifigan-universal-v1/resolve/f3a56e960fd015e42bc8edaf2e7100368b957c52/do_02500000 && mv do_02500000.part do_02500000 && echo "source=hf_mirror_AlexAlexBabarika@f3a56e96" > do_02500000.source
  fi
fi
curl -fsSL --retry 3 -o config_v1_upstream.json https://raw.githubusercontent.com/jik876/hifi-gan/master/config_v1.json || true
sha256sum do_02500000 config_v1_upstream.json; cat do_02500000.source 2>/dev/null
ls -la
cd "$P"
log "3 envs/data: torch cu132 + transformers 5.21.0"
uv pip install -q -p envs/data/.venv/bin/python --index-url https://download.pytorch.org/whl/cu132 torch==2.14.1 torchaudio==2.11.1 && \
uv pip install -q -p envs/data/.venv/bin/python transformers==5.21.0 && \
envs/data/.venv/bin/python -c "import torch, torchaudio, transformers; print('data env', torch.__version__, torchaudio.__version__, transformers.__version__, 'cuda_avail', torch.cuda.is_available())"
log "4 envs/matcha: py3.11 venv + torch cu132"
mkdir -p envs/matcha
[ -x envs/matcha/.venv/bin/python ] || uv venv envs/matcha/.venv -p 3.11 -q
uv pip install -q -p envs/matcha/.venv/bin/python --index-url https://download.pytorch.org/whl/cu132 torch==2.14.1 torchaudio==2.11.1 && \
envs/matcha/.venv/bin/python -c "import torch; print('matcha env', torch.__version__)"
log "DONE"
