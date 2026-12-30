#!/bin/bash
# Login-node setup round 2 (D-018): finish envs/data, build envs/matcha, run CPU test suites on Linux.
set -uo pipefail
P=${UZTTS_ROOT:-$(cd "$(dirname "$0")/../.." && pwd -P)}
cd "$P"
export UV_CACHE_DIR="$HOME/.cache/uv"
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
log "A envs/data requirements"
uv pip install -q -p envs/data/.venv/bin/python -r envs/data/requirements.in && \
uv pip freeze -p envs/data/.venv/bin/python > envs/data/requirements.lock && \
envs/data/.venv/bin/python -c "import torch; assert torch.__version__=='2.14.1+cu132', torch.__version__; print('data torch ok')"
log "B prep tests (CPU)"
envs/data/.venv/bin/python -m pytest tests/test_prep_text.py tests/test_prep_splits.py tests/test_prep_audio.py tests/test_prep_align.py tests/test_prep_asr.py tests/test_prep_pipeline.py tests/test_integration.py -q -p no:cacheprovider 2>&1 | tail -5
log "C cluster tool tests (Linux bash)"
envs/data/.venv/bin/python -m pytest tests/test_cluster_tools.py -q -p no:cacheprovider 2>&1 | tail -5
log "D frontend tests"
envs/data/.venv/bin/python -m pytest tests/test_bogin.py tests/test_translit.py tests/test_normalize.py tests/test_syllables.py tests/test_g2p.py tests/test_tokenize.py -q -p no:cacheprovider 2>&1 | tail -3
log "E envs/matcha setup_env.sh"
bash recipes/m4_matcha/setup_env.sh 2>&1 | tail -40
log "F check_free"
bash tools/cluster/check_free.sh; echo "check_free exit=$?"
log "DONE"
