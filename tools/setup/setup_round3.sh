#!/bin/bash
# Login-node setup round 3 (RUNBOOK_stage4-6 section 1; D-018): one step at a time, each logged; a failing step
# is recorded and the next independent step still runs.
set -uo pipefail
P=${UZTTS_ROOT:-$(cd "$(dirname "$0")/../.." && pwd -P)}
cd "$P"
export UV_CACHE_DIR="$HOME/.cache/uv" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
step(){ local name=$1; shift; log "START $name"; "$@" > "logs/$name.log" 2>&1; local rc=$?; log "END $name exit=$rc"; tail -4 "logs/$name.log" | sed 's/^/    /'; }
step setup_eval bash envs/eval/setup_env.sh
step setup_vits bash envs/vits/setup_env.sh
step setup_f5 bash envs/f5/setup_env.sh
# eval_download: the core_char part needs UZTTS_ASR_ROOT (the folder of the authors' ASR models, which are not part of the release); when it is not set, gigaam and navai are still handled and the step ends with exit 1.
step eval_download env -u HF_HUB_OFFLINE envs/eval/.venv/bin/python -m eval.download --what gigaam navai core_char
step vits_download env -u HF_HUB_OFFLINE envs/vits/.venv/bin/python -m recipes.m3m5_vits.run download
step f5_download env -u HF_HUB_OFFLINE envs/f5/.venv/bin/python -m recipes.m6_f5.run download
step f5_check_env envs/f5/.venv/bin/python -m recipes.m6_f5.run check-env --write envs/f5/check_env.json
step vits_prepare envs/vits/.venv/bin/python -m recipes.m3m5_vits.run prepare
step matcha_tests_integ envs/matcha/.venv/bin/python -m pytest tests/test_recipes_matcha.py tests/test_recipes_integration.py tests/test_recipes_hifigan.py tests/test_integration_stage4.py -q -p no:cacheprovider
log "DONE"
