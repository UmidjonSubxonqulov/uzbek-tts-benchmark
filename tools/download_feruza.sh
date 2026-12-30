#!/bin/bash
# Downloads FeruzaSpeech at the pinned revision into data/raw/feruzaspeech (login node, one process; D-018).
# Run on the cluster: nohup bash tools/download_feruza.sh > logs/download_feruza.log 2>&1 &
# Needs the gated access approved (D-014) and HF_TOKEN in .env (mode 600). The token is never printed.
set -euo pipefail
P=${UZTTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd -P)}
cd "$P"
set -a; . ./.env; set +a
export HF_HOME="$P/.cache/hf"
REV=9e37b385d9b11c7cfaa042ee16db389c2f74c82c
echo "start $(date -u +%FT%TZ) rev=$REV"
envs/data/.venv/bin/hf download k2speech/FeruzaSpeech --repo-type dataset --revision "$REV" --local-dir data/raw/feruzaspeech --max-workers 8
echo "done $(date -u +%FT%TZ)"
du -sb data/raw/feruzaspeech
find data/raw/feruzaspeech -type f -not -path "*/.cache/*" | wc -l
