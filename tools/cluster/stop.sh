#!/bin/bash
# stop.sh: stop our uztts job(s) safely and wait until they have left the queue (docs/CONTRACTS.md section 5).
#   bash tools/cluster/stop.sh [timeout_s]        (default UZTTS_STOP_WAIT_S or 420 s)
# A RUNNING uztts-* job gets `scancel --signal=TERM --full`: the queue runner (job.sbatch) starts no new line,
# passes TERM to the running lines, waits up to 240 s for their checkpoints and ends; interrupted lines get no
# done-marker and run again in the next job. A PENDING or held uztts-* job (there must never be one) and a
# CONFIGURING one (its batch script has not started) are cancelled at once with a plain scancel; a COMPLETING one
# is only waited for. Jobs of other names (e.g. those of another project) are never touched.
# A closed stdout (dropped ssh pipe) or a HUP while the scancel calls are sent does not stop stop.sh half-way.
# Exit: 0 no uztts job left, 1 still there after the timeout or squeue kept failing, 2 usage.
# Resume later with: bash tools/cluster/submit.sh <tag> <queue_dir>   (done lines are skipped)
#
# Provenance: the wait loop follows tools/cluster/stop.sh of the authors' CTC ASR code base
# (sha256 fbf472f408a6c28790154f59fd32e6113a9decb677f83b7a39fc5e4f161a49fb): "an squeue error is retried, never
# taken for 'no job'" and "cancel PENDING ones at once". The TERM-to-the-runner design is new.
set -u
trap '' PIPE   # a write to a stdout nobody reads must not kill stop.sh between its log line and its scancel
cd "$(dirname "$0")/../.." || exit 2
USER_NAME=${UZTTS_USER:-clusteruser}
WAIT_S=${1:-${UZTTS_STOP_WAIT_S:-420}}
POLL_S=${UZTTS_STOP_POLL_S:-10}
[[ $WAIT_S =~ ^[0-9]+$ ]] || { echo "usage: bash tools/cluster/stop.sh [timeout_s]" >&2; exit 2; }
LOG=state/cluster/submit.log
mkdir -p state/cluster

# UTC timestamps without a fork when bash can (printf %()T, as in job.sbatch; checked against date once)
FAST_TS=0
if TZ=UTC0 printf -v _t '%(%Y-%m-%dT%H)T' -1 2>/dev/null && [ "$_t" = "$(date -u +%Y-%m-%dT%H)" ]; then
  FAST_TS=1
fi
log() {  # the log file first; the terminal copy may fail (closed stdout) without consequence
  local t
  if [ "$FAST_TS" = 1 ]; then TZ=UTC0 printf -v t '%(%Y-%m-%dT%H:%M:%SZ)T' -1; else t=$(date -u +%FT%TZ); fi
  printf '%s stop: %s\n' "$t" "$*" >> "$LOG" 2>/dev/null
  printf '%s\n' "$*" 2>/dev/null || :
}
# ours: "<id> <name> <state>" of our uztts-* jobs; exit 1 if squeue fails
ours() {
  local out
  out=$(squeue -h -u "$USER_NAME" -o "%i %j %T" 2>/dev/null) || return 1
  printf '%s\n' "$out" | awk '$2 ~ /^uztts-/'
}
ours_retry() {
  local i
  for i in 1 2 3; do ours && return 0; sleep "$POLL_S"; done
  return 1
}

if ! jobs=$(ours_retry); then
  log "squeue fails: cannot tell which uztts job runs. Nothing cancelled; try again (bash tools/cluster/status.sh)"
  exit 1
fi
if ! [[ $jobs =~ [^[:space:]] ]]; then
  log "no uztts job of $USER_NAME in the queue: nothing to stop"
  exit 0
fi
IDS=()
trap '' HUP   # a dropped ssh session must not cut the scancel calls short; each scancel comes before its log line
while read -r id name state; do
  [ -n "$id" ] || continue
  IDS+=("$id")
  case $state in
    PENDING*|REQUEUED*|REQUEUE_HOLD*|REQUEUE_FED*|SPECIAL_EXIT*|RESV_DEL_HOLD*)
      scancel "$id"
      log "job $id $name is $state (must never wait): scancel $id (exit $?)" ;;
    CONFIGURING*)   # resources allocated, the batch script has not started: no line to checkpoint
      scancel "$id"
      log "job $id $name is $state (no line started yet): scancel $id (exit $?)" ;;
    COMPLETING*|SIGNALING*|STAGE_OUT*)
      log "job $id $name is $state: already ending, waiting for it" ;;
    *)
      scancel --signal=TERM --full "$id"
      log "job $id $name is $state: scancel --signal=TERM --full $id (exit $?; lines checkpoint, up to 240 s)" ;;
  esac
done <<< "$jobs"
trap - HUP

start=$(date +%s)
while :; do
  if left=$(ours); then
    if ! [[ $left =~ [^[:space:]] ]]; then
      for id in "${IDS[@]}"; do
        fin=$(sacct -n -X -j "$id" -o State%20,Elapsed%12,ExitCode 2>/dev/null | head -n 1 | tr -s ' ')
        log "job $id has ended:${fin:- (sacct: no record yet)}"
      done
      log "stopped. Resume later with: bash tools/cluster/submit.sh <tag> <queue_dir> (done lines are skipped)"
      exit 0
    fi
    late="still in the queue: $(printf '%s' "$left" | tr '\n' ';')"
  else
    late="squeue fails: state unknown"
  fi
  if [ $(( $(date +%s) - start )) -ge "$WAIT_S" ]; then
    log "after ${WAIT_S} s $late. It is killed at its time limit anyway; to kill it now: scancel ${IDS[*]}"
    exit 1
  fi
  sleep "$POLL_S"
done
