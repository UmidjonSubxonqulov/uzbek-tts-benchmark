#!/bin/bash
# submit.sh: submit ONE uztts Slurm job (tools/cluster/job.sbatch) that runs a two-lane queue on the 2 x A100.
#   bash tools/cluster/submit.sh <tag> <queue_dir> [--time D-HH:MM:SS] [--dry-run]
#     <tag>        [A-Za-z0-9][A-Za-z0-9._-]{0,39}; job name uztts-<tag>; state in state/queue/<tag>/
#     <queue_dir>  directory with gpu0.txt and/or gpu1.txt (one shell command per line, '#' = comment)
#     --time       Slurm time limit, D-HH:MM:SS or HH:MM:SS, 00:10:00 .. 3-23:00:00 (default 3-23:00:00)
#     --dry-run    validate and run check_free.sh, print the sbatch command, submit nothing
# Exit codes: 0 job RUNNING (or already COMPLETED), 2 usage (also: a queue file with a BOM or not UTF-8), 3 not free
# (nothing submitted), 4 the job was not RUNNING within UZTTS_SUBMIT_WAIT_S (120) s, or was PENDING with a blocking
# reason (Resources, Priority, ...) in two polls in a row, or sat in a held / unknown state, and was cancelled,
# 5 sbatch failed (nothing queued; with a WARNING when squeue failed too), 6 the job ended (a final Slurm state
# other than COMPLETED) before it was seen RUNNING (see its slurm log). squeue is polled every UZTTS_SUBMIT_POLL_S
# (5) s.
#
# Admin rule (re-confirmed 2026-11-24, docs/PLAN.md section 2): one job of ours at a time, NEVER a job
# of ours PENDING. So: submit only when check_free.sh says free (no job of ours, nothing in partition gpu, node and
# both GPUs idle); never --dependency, never a chain; a job not RUNNING within 120 s is cancelled at once; an
# interrupted submit.sh cancels its job too, and a closed stdout (dropped ssh pipe, a dead `| tee`) does not stop
# submit.sh: SIGPIPE is ignored. Every action goes to state/cluster/submit.log (UTC timestamps).
#
# Provenance: adapted from tools/cluster/submit.sh of the authors' CTC ASR code base
# (sha256 93ad6614084170baca67c553a26ee038eef94fe99e363113b61121bf79151871): the resource lines (= its run.sbatch,
# sha256 19adb4f64d128efcb8657f4e5b7e7c7bd67826261706a9c36e239d91d5b57d70), the lessons "an squeue error is not
# 'no job'", "a timed-out sbatch may still have been accepted", "cancel only while PENDING and confirm it is gone"
# and "an interrupted submit cancels its job". Rewritten for the generic queue runner.
set -u
# A write to a stdout nobody reads any more (`ssh <host> "bash submit.sh ..."` whose ssh died, a `| tee` that was
# hung up) must not kill submit.sh with SIGPIPE between "cancelling" and the scancel: ignore it, writes then just fail.
trap '' PIPE
START_DIR=$(pwd -P)                      # a relative <queue_dir> is relative to where submit.sh was called
cd "$(dirname "$0")/../.." || exit 2
ROOT=$(pwd -P)
USER_NAME=${UZTTS_USER:-clusteruser}
WAIT_S=${UZTTS_SUBMIT_WAIT_S:-120}       # tests shorten these two
POLL_S=${UZTTS_SUBMIT_POLL_S:-5}
MAX_TIME_S=$(( 3 * 86400 + 23 * 3600 ))  # 3-23:00:00
MIN_TIME_S=600                           # the job gets TERM 300 s before its limit
DEFAULT_TIME=3-23:00:00
LOG=state/cluster/submit.log
JOB=""        # our job id once known
SETTLED=""    # 1 once the job was seen RUNNING, or seen gone; until then the EXIT trap cancels it if still PENDING

# UTC timestamps without a fork when bash can (printf %()T, as in job.sbatch; checked against date once)
FAST_TS=0
if TZ=UTC0 printf -v _t '%(%Y-%m-%dT%H)T' -1 2>/dev/null && [ "$_t" = "$(date -u +%Y-%m-%dT%H)" ]; then
  FAST_TS=1
fi
stamp() {  # -> TS, e.g. 2026-11-26T12:00:00Z
  if [ "$FAST_TS" = 1 ]; then TZ=UTC0 printf -v TS '%(%Y-%m-%dT%H:%M:%SZ)T' -1; else TS=$(date -u +%FT%TZ); fi
}
ts() { stamp; printf '%s' "$TS"; }
log() {  # the log file first; the terminal copy may fail (closed stdout) without consequence
  stamp
  [ -d state/cluster ] || mkdir -p state/cluster 2>/dev/null
  printf '%s %s\n' "$TS" "$*" >> "$LOG" 2>/dev/null
  printf '%s\n' "$*" 2>/dev/null || :
}
usage() {
  [ -n "${1:-}" ] && log "usage error: $1"
  echo "usage: bash tools/cluster/submit.sh <tag> <queue_dir> [--time D-HH:MM:SS] [--dry-run]" >&2
  exit 2
}
nap() { sleep "$1" & wait $!; }  # returns at once when a trapped signal arrives

# ---- arguments
TAG="" QARG="" TIME=$DEFAULT_TIME DRY=0 POS=()
while [ $# -gt 0 ]; do
  case $1 in
    --time) [ $# -ge 2 ] || usage "--time needs a value"; TIME=$2; shift 2 ;;
    --time=*) TIME=${1#--time=}; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    -*) usage "unknown option $1" ;;
    *) POS+=("$1"); shift ;;
  esac
done
[ "${#POS[@]}" -eq 2 ] || usage "expected <tag> <queue_dir>, got ${#POS[@]} argument(s)"
# the test knobs may only shorten the wait: never longer than the rule's 120 s, polls at most 5 s apart
[[ $WAIT_S =~ ^[0-9]+$ ]] && [ "$WAIT_S" -ge 1 ] && [ "$WAIT_S" -le 120 ] \
  || usage "UZTTS_SUBMIT_WAIT_S='$WAIT_S' must be an integer in 1..120"
[[ $POLL_S =~ ^(0\.[0-9]*[1-9][0-9]*|[1-5](\.0+)?)$ ]] \
  || usage "UZTTS_SUBMIT_POLL_S='$POLL_S' must be a number in (0, 5]"
TAG=${POS[0]} QARG=${POS[1]}
[[ $TAG =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$ ]] || usage "bad tag '$TAG' (allowed: [A-Za-z0-9][A-Za-z0-9._-]{0,39})"

# time limit: D-HH:MM:SS or HH:MM:SS, capped at 3-23:00:00
if [[ $TIME =~ ^([0-9]{1,2})-([0-9]{1,2}):([0-9]{2}):([0-9]{2})$ ]]; then
  d=${BASH_REMATCH[1]} h=${BASH_REMATCH[2]} m=${BASH_REMATCH[3]} s=${BASH_REMATCH[4]}
elif [[ $TIME =~ ^([0-9]{1,2}):([0-9]{2}):([0-9]{2})$ ]]; then
  d=0 h=${BASH_REMATCH[1]} m=${BASH_REMATCH[2]} s=${BASH_REMATCH[3]}
else
  usage "bad --time '$TIME' (format D-HH:MM:SS or HH:MM:SS)"
fi
d=$((10#$d)) h=$((10#$h)) m=$((10#$m)) s=$((10#$s))
[ "$h" -lt 24 ] && [ "$m" -lt 60 ] && [ "$s" -lt 60 ] || usage "bad --time '$TIME' (HH < 24, MM and SS < 60)"
TIME_S=$(( d * 86400 + h * 3600 + m * 60 + s ))
[ "$TIME_S" -le "$MAX_TIME_S" ] || usage "--time $TIME is over the cap $DEFAULT_TIME"
[ "$TIME_S" -ge "$MIN_TIME_S" ] || usage "--time $TIME is under 00:10:00 (the job gets TERM 300 s before its limit)"
TIME=$(printf '%d-%02d:%02d:%02d' "$d" "$h" "$m" "$s")

# queue dir: exists, plain path characters (it travels in --export, which splits on commas), >= 1 command
case $QARG in /*) ;; *) QARG="$START_DIR/$QARG" ;; esac
[ -d "$QARG" ] || usage "queue dir '$QARG' does not exist"
QDIR=$(cd "$QARG" && pwd -P) || usage "cannot enter queue dir '$QARG'"
[[ $QDIR =~ ^[A-Za-z0-9._/+-]+$ ]] || usage "queue dir path '$QDIR' has characters other than [A-Za-z0-9._/+-]"
[[ $ROOT =~ ^[A-Za-z0-9._/+-]+$ ]] || usage "repo root path '$ROOT' has characters other than [A-Za-z0-9._/+-]"
NCMD=0
for lane in gpu0 gpu1; do
  f=$QDIR/$lane.txt
  [ -f "$f" ] || continue
  # encoding problems are caught here, not as a failed line (exit 127) inside a job: PowerShell 5.1 writes a BOM
  if LC_ALL=C grep -q -a $'\xef\xbb\xbf' "$f"; then
    usage "$f contains a UTF-8 byte order mark (BOM; PowerShell 5.1 -Encoding utf8 writes one): save it without"
  fi
  if command -v iconv >/dev/null 2>&1 && ! iconv -f UTF-8 -t UTF-8 "$f" >/dev/null 2>&1; then
    usage "$f is not valid UTF-8: save it as UTF-8 without BOM"
  fi
  c=$(tr -d '\r' < "$f" | grep -c -v -E '^[[:space:]]*(#|$)')
  NCMD=$(( NCMD + c ))
done
[ "$NCMD" -gt 0 ] || usage "queue dir '$QDIR' has no command in gpu0.txt / gpu1.txt"
[ -f tools/cluster/job.sbatch ] || usage "tools/cluster/job.sbatch is missing"

# ---- the sbatch command (never --dependency; everything else is fixed here)
SBATCH_ARGS=(--parsable -p gpu --gres=gpu:2 --cpus-per-task=48 --mem=160G
  -J "uztts-$TAG" --no-requeue --signal=B:TERM@300 --time="$TIME" -o "logs/slurm-%j.out"
  --export="ALL,UZTTS_TAG=$TAG,UZTTS_QUEUE=$QDIR,UZTTS_ROOT=$ROOT"
  tools/cluster/job.sbatch)
for a in "${SBATCH_ARGS[@]}"; do
  case $a in --dependency*|-d) echo "internal error: --dependency is forbidden" >&2; exit 2 ;; esac
done

# ---- one submit.sh at a time (mkdir is atomic; no flock needed)
mkdir -p state/cluster logs
LOCK=state/cluster/submit.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  other=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -n "$other" ] && kill -0 "$other" 2>/dev/null; then
    log "refused: another submit.sh (pid $other) is running ($LOCK)"; exit 3
  fi
  rm -rf "$LOCK"; mkdir "$LOCK" 2>/dev/null || { log "refused: cannot take $LOCK"; exit 3; }
fi
echo $$ > "$LOCK/pid"
# Backstop: whatever ends submit.sh (an error, an untrapped signal: bash runs the EXIT trap for those too) while the
# job is known but neither seen RUNNING nor seen gone, cancels it if it is PENDING. Never touches a running job.
on_exit() {
  local rc=$?
  if [ -n "$JOB" ] && [ "$SETTLED" != 1 ]; then
    scancel --state=PENDING "$JOB" >/dev/null 2>&1
    log "submit.sh ends (exit $rc) before job $JOB was seen RUNNING or gone: backstop" \
        "scancel --state=PENDING $JOB (scancel exit $?)"
  fi
  rm -rf "$LOCK"
}
trap on_exit EXIT

dry=""; [ "$DRY" = 1 ] && dry=" (dry run)"
log "submit $TAG$dry: queue $QDIR ($NCMD command line(s)), time $TIME"
for f in "state/queue/$TAG"/gpu*.failed; do   # a failed line is retried only by a new submit (this one)
  [ -f "$f" ] && log "  note: $(basename "$f" .failed) failed before ($(tr '\n' ' ' < "$f" | head -c 120)):" \
                     "that line runs again"
done
[ "$DRY" = 1 ] && echo "would run: sbatch ${SBATCH_ARGS[*]}"
if ! FREE_MSG=$(bash tools/cluster/check_free.sh 2>&1); then
  printf '%s\n' "$FREE_MSG" | while IFS= read -r l; do log "  $l"; done
  log "refused: cluster not free, nothing submitted (exit 3)"
  exit 3
fi
log "  $FREE_MSG"
if [ "$DRY" = 1 ]; then
  log "dry run: nothing submitted"
  exit 0
fi

# ---- helpers for the job state
# job_state ID -> ST: RUNNING, PENDING, ... ; "?" when unknown (squeue/sacct failed); sacct is asked once the job
# has left squeue. REASON: squeue's pending reason (None, Resources, Priority, ...), "" when not known.
job_state() {
  local out
  REASON=""
  if out=$(squeue -h -j "$1" -o "%T|%r" 2>/dev/null) && [[ $out =~ [^[:space:]] ]]; then
    out=${out%%$'\n'*}; out=${out//[[:space:]]/}
    ST=${out%%|*}
    [[ $out == *"|"* ]] && REASON=${out#*|}
    return
  fi
  out=$(sacct -n -X -j "$1" -o State%30 2>/dev/null)
  out=${out%%$'\n'*}; out=${out//[[:space:]]/}
  ST=${out:-?}
}
now_s() { NOW=${EPOCHSECONDS:-$(date +%s)}; }
# is_final ST: the job has ended and left the queue. Only these Slurm states count as "gone"; every other state
# (PENDING, held ones such as REQUEUE_HOLD / SPECIAL_EXIT / RESV_DEL_HOLD / REQUEUE_FED, states this script does not
# know) may keep the job in the queue. sacct's "CANCELLED by <uid>" arrives as "CANCELLEDby<uid>": prefixes match.
is_final() {
  case $1 in
    COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*|NODE_FAIL*|OUT_OF_MEMORY*|PREEMPTED*|BOOT_FAIL*|DEADLINE*|REVOKED*)
      return 0 ;;
  esac
  return 1
}
# our_job [TRIES]: the id of uztts-<tag> in the queue, or "" (squeue errors retried TRIES (3) times, POLL_S apart;
# still failing: return 1)
our_job() {
  local i out tries=${1:-3}
  for (( i = 1; i <= tries; i++ )); do
    if out=$(squeue -h -u "$USER_NAME" -n "uztts-$TAG" -o %i 2>/dev/null); then
      printf '%s\n' "$out" | head -n 1 | tr -d '[:space:]'; return 0
    fi
    [ "$i" -lt "$tries" ] && nap "$POLL_S"
  done
  return 1
}
# cancel_by_name WHY: cancel every PENDING uztts-<tag> of ours without knowing its id (never a running job)
cancel_by_name() {
  scancel --state=PENDING -u "$USER_NAME" -n "uztts-$TAG"
  log "$1: scancel --state=PENDING -u $USER_NAME -n uztts-$TAG (exit $?)"
}
# cancel_job REASON: cancel $JOB unless it started meanwhile; confirm it is gone; exit 0 (started) or 4.
# scancel always comes before the log line about it.
cancel_job() {
  local i st
  trap '' INT TERM HUP   # a second Ctrl-C / HUP must not abort the cancel half-way and leave a job queued
  for i in 1 2 3 4 5 6; do
    job_state "$JOB"; st=$ST
    case $st in
      RUNNING*) log "job $JOB started RUNNING while being cancelled ($1): kept"; record_running; exit 0 ;;
      PENDING*|REQUEUED*|"?")   # --state=PENDING: a job that starts in this moment is kept
        scancel --state=PENDING "$JOB"
        log "scancel --state=PENDING $JOB ($1; state $st): exit $?" ;;
      *)
        if is_final "$st"; then
          SETTLED=1
          log "job $JOB is gone (state $st): cancelled, nothing queued ($1). Try again later (exit 4)"; exit 4
        fi
        scancel "$JOB"            # held, allocated-but-not-running or unknown states: a plain cancel
        log "scancel $JOB ($1; state $st): exit $?" ;;
    esac
    nap "$POLL_S"
  done
  job_state "$JOB"; st=$ST
  case $st in
    RUNNING*) log "job $JOB started RUNNING while being cancelled ($1): kept"; record_running; exit 0 ;;
  esac
  if is_final "$st"; then
    SETTLED=1
    log "job $JOB is gone (state $st): cancelled, nothing queued ($1). Try again later (exit 4)"; exit 4
  fi
  log "WARNING: job $JOB may still be in the queue (state $st) after 6 scancel attempts!" \
      "Cancel it by hand NOW: scancel $JOB"
  exit 4
}
record_running() {
  SETTLED=1
  printf 'job=%s\ntag=%s\nqueue=%s\ntime=%s\nsubmitted=%s\n' "$JOB" "$TAG" "$QDIR" "$TIME" "$SUBMITTED" \
    > state/cluster/last_job
  mkdir -p "state/queue/$TAG" && printf '%s\n' "$QDIR" > "state/queue/$TAG/queue_dir"
  log "job $JOB uztts-$TAG is RUNNING (2 x A100). Status: bash tools/cluster/status.sh $TAG;" \
      "stop: bash tools/cluster/stop.sh; log: logs/slurm-$JOB.out"
}

# ---- submit. A signal that arrives while sbatch runs (Ctrl-C, a dropped ssh session's HUP) is held until the job
# id is known and then cancels the job, unless it already runs: an interrupted submit never leaves a job queued.
INTERRUPTED=""
trap 'INTERRUPTED=1' INT TERM HUP
stamp; SUBMITTED=$TS
log "sbatch ${SBATCH_ARGS[*]}"
ID=""
if OUT=$(sbatch "${SBATCH_ARGS[@]}" 2>&1); then
  ID=${OUT%%;*}; ID=${ID//[[:space:]]/}
  [[ $ID =~ ^[0-9]+$ ]] || log "sbatch printed no job id: '$(printf '%s' "$OUT" | head -c 200 | tr '\n' ' ')'"
else
  log "sbatch failed: $(printf '%s' "$OUT" | head -c 300 | tr '\n' ' ')"
fi
if [[ $ID =~ ^[0-9]+$ ]]; then
  JOB=$ID
else
  # a failed or timed-out sbatch may still have been accepted: such a job must not stay in the queue either
  if ! found=$(our_job 3); then
    # squeue fails too, so the id is unknown: cancel by name (PENDING only), then look again for 6 more polls
    # (30 s at the default poll, as the submit.sh it was adapted from retries)
    cancel_by_name "squeue fails after a failed sbatch"
    if ! found=$(our_job 7); then
      cancel_by_name "squeue still fails"
      log "WARNING: squeue keeps failing, so it is unknown whether sbatch queued a job (any PENDING uztts-$TAG" \
          "was cancelled by name). Check by hand: squeue -u $USER_NAME; scancel any uztts-$TAG at once (exit 5)"
      exit 5
    fi
  fi
  [ -n "$found" ] || { log "nothing was queued (exit 5)"; exit 5; }
  JOB=$found
  log "sbatch reported a failure, but job $JOB uztts-$TAG is in the queue: handling it"
fi
trap 'cancel_job "submit.sh was interrupted"' INT TERM HUP
log "job $JOB submitted: waiting up to ${WAIT_S} s for RUNNING"
[ -n "$INTERRUPTED" ] && cancel_job "submit.sh was interrupted during sbatch"

# ---- wait for RUNNING; anything still not running after WAIT_S is cancelled (no waiting in the queue).
# A PENDING job whose reason is not "None" in two polls in a row (Resources, Priority, ReqNodeNotAvail, ...:
# someone took the node after check_free) cannot start soon: it is cancelled at once instead of after WAIT_S.
# So is a job in a held state (REQUEUE_HOLD, SPECIAL_EXIT, ...) or in a state this script does not know.
now_s; start=$NOW
PREV_REASON=""
while :; do
  job_state "$JOB"; st=$ST
  case $st in
    RUNNING*) trap - INT TERM HUP; record_running; exit 0 ;;
    PENDING*)
      if [ -n "$REASON" ] && [ "$REASON" != None ] && [ "$REASON" = "$PREV_REASON" ]; then
        log "job $JOB is PENDING ($REASON): it cannot start now; cancelling (no job may wait in the queue)"
        cancel_job "PENDING ($REASON)"
      fi
      PREV_REASON=$REASON ;;
    # on its way to RUNNING or to an end (or squeue/sacct failed): wait, cancelled after WAIT_S if not RUNNING
    CONFIGURING*|REQUEUED*|SUSPENDED*|STOPPED*|RESIZING*|COMPLETING*|SIGNALING*|STAGE_OUT*|"?") ;;
    COMPLETED*)
      SETTLED=1; trap - INT TERM HUP
      log "job $JOB ran and is already COMPLETED (nothing left to do?): see logs/slurm-$JOB.out"; exit 0 ;;
    *)
      if is_final "$st"; then
        SETTLED=1; trap - INT TERM HUP
        log "job $JOB ended before it was seen RUNNING (state $st): see logs/slurm-$JOB.out (exit 6)"; exit 6
      fi
      log "job $JOB is in state $st (held or unknown: it may stay in the queue): cancelling" \
          "(no job may wait in the queue)"
      cancel_job "state $st" ;;
  esac
  now_s
  if [ $(( NOW - start )) -ge "$WAIT_S" ]; then
    log "job $JOB is not RUNNING after ${WAIT_S} s (state $st): cancelling (no job may wait in the queue)"
    cancel_job "not RUNNING within ${WAIT_S} s"
  fi
  nap "$POLL_S"
done
