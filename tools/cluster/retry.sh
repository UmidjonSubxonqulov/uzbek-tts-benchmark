#!/bin/bash
# retry.sh ATTEMPTS WAIT_S CMD [ARGS...]  (D-029)
#
# Runs CMD; if it fails with an exit code other than 0 or 143, waits WAIT_S seconds and runs it again, up to
# ATTEMPTS times in total. Used for resumable training lines: a transient failure (the node runs strict overcommit
# and other users' committed memory varies, D-023/D-029) then resumes from the last checkpoint inside the same job,
# instead of stopping the lane. It never retries after TERM (exit 143, or TERM received here): the queue runner's
# stop protocol (job.sbatch) is unchanged. It never submits anything to Slurm.
set -u
if [ $# -lt 3 ]; then
  echo "usage: retry.sh ATTEMPTS WAIT_S CMD [ARGS...]" >&2
  exit 2
fi
attempts=$1 wait_s=$2
shift 2
case "$attempts" in ''|*[!0-9]*) echo "retry.sh: ATTEMPTS must be a positive integer" >&2; exit 2 ;; esac
case "$wait_s" in ''|*[!0-9]*) echo "retry.sh: WAIT_S must be a non-negative integer" >&2; exit 2 ;; esac
[ "$attempts" -ge 1 ] || { echo "retry.sh: ATTEMPTS must be >= 1" >&2; exit 2; }

child=""
stopped=0
on_term() {
  stopped=1
  [ -n "$child" ] && kill -TERM "$child" 2>/dev/null
}
trap on_term TERM INT HUP

rc=1
for ((i = 1; i <= attempts; i++)); do
  [ "$stopped" = 1 ] && exit 143
  echo "retry.sh: attempt $i/$attempts: $*"
  "$@" &
  child=$!
  # wait returns early when a trapped signal arrives; keep waiting for the child to finish its checkpoint
  while :; do
    wait "$child"
    rc=$?
    kill -0 "$child" 2>/dev/null || break
  done
  child=""
  if [ "$rc" -eq 0 ]; then
    exit 0
  fi
  if [ "$rc" -eq 143 ] || [ "$stopped" = 1 ]; then
    echo "retry.sh: stopped (exit $rc); no retry"
    exit 143
  fi
  echo "retry.sh: attempt $i failed with exit $rc"
  if [ "$i" -lt "$attempts" ]; then
    echo "retry.sh: waiting ${wait_s}s before the next attempt"
    sleep "$wait_s" &
    child=$!
    wait "$child" 2>/dev/null
    child=""
    [ "$stopped" = 1 ] && exit 143
  fi
done
exit "$rc"
