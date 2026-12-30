#!/bin/bash
# step_line.sh: run ONE line of a busy lane on the GPU of a finished lane, as an extra step of our RUNNING job (D-032).
#   nohup setsid bash tools/cluster/step_line.sh <job_id> <tag> <owner_lane> <line_no> <free_lane> >/dev/null 2>&1 &
#   e.g. ... step_line.sh 3353 train1 gpu1 15 gpu0          (everything is logged to logs/<tag>/step_<owner>_line<n>.log)
#
# Why: a lane reads its queue file once, at its start (job.sbatch read_queue). When one lane finishes early, its GPU
# idles inside our allocation while the other lane still has lines. This runs a later line of the busy (owner) lane
# on the idle GPU as `srun --jobid=<job> --overlap`: a step of the SAME job, so no new job, nothing PENDING and no
# --dependency (admin rule unchanged). The line runs as in run_lane: `bash -c "<line>"` (bash execs the command, so
# retry.sh is the task process and gets TERM), cwd = repo root, stdin /dev/null, the same environment variables.
#
# Done-marker protocol (same file and text hash as job.sbatch):
#   - exit 0: the marker is written, so the owner lane skips the line when it gets there;
#   - the owner lane starts the line it runs just before <line_no> while this step still runs: the marker is written
#     early ("claim", recorded in <marker>.claim with this script's pid), so the owner never starts a second process
#     in the same run directory;
#   - the line fails or is stopped: no marker (a claimed one is removed with its .claim), so the owner lane, or the
#     next job, runs the line again and it resumes from its own checkpoints.
#   A <marker>.claim left behind without a live step_line.sh means that marker may be false: check the run.
# The job does NOT wait for this step: when both lanes end, Slurm ends the job and the step with it (TERM first).
# So pick a line the owner lane is not expected to reach before this step ends (normally the owner's last line).
# Stop this step gracefully: kill -TERM <step_line pid> (it sends `scancel --signal=TERM <job>.<step>`).
# Refuses (exit 3) unless: the job is ours, named uztts-<tag> and RUNNING; <free_lane> of this job is state=done;
# the owner lane of this job is running a line before <line_no>; the owner's queue file is unchanged since the job
# started (sha256 in logs/slurm-<job>.out); the line is runnable; it has no done-marker. Exit: the line's exit code.
set -u
trap '' PIPE HUP
cd "$(dirname "$0")/../.." || exit 2
ROOT=$(pwd -P)
JOB=${1:-} TAG=${2:-} OWNER=${3:-} N=${4:-} FREE=${5:-}
USER_NAME=${UZTTS_USER:-clusteruser}
POLL_S=${UZTTS_STEP_POLL_S:-30}
GRACE_S=${UZTTS_STEP_GRACE_S:-240}
if ! [[ $JOB =~ ^[0-9]+$ && $TAG =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$ && $OWNER =~ ^gpu[01]$ && $N =~ ^[1-9][0-9]*$ \
        && $FREE =~ ^gpu[01]$ && $OWNER != "$FREE" ]]; then
  echo "usage: bash tools/cluster/step_line.sh <job_id> <tag> <owner_lane gpu0|gpu1> <line_no> <free_lane gpu0|gpu1>" >&2
  exit 2
fi
STATE=state/queue/$TAG
LOGD=logs/$TAG
mkdir -p "$LOGD" || exit 2
LOG=$LOGD/step_${OWNER}_line${N}.log
exec < /dev/null >> "$LOG" 2>&1      # from here on everything goes to the log; no stdout that can break
MARKER=$STATE/$OWNER.$N.done
STEPNAME=uztts-$TAG-step
say() { printf '%s step_line[%s]: %s\n' "$(date -u +%FT%TZ)" "$$" "$*"; }
refuse() { say "REFUSED: $*"; exit 3; }
field() { sed -n "s/^$2=//p" "$1" 2>/dev/null | head -n 1; }   # field FILE KEY
hash_of() { local h; h=$(printf '%s' "$1" | sha256sum); printf '%s' "${h%% *}"; }

# --- checks
read -r jstate jname juser < <(squeue -h -j "$JOB" -o '%T %j %u' 2>/dev/null)
[ "${jstate:-}" = RUNNING ] && [ "${jname:-}" = "uztts-$TAG" ] && [ "${juser:-}" = "$USER_NAME" ] \
  || refuse "job $JOB is not our RUNNING uztts-$TAG (state=${jstate:-none} name=${jname:-?} user=${juser:-?})"
[ "$(field "$STATE/$FREE.status" job)" = "$JOB" ] && [ "$(field "$STATE/$FREE.status" state)" = done ] \
  || refuse "$FREE of job $JOB is not done ($STATE/$FREE.status)"
GPU=$(field "$STATE/$FREE.status" gpu)
[[ $GPU =~ ^[0-9]+$ ]] || refuse "no gpu id in $STATE/$FREE.status"
[ "$(field "$STATE/$OWNER.status" job)" = "$JOB" ] && [ "$(field "$STATE/$OWNER.status" state)" = running ] \
  || refuse "$OWNER of job $JOB is not running ($STATE/$OWNER.status)"
cur=$(field "$STATE/$OWNER.status" line)
[[ $cur =~ ^[0-9]+$ ]] && [ "$cur" -lt "$N" ] || refuse "$OWNER is at line '${cur}', not before line $N"
[ ! -e "$MARKER" ] || refuse "$MARKER exists already"
[ ! -e "$MARKER.claim" ] || refuse "$MARKER.claim exists (another step_line.sh, or a dead one: check it)"
QFILE=$(cat "$STATE/queue_dir" 2>/dev/null)/$OWNER.txt
[ -f "$QFILE" ] || refuse "queue file $QFILE not found"
qsha=$(sha256sum < "$QFILE"); qsha=${qsha%% *}
jsha=$(sed -n "s/.* $OWNER\.txt sha256 \([0-9a-f]\{64\}\)\$/\1/p" "logs/slurm-$JOB.out" 2>/dev/null | head -n 1)
[ -n "$jsha" ] && [ "$qsha" = "$jsha" ] \
  || refuse "$QFILE changed since job $JOB started (now $qsha, at start ${jsha:-unknown}): the lane runs its old copy"
# runnable lines of the owner's queue file, trimmed exactly as job.sbatch read_queue does. PREV = the last line before
# N that the owner will really start (a line whose done-marker matches is skipped without a status update).
TEXT="" PREV=0 n=0
while IFS= read -r line || [ -n "$line" ]; do
  n=$((n + 1))
  line=${line%$'\r'}
  [ "$n" = 1 ] && line=${line#$'\xef\xbb\xbf'}
  line=${line#"${line%%[![:space:]]*}"}
  line=${line%"${line##*[![:space:]]}"}
  [ -z "$line" ] && continue
  [ "${line:0:1}" = "#" ] && continue
  if [ "$n" -lt "$N" ]; then
    got=""; [ -f "$STATE/$OWNER.$n.done" ] && read -r got < "$STATE/$OWNER.$n.done"
    [ "$got" = "$(hash_of "$line")" ] || PREV=$n
  elif [ "$n" = "$N" ]; then
    TEXT=$line
  fi
done < "$QFILE"
[ -n "$TEXT" ] || refuse "line $N of $QFILE is not a runnable line"
[ "$PREV" -ge "$cur" ] || refuse "internal: PREV $PREV < owner line $cur"
H=$(hash_of "$TEXT")

# --- the step; the owner lane is watched meanwhile
CLAIMED=0 SPID="" STOPPED=0 CONFLICT=0 TERM_AT=0 STEPID=""
claim() {
  printf 'pid=%s\nhost=%s\ntime=%s\njob=%s\n' "$$" "$(hostname)" "$(date -u +%FT%TZ)" "$JOB" > "$MARKER.claim" &&
  printf '%s\n' "$H" > "$MARKER.tmp.$$" && mv -f "$MARKER.tmp.$$" "$MARKER"
}
unclaim() { rm -f "$MARKER" "$MARKER.claim"; }
find_step() {  # -> STEPID (e.g. 3353.1) of our step, by name
  [ -n "$STEPID" ] && return 0
  STEPID=$(squeue -h -s -j "$JOB" -o '%i %j' 2>/dev/null | awk -v n="$STEPNAME" '$2 == n {print $1; exit}')
  [ -n "$STEPID" ]
}
stop_step() {  # graceful: TERM to the step's tasks through Slurm (srun itself would turn TERM into SIGKILL)
  [ "$TERM_AT" != 0 ] && return 0
  TERM_AT=$(date +%s)
  if find_step; then scancel --signal=TERM "$STEPID"; say "TERM sent to step $STEPID (scancel exit $?)"
  else say "step id not found: TERM to srun $SPID (Slurm then kills the tasks)"; kill -TERM "$SPID" 2>/dev/null; fi
}
on_term() { STOPPED=1; [ -n "$SPID" ] && stop_step; }
trap on_term TERM INT
say "start: job $JOB, $OWNER line $N on $FREE (CUDA_VISIBLE_DEVICES=$GPU inside the step), owner at line $cur," \
    "claim when the owner starts line $PREV; hash $H; $TEXT"
srun --jobid="$JOB" --overlap --gres=gpu:2 -n1 -c8 -J "$STEPNAME" --chdir="$ROOT" \
  env CUDA_VISIBLE_DEVICES="$GPU" HF_HOME="$ROOT/.cache/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
      PYTHONIOENCODING=utf-8 UZTTS_TAG="$TAG" UZTTS_LANE="$FREE" UZTTS_JOB="$JOB" UZTTS_LINENO="$N" \
      OMP_NUM_THREADS="${UZTTS_THREADS:-4}" OPENBLAS_NUM_THREADS="${UZTTS_THREADS:-4}" \
      MKL_NUM_THREADS="${UZTTS_THREADS:-4}" NUMEXPR_NUM_THREADS="${UZTTS_THREADS:-4}" \
      bash -c "$TEXT" < /dev/null &
SPID=$!
[ "$STOPPED" = 1 ] && stop_step   # TERM came between the trap and the spawn
while kill -0 "$SPID" 2>/dev/null; do
  find_step >/dev/null 2>&1 && [ -z "${SAID_STEP:-}" ] && SAID_STEP=1 && say "running as step $STEPID"
  oline=$(field "$STATE/$OWNER.status" line) ostate=$(field "$STATE/$OWNER.status" state)
  if [ "$CLAIMED" = 0 ] && [[ $oline =~ ^[0-9]+$ ]] && [ "$oline" -ge "$PREV" ] && [ "$oline" -lt "$N" ]; then
    claim && CLAIMED=1 && say "claim: $OWNER started line $oline while this step runs: $MARKER written early"
  fi
  if [ "$CONFLICT" = 0 ] && [ "$CLAIMED" = 0 ] && [ "$oline" = "$N" ] && [ "$ostate" = running ]; then
    CONFLICT=1   # the owner started this very line itself: it owns the run directory; stop this step
    say "WARNING: $OWNER started line $N itself while this step runs: stopping this step, the owner keeps the run"
    stop_step
  fi
  if [ "$TERM_AT" != 0 ] && [ $(( $(date +%s) - TERM_AT )) -ge "$GRACE_S" ]; then
    say "step still there ${GRACE_S}s after TERM: killing srun"; kill -KILL "$SPID" 2>/dev/null
  fi
  sleep "$POLL_S" & wait $! 2>/dev/null
done
wait "$SPID"; rc=$?
if [ "$rc" -eq 0 ] && [ "$STOPPED" = 0 ] && [ "$CONFLICT" = 0 ]; then
  [ "$CLAIMED" = 1 ] || claim
  rm -f "$MARKER.claim"
  say "done: exit 0; $MARKER written, $OWNER skips line $N"
  exit 0
fi
[ "$CLAIMED" = 1 ] && unclaim && say "claimed marker removed"
say "line $N ended with exit $rc (stopped=$STOPPED conflict=$CONFLICT): no done-marker from this step;" \
    "$OWNER or the next job runs it again (resumes)"
[ "$rc" -eq 0 ] && exit 1
exit "$rc"
