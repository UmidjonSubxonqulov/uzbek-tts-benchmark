#!/bin/bash
# overlap_queue.sh: run a queue file, line after line, each line as ONE extra step of our RUNNING job (D-032 overlap).
#   nohup setsid bash tools/cluster/overlap_queue.sh <job_id> <job_tag> <ovl_tag> <queue_file> <gpu_index> >/dev/null 2>&1 &
#   e.g. ... overlap_queue.sh 3880 train2 metrics54a queues/metrics54a/ovl.txt 1   (log: logs/<ovl_tag>/ovl.log)
#
# Why: a long job keeps both GPUs for days while they still have free memory. Each line of <queue_file> runs as
# `srun --jobid=<job> --overlap`, a step of the SAME job (so no new job, nothing PENDING, no --dependency: the admin
# rule is unchanged), on the GPU <gpu_index> that one of the job's lanes already uses (it shares that GPU).
# Each line runs exactly as in step_line.sh / job.sbatch run_lane: the same srun flags, `bash -c "<line>"` (bash
# execs the command, so the task process, e.g. retry.sh, gets TERM), cwd = repo root, stdin /dev/null, the same
# environment (CUDA_VISIBLE_DEVICES=<gpu_index>, HF_HUB_OFFLINE=1, OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=4 (D-023),
# UZTTS_TAG=<ovl_tag>, UZTTS_LANE=ovl, UZTTS_JOB, UZTTS_LINENO), step name uztts-<ovl_tag>-step.
#
# Queue file: the format of job.sbatch (blank and '#' lines skipped, CR and a leading BOM stripped, the command is
# the trimmed line, line numbers are physical lines). It is read ONCE, at the start (a snapshot is kept as
# state/queue/<ovl_tag>/ovl.queue and its sha256 is logged); later edits count for the next start.
# Done-markers: state/queue/<ovl_tag>/ovl.<lineno>.done holds the sha256 of the line text (as job.sbatch). A line
# whose marker matches is skipped; a changed line runs again. No retries (a line may wrap itself in retry.sh).
#   - exit 0: marker written, next line;
#   - exit != 0: ovl.failed (line, exit, time, ...) is written and the queue stops (exit 1). The next start runs
#     the line again (the old file is kept as ovl.failed.prev);
#   - the job is not RUNNING before a line, or ends while a step runs (the step dies with it): stopped, no marker,
#     exit 4;
#   - the job is stopping: its batch script got TERM (stop.sh's `scancel --signal=TERM --full`, which also TERMs
#     this step directly, or --signal=B:TERM@300 before the time limit), seen as job.sbatch's "signal received"
#     line in logs/slurm-<job>.out. No new line starts; a running step gets `scancel --signal=TERM <job>.<step>`
#     at once (Slurm itself would give it only KillWait = 30 s when the job ends); no marker even after exit 0
#     (as job.sbatch: an interrupted line exits 0 after its checkpoint but is not done); exit 4;
#   - TERM/INT to this script: `scancel --signal=TERM <job>.<step>` for the running step, up to UZTTS_STEP_GRACE_S
#     (240) s for it to end, then KILL to the step and its srun; no marker, exit 143.
# The job does NOT wait for these steps: when both lanes end, Slurm ends the job and the step with it.
# Stop it gracefully: kill -TERM <overlap_queue pid> (the pid is in ovl.status and ovl.lock/owner).
# Refuses (exit 3, logged) unless: the job is ours, named uztts-<job_tag> and RUNNING; <gpu_index> is the gpu= of
# state/queue/<job_tag>/gpu0.status or gpu1.status of this job; the queue file exists and is readable; <ovl_tag> is
# not a queue job's tag; no live overlap_queue.sh holds state/queue/<ovl_tag>/ovl.lock (a lock whose pid is dead
# is taken over); the job is not stopping; the job has no step named uztts-<ovl_tag>-step yet (one left by an
# earlier instance that died, e.g. kill -9, may still run the same line in the same run directory).
# It never calls sbatch and never writes anything of the job's lanes (state/queue/<job_tag>). It signals only step
# ids of the form <job>.<number> that carry its own step name, never a whole job.
# State: state/queue/<ovl_tag>/{ovl.status,ovl.history,ovl.failed,ovl.queue,ovl.<n>.done,ovl.lock/}.
# Exit: 0 all lines done, 1 a line failed, 2 usage, 3 refused, 4 the job is no longer RUNNING or is stopping,
# 143 TERM/INT.
set -u
trap '' PIPE HUP
JOB=${1:-} JTAG=${2:-} OTAG=${3:-} QARG=${4:-} GPU=${5:-}
TAG_RE='^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$'
if [ $# -ne 5 ] || ! [[ $JOB =~ ^[0-9]+$ && $JTAG =~ $TAG_RE && $OTAG =~ $TAG_RE && -n $QARG && $GPU =~ ^[0-9]+$ ]]
then
  echo "usage: bash tools/cluster/overlap_queue.sh <job_id> <job_tag> <ovl_tag> <queue_file> <gpu_index>" >&2
  exit 2
fi
case $QARG in /*) QFILE=$QARG ;; *) QFILE=$PWD/$QARG ;; esac   # relative to the caller's directory
cd "$(dirname "$0")/../.." || exit 2
ROOT=$(pwd -P)
USER_NAME=${UZTTS_USER:-clusteruser}
POLL_S=${UZTTS_STEP_POLL_S:-5}
[[ $POLL_S =~ ^(0\.[0-9]*[1-9][0-9]*|[1-9][0-9]{0,2})$ ]] || POLL_S=5
GRACE_S=${UZTTS_STEP_GRACE_S:-240}
[[ $GRACE_S =~ ^[1-9][0-9]{0,4}$ ]] || GRACE_S=240
# CPUs per step (srun -c). Default 8 = the D-032 / step_line.sh value; a CPU-bound line may ask for more (<= 32 of the
# job's 48). An invalid value is a usage error, never silently replaced.
CPUS=${UZTTS_OVL_CPUS:-8}
if ! [[ $CPUS =~ ^[1-9][0-9]?$ ]] || [ "$CPUS" -gt 32 ]; then
  echo "UZTTS_OVL_CPUS must be a whole number in 1..32, got '$CPUS'" >&2
  exit 2
fi
STATE=state/queue/$OTAG
JSTATE_DIR=state/queue/$JTAG
LOGD=logs/$OTAG
mkdir -p "$LOGD" || exit 2
LOG=$LOGD/ovl.log
exec < /dev/null >> "$LOG" 2>&1      # from here on everything goes to the log; no stdout that can break
STEPNAME=uztts-$OTAG-step
HOST=$(hostname 2>/dev/null || echo '?')
LOCK=$STATE/ovl.lock

say() { printf '%s overlap_queue[%s]: %s\n' "$(date -u +%FT%TZ)" "$$" "$*"; }
refuse() { say "REFUSED: $*"; exit 3; }
field() { sed -n "s/^$2=//p" "$1" 2>/dev/null | head -n 1; }   # field FILE KEY
hash_of() { local h; h=$(printf '%s' "$1" | sha256sum); printf '%s' "${h%% *}"; }   # = job.sbatch line_hash
put() { local f=$1; shift; printf '%s\n' "$@" > "$f.tmp.$$" && mv -f "$f.tmp.$$" "$f"; }   # atomic small file
nap() { sleep "$1" & wait $! 2>/dev/null; }   # unlike a plain sleep, returns at once when a trapped signal arrives

# job_check: 0 if the job is our RUNNING uztts-<job_tag>. squeue prints nothing when it fails or the job is gone:
# then it asks twice more (POLL_S apart) before it decides. Sets JSTATE JNAME JUSER.
JSTATE="" JNAME="" JUSER=""
job_check() {
  local i
  for i in 1 2 3; do
    JSTATE="" JNAME="" JUSER=""
    read -r JSTATE JNAME JUSER < <(squeue -h -j "$JOB" -o '%T %j %u' 2>/dev/null)
    [ -n "$JSTATE" ] && break
    [ "$i" -lt 3 ] && nap "$POLL_S"
  done
  [ "$JSTATE" = RUNNING ] && [ "$JNAME" = "uztts-$JTAG" ] && [ "$JUSER" = "$USER_NAME" ]
}
# job_stopping: 0 once the job's batch script (job.sbatch on_signal) has logged that it got a signal. The job then
# stays RUNNING for up to its 240 s grace, so job_check alone cannot see it.
SLOG=logs/slurm-$JOB.out
job_stopping() { grep -q -F ' signal received: no new line starts' "$SLOG" 2>/dev/null; }

# --- signals: no new line after TERM/INT; a running step gets TERM through Slurm (stop_step below)
STOPPED=0 SPID="" STEPID="" USED_STEPS="" TERM_AT=0 KILLED=0 JSTOP=0
named_steps() {  # ids (<job>.<number> only) of the job's steps that carry our step name
  squeue -h -s -j "$JOB" -o '%i %j' 2>/dev/null |
    awk -v n="$STEPNAME" -v j="$JOB" '$2 == n && $1 ~ ("^" j "\\.[0-9]+$") {print $1}'
}
find_step() {  # -> STEPID (e.g. 3880.4): the newest step with our name that was not there before this line's srun
  [ -n "$STEPID" ] && return 0
  STEPID=$(named_steps | awk -v used=" $USED_STEPS " 'index(used, " " $1 " ") == 0' | sort -t. -k2,2n | tail -n 1)
  [ -n "$STEPID" ]
}
stop_step() {  # graceful: TERM to the step's tasks through Slurm (srun itself would turn TERM into SIGKILL)
  [ "$TERM_AT" != 0 ] && return 0
  TERM_AT=$(date +%s)
  local i
  for i in 1 2 3 4 5; do   # a step that has just been spawned may not be in squeue yet
    kill -0 "$SPID" 2>/dev/null || return 0
    find_step && break
    sleep 1
  done
  if [ -n "$STEPID" ]; then scancel --signal=TERM "$STEPID"; say "TERM sent to step $STEPID (scancel exit $?)"
  else say "step id not found: TERM to srun $SPID (Slurm then kills the tasks)"; kill -TERM "$SPID" 2>/dev/null; fi
}
on_term() { STOPPED=1; [ -n "$SPID" ] && stop_step; }
trap on_term TERM INT

# --- checks
say "start: pid $$ on $HOST; job $JOB ($JTAG), overlap tag $OTAG, gpu $GPU, queue file $QFILE"
[ "$OTAG" != "$JTAG" ] || refuse "ovl_tag $OTAG is the job's own tag: pick another one"
for f in "$STATE/gpu0.status" "$STATE/gpu1.status" "$STATE/job.status" "$STATE/queue_dir"; do
  [ -e "$f" ] && refuse "$STATE belongs to a queue job ($f exists): pick another ovl_tag"
done
HAVE_LOCK=0
release_lock() { [ "$HAVE_LOCK" = 1 ] && [ "$(field "$LOCK/owner" pid)" = "$$" ] && rm -rf "$LOCK"; }
trap 'release_lock' EXIT
mkdir -p "$STATE" || refuse "cannot create $STATE"
if ! mkdir "$LOCK" 2>/dev/null; then   # mkdir is atomic: one instance per ovl_tag
  opid=$(field "$LOCK/owner" pid) ohost=$(field "$LOCK/owner" host)
  [[ $opid =~ ^[0-9]+$ ]] \
    || refuse "$LOCK exists without a pid (an instance is starting, or one died early: check, then remove it by hand)"
  [ -z "$ohost" ] || [ "$ohost" = "$HOST" ] || refuse "$LOCK is held by pid $opid on $ohost: cannot check it from $HOST"
  kill -0 "$opid" 2>/dev/null && refuse "another overlap_queue.sh (pid $opid) holds $LOCK"
  say "stale lock $LOCK (pid $opid is dead): taken over"
  rm -rf "$LOCK"; mkdir "$LOCK" 2>/dev/null || refuse "cannot take $LOCK"
fi
put "$LOCK/owner" "pid=$$" "host=$HOST" "time=$(date -u +%FT%TZ)" "job=$JOB" "gpu=$GPU" "queue=$QFILE"
[ "$(field "$LOCK/owner" pid)" = "$$" ] || refuse "lost $LOCK to pid $(field "$LOCK/owner" pid)"
HAVE_LOCK=1
job_check || refuse "job $JOB is not our RUNNING uztts-$JTAG (state=${JSTATE:-none} name=${JNAME:-?} user=${JUSER:-?})"
job_stopping && refuse "job $JOB is stopping: $SLOG has job.sbatch's 'signal received' line (stop.sh or the time limit)"
pre=$(named_steps | tr '\n' ' '); pre=${pre% }
[ -z "$pre" ] || refuse "job $JOB already has step(s) named $STEPNAME: $pre (an earlier instance's step may still" \
  "run this queue's line; see squeue -s -j $JOB and $LOG, start again once it is gone)"
GPUS=""
for lane in gpu0 gpu1; do
  f=$JSTATE_DIR/$lane.status
  [ "$(field "$f" job)" = "$JOB" ] || continue
  g=$(field "$f" gpu)
  [[ $g =~ ^[0-9]+$ ]] && GPUS="$GPUS $g"
done
case " $GPUS " in
  *" $GPU "*) ;;
  *) refuse "gpu $GPU is not a GPU of job $JOB (gpu= of $JSTATE_DIR/gpu0,gpu1.status of this job:${GPUS:- none})" ;;
esac
[ -f "$QFILE" ] && [ -r "$QFILE" ] || refuse "queue file $QFILE does not exist or is not readable"

# --- the queue, read once (job.sbatch read_queue): QN = physical line numbers, QT = trimmed texts
SNAP=$STATE/ovl.queue
cp -f "$QFILE" "$SNAP.tmp.$$" 2>/dev/null || refuse "cannot read $QFILE"
QSHA=$(sha256sum < "$SNAP.tmp.$$"); QSHA=${QSHA%% *}
mv -f "$SNAP.tmp.$$" "$SNAP"
QN=() QT=()
n=0
while IFS= read -r line || [ -n "$line" ]; do
  n=$((n + 1))
  line=${line%$'\r'}
  [ "$n" = 1 ] && line=${line#$'\xef\xbb\xbf'}
  line=${line#"${line%%[![:space:]]*}"}
  line=${line%"${line##*[![:space:]]}"}
  [ -z "$line" ] && continue
  [ "${line:0:1}" = "#" ] && continue
  QN+=("$n") QT+=("$line")
done < "$SNAP"
TOTAL=${#QN[@]} NDONE=0 STARTED=$(date -u +%FT%TZ)
say "queue $QFILE sha256 $QSHA: $TOTAL runnable line(s), read once (copy: $SNAP)"
say "each line: srun --jobid=$JOB --overlap -c$CPUS, step $STEPNAME, CUDA_VISIBLE_DEVICES=$GPU, grace ${GRACE_S}s"
ovl_status() {  # state [line cmd line_started]
  put "$STATE/ovl.status" "ovl=$OTAG" "job=$JOB" "job_tag=$JTAG" "gpu=$GPU" "state=$1" "total=$TOTAL" \
      "done=$NDONE" "line=${2:-}" "cmd=${3:-}" "step=${STEPID:-}" "line_started=${4:-}" "started=$STARTED" \
      "queue=$QFILE" "queue_sha256=$QSHA" "pid=$$" "host=$HOST" "updated=$(date -u +%FT%TZ)"
}
hist() { printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$(IFS=$'\t'; printf '%s' "$*")" >> "$STATE/ovl.history"; }
if [ -f "$STATE/ovl.failed" ]; then
  mv -f "$STATE/ovl.failed" "$STATE/ovl.failed.prev"
  say "previous failure moved to $STATE/ovl.failed.prev; that line runs again"
fi
ovl_status running

# --- the lines, one step each
for i in "${!QN[@]}"; do
  n=${QN[i]} text=${QT[i]}
  h=$(hash_of "$text")
  marker=$STATE/ovl.$n.done
  if [ -f "$marker" ]; then
    got=""; read -r got < "$marker"
    if [ "$got" = "$h" ]; then
      NDONE=$((NDONE + 1)); hist skip "$n" "done before"; say "line $n already done: skipped"
      continue
    fi
    say "line $n changed since its done-marker: runs again"
    rm -f "$marker"
  fi
  [ "$STOPPED" = 1 ] && break
  if job_stopping; then
    say "job $JOB is stopping (job.sbatch got a signal, $SLOG): stopped before line $n"
    hist notrunning "$n" "job stopping"
    ovl_status stopped "$n" "$text"
    exit 4
  fi
  if ! job_check; then
    say "job $JOB is no longer RUNNING (state=${JSTATE:-gone}): stopped before line $n"
    hist notrunning "$n" "state=${JSTATE:-gone}"
    ovl_status stopped "$n" "$text"
    exit 4
  fi
  [ "$STOPPED" = 1 ] && break
  STEPID="" TERM_AT=0 KILLED=0 finds=0
  USED_STEPS="$USED_STEPS $(named_steps | tr '\n' ' ')"   # a step of an earlier line may linger (COMPLETING)
  lstart=$(date -u +%FT%TZ) t0=$(date +%s)
  ovl_status running "$n" "$text" "$lstart"
  hist start "$n" "$text"
  printf '== %s job %s %s line %s (%d/%d) gpu %s step %s: %s\n' \
    "$lstart" "$JOB" "$OTAG" "$n" "$((i + 1))" "$TOTAL" "$GPU" "$STEPNAME" "$text"
  say "line $n started (hash $h): $text"
  srun --jobid="$JOB" --overlap --gres=gpu:2 -n1 -c"$CPUS" -J "$STEPNAME" --chdir="$ROOT" \
    env CUDA_VISIBLE_DEVICES="$GPU" HF_HOME="$ROOT/.cache/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
        PYTHONIOENCODING=utf-8 UZTTS_TAG="$OTAG" UZTTS_LANE=ovl UZTTS_JOB="$JOB" UZTTS_LINENO="$n" \
        OMP_NUM_THREADS="${UZTTS_THREADS:-4}" OPENBLAS_NUM_THREADS="${UZTTS_THREADS:-4}" \
        MKL_NUM_THREADS="${UZTTS_THREADS:-4}" NUMEXPR_NUM_THREADS="${UZTTS_THREADS:-4}" \
        bash -c "$text" < /dev/null &
  SPID=$!
  [ "$STOPPED" = 1 ] && stop_step   # TERM came between the stop check and the spawn
  while kill -0 "$SPID" 2>/dev/null; do
    if [ -z "$STEPID" ] && [ "$finds" -lt 30 ]; then
      finds=$((finds + 1))
      if find_step; then say "line $n runs as step $STEPID"; ovl_status running "$n" "$text" "$lstart"
      elif [ "$finds" = 30 ]; then
        say "WARNING: srun $SPID is alive but no step $STEPNAME is in squeue -s -j $JOB after 30 polls" \
            "(step creation waiting? see the srun lines above); a TERM then goes to srun itself"
      fi
    fi
    if [ "$JSTOP" = 0 ] && [ "$TERM_AT" = 0 ] && job_stopping; then
      JSTOP=1
      say "job $JOB is stopping (job.sbatch got a signal, $SLOG): TERM to the step so line $n can save first"
      stop_step
    fi
    if [ "$TERM_AT" != 0 ] && [ "$KILLED" = 0 ] && [ $(( $(date +%s) - TERM_AT )) -ge "$GRACE_S" ]; then
      KILLED=1
      say "step ${STEPID:-?} still there ${GRACE_S}s after TERM: KILL to the step and to srun $SPID"
      [ -n "$STEPID" ] && scancel --signal=KILL "$STEPID"
      kill -KILL "$SPID" 2>/dev/null
    fi
    nap "$POLL_S"
  done
  wait "$SPID"; rc=$?
  SPID=""
  dur=$(( $(date +%s) - t0 ))
  [ -n "$STEPID" ] && USED_STEPS="$USED_STEPS $STEPID"
  if [ "$STOPPED" = 1 ]; then
    printf '== %s line %s interrupted by TERM, exit %s after %ss (no done-marker)\n' "$(date -u +%FT%TZ)" "$n" \
      "$rc" "$dur"
    hist stopped "$n" "exit=$rc" "${dur}s"
    say "line $n interrupted (exit $rc, killed=$KILLED): no done-marker, it runs again at the next start"
    ovl_status stopped "$n" "$text" "$lstart"
    exit 143
  fi
  if [ "$JSTOP" = 1 ] || job_stopping; then   # the step may have had TERM (stop.sh --full, or ours): not done
    printf '== %s line %s: job %s is stopping (job.sbatch got a signal), exit %s after %ss (no done-marker)\n' \
      "$(date -u +%FT%TZ)" "$n" "$JOB" "$rc" "$dur"
    hist stopped "$n" "exit=$rc" "${dur}s" "job stopping"
    say "job $JOB is stopping: line $n (exit $rc) gets no done-marker, it runs again at the next start"
    ovl_status stopped "$n" "$text" "$lstart"
    exit 4
  fi
  if ! job_check; then   # the job ended while the step ran: the step died with it, whatever its exit code
    printf '== %s line %s: job %s is no longer RUNNING (state %s), exit %s after %ss (no done-marker)\n' \
      "$(date -u +%FT%TZ)" "$n" "$JOB" "${JSTATE:-gone}" "$rc" "$dur"
    hist stopped "$n" "exit=$rc" "${dur}s" "job state=${JSTATE:-gone}"
    say "job $JOB is no longer RUNNING (state=${JSTATE:-gone}) after line $n (exit $rc): stopped, no done-marker"
    ovl_status stopped "$n" "$text" "$lstart"
    exit 4
  fi
  printf '== %s line %s exit %s after %ss\n' "$(date -u +%FT%TZ)" "$n" "$rc" "$dur"
  hist end "$n" "exit=$rc" "${dur}s"
  if [ "$rc" -ne 0 ]; then
    put "$STATE/ovl.failed" "line=$n" "exit=$rc" "time=$(date -u +%FT%TZ)" "job=$JOB" "gpu=$GPU" \
        "step=${STEPID:-}" "cmd=$text"
    say "line $n FAILED (exit $rc): stopped, no retry ($STATE/ovl.failed, $LOG)"
    ovl_status failed "$n" "$text" "$lstart"
    exit 1
  fi
  put "$marker" "$h"
  NDONE=$((NDONE + 1))
  say "line $n done (exit 0, ${dur}s, step ${STEPID:-?}): $marker"
done
STEPID=""
if [ "$STOPPED" = 1 ]; then
  say "stopped by a signal before the next line: $NDONE/$TOTAL done"
  hist stopped - "before the next line"
  ovl_status stopped
  exit 143
fi
say "all $TOTAL line(s) done"
ovl_status done
exit 0
