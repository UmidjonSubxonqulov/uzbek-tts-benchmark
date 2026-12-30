#!/bin/bash
# job.sbatch: generic two-lane queue runner for ONE uztts Slurm job on the 2 x A100 (docs/CONTRACTS.md section 5).
# Submit it ONLY through tools/cluster/submit.sh (it checks that the cluster is free, never queues a job that waits,
# and passes -J/--time/--export); never `sbatch tools/cluster/job.sbatch` by hand.
#
# Input (exported by submit.sh): UZTTS_TAG, UZTTS_QUEUE (dir with gpu0.txt / gpu1.txt), UZTTS_ROOT (repo root;
# falls back to SLURM_SUBMIT_DIR).
# - <queue>/gpuK.txt: one shell command per line; a line whose first non-blank character is '#' is a comment,
#   blank lines are ignored, CR and a leading UTF-8 BOM are stripped, the command is the line trimmed of
#   surrounding blanks. Line numbers are physical file lines. The files are read once when the job starts (later
#   edits count for the next job).
# - Lane K runs its lines one after another, each with `bash -c "<line>"` from the repo root, stdin /dev/null,
#   in its own process group, with CUDA_VISIBLE_DEVICES=<K-th id of the job's CUDA_VISIBLE_DEVICES>,
#   HF_HOME=<root>/.cache/hf, HF_HUB_OFFLINE=1, PYTHONUNBUFFERED=1, PYTHONUTF8=1, PYTHONIOENCODING=utf-8,
#   OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=${UZTTS_THREADS:-4} (D-023, strict overcommit) and
#   UZTTS_TAG / UZTTS_LANE / UZTTS_LINENO / UZTTS_JOB. Lanes gpu0 and gpu1 run in parallel.
# - A line that exits 0 writes state/queue/<tag>/<lane>.<lineno>.done holding the sha256 of the line text. A later
#   job skips the line only if that marker exists AND matches the current text (a changed line runs again).
# - A failing line stops its lane (no retry; the next submit runs it again) and writes <lane>.failed
#   (line, exit code, time, command). The other lane goes on.
# - TERM (Slurm --signal=B:TERM@300 before the time limit, or stop.sh's scancel --signal=TERM --full): no new line
#   starts, TERM goes once to the process group of each running line, the job waits up to UZTTS_TERM_GRACE_S
#   (240) s for checkpoints, then KILLs what is left and exits 143. An interrupted line gets no done-marker, even
#   if it exits 0: the next job runs it again (the commands must resume from their checkpoints). With --full the
#   lines may see TERM twice (from Slurm and from here): handle TERM idempotently.
# - The job ends when both lanes end. Exit: 0 all lines done, 1 a lane failed, 143 stopped by a signal (lines
#   left undone), 2 bad input.
# State: state/queue/<tag>/{<lane>.status,<lane>.history,<lane>.failed,<lane>.pgid,job.status,queue_dir}.
# Logs: logs/<tag>/<lane>.log (all output of the lane's lines), logs/slurm-<jobid>.out (this script, summary).
#
# Provenance: the #SBATCH resource lines (partition, gres, cpus, mem, no-requeue) are copied from
# tools/cluster/run.sbatch of the authors' CTC ASR code base (sha256
# 19adb4f64d128efcb8657f4e5b7e7c7bd67826261706a9c36e239d91d5b57d70), as are the lessons "check that Slurm gave
# exactly 2 GPUs" and nap() (a sleep that a trapped signal interrupts). The queue runner itself is new.
# The same values are passed on the sbatch command line by submit.sh (the command line wins); keep both equal.
#SBATCH --job-name=uztts
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=160G
#SBATCH --time=3-23:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --no-requeue
#SBATCH --output=logs/slurm-%j.out

set -u
# stamp: TS = UTC time (2026-11-26T12:00:00Z), EPOCH = seconds; without a fork when bash can (>= 5.0)
FAST_TIME=0
if [ -n "${EPOCHSECONDS:-}" ] && TZ=UTC0 printf -v _t '%(%Y-%m-%dT%H)T' -1 2>/dev/null \
   && [ "$_t" = "$(date -u +%Y-%m-%dT%H)" ]; then
  FAST_TIME=1
fi
stamp() {
  if [ "$FAST_TIME" = 1 ]; then
    EPOCH=$EPOCHSECONDS; TZ=UTC0 printf -v TS '%(%Y-%m-%dT%H:%M:%SZ)T' "$EPOCH"
  else
    EPOCH=$(date +%s); TS=$(date -u +%FT%TZ)
  fi
}
ts() { stamp; printf '%s' "$TS"; }
now() { stamp; printf '%s' "$EPOCH"; }
say() { stamp; printf '%s %s\n' "$TS" "$*"; }
nap() { sleep "$1" & wait $!; }  # unlike a plain sleep, returns at once when a trapped signal arrives
die() { say "ERROR: $*"; exit "${2:-2}"; }

ROOT=${UZTTS_ROOT:-${SLURM_SUBMIT_DIR:-}}
[ -n "$ROOT" ] || die "UZTTS_ROOT / SLURM_SUBMIT_DIR not set: submit with tools/cluster/submit.sh"
cd "$ROOT" || die "cannot cd to $ROOT"
ROOT=$(pwd -P)
TAG=${UZTTS_TAG:-}
QUEUE=${UZTTS_QUEUE:-}
[[ $TAG =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$ ]] || die "bad or missing UZTTS_TAG '$TAG'"
[ -n "$QUEUE" ] && [ -d "$QUEUE" ] || die "queue dir UZTTS_QUEUE='$QUEUE' does not exist"
QUEUE=$(cd "$QUEUE" && pwd -P)
JOB=${SLURM_JOB_ID:-local$$}
GRACE=${UZTTS_TERM_GRACE_S:-240}   # must stay below the 300 s of --signal=B:TERM@300
[[ $GRACE =~ ^[0-9]+$ ]] && [ "$GRACE" -ge 1 ] && [ "$GRACE" -le 280 ] || GRACE=240
POLL=${UZTTS_POLL_S:-1}
[[ $POLL =~ ^(0\.[0-9]+|[1-9][0-9]?)$ ]] || POLL=1
STATE=state/queue/$TAG
LOGD=logs/$TAG
mkdir -p "$STATE" "$LOGD" "$ROOT/.cache/hf" || die "cannot create $STATE / $LOGD"

# Slurm must have given exactly 2 GPUs (a lesson from the authors' CTC ASR code base); lane K uses the K-th id. Outside Slurm: ids 0 and 1.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
elif [ -z "${SLURM_JOB_ID:-}" ]; then
  GPU_IDS=(0 1)
else
  GPU_IDS=()
fi
[ "${#GPU_IDS[@]}" -eq 2 ] || die "Slurm did not give 2 GPUs (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}')" 1

# read_queue FILE: runnable lines -> arrays QN (physical line numbers) and QT (trimmed command texts)
read_queue() {
  QN=() QT=()
  [ -f "$1" ] || return 0
  local n=0 line
  while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    line=${line%$'\r'}
    [ "$n" = 1 ] && line=${line#$'\xef\xbb\xbf'}   # a UTF-8 BOM (PowerShell 5.1); submit.sh rejects such files
    line=${line#"${line%%[![:space:]]*}"}
    line=${line%"${line##*[![:space:]]}"}
    [ -z "$line" ] && continue
    [ "${line:0:1}" = "#" ] && continue
    QN+=("$n") QT+=("$line")
  done < "$1"
}
# line_hash TEXT SCRATCH: H = sha256 of TEXT (no trailing newline); one fork
line_hash() { printf '%s' "$1" > "$2"; H=$(sha256sum < "$2"); H=${H%% *}; }
# atomic small-file write: put FILE LINE...
put() { local f=$1; shift; printf '%s\n' "$@" > "$f.tmp.$$" && mv -f "$f.tmp.$$" "$f"; }

# ---------------------------------------------------------------- one lane (runs in a background subshell)
run_lane() {
  local k=$1 lane=gpu$1 gpu=${GPU_IDS[$1]}
  local file=$QUEUE/gpu$1.txt log=$LOGD/gpu$1.log st=$STATE/gpu$1
  local i n text h marker got rc t0 dur total ndone=0 lane_started line_started
  LANE_STOP=0 CHILD="" FWD=""
  trap 'lane_term' TERM INT HUP
  [ "${MAIN_STOP:-0}" = 1 ] && LANE_STOP=1
  export CUDA_VISIBLE_DEVICES=$gpu HF_HOME=$ROOT/.cache/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
         PYTHONIOENCODING=utf-8 UZTTS_TAG=$TAG UZTTS_LANE=$lane UZTTS_JOB=$JOB
  # D-023: the node runs strict overcommit (vm.overcommit_memory=2). OpenBLAS/OpenMP size their per-thread
  # buffers by the CPU count, so one numpy+torch process commits ~3.4 GB with 48-96 threads but ~1 GB with 4,
  # and every forked DataLoader worker commits the parent's writable memory again. A line may still override.
  export OMP_NUM_THREADS=${UZTTS_THREADS:-4} OPENBLAS_NUM_THREADS=${UZTTS_THREADS:-4} \
         MKL_NUM_THREADS=${UZTTS_THREADS:-4} NUMEXPR_NUM_THREADS=${UZTTS_THREADS:-4}
  read_queue "$file"
  total=${#QN[@]}
  stamp; lane_started=$TS
  if [ -f "$st.failed" ]; then
    mv -f "$st.failed" "$st.failed.prev"
    say "$lane: previous failure moved to $st.failed.prev; that line runs again"
  fi
  rm -f "$st.pgid"
  lane_status() {  # state [line text started]
    stamp
    put "$st.status" "lane=$lane" "job=$JOB" "gpu=$gpu" "state=$1" "total=$total" "done=$ndone" \
        "line=${2:-}" "cmd=${3:-}" "line_started=${4:-}" "lane_started=$lane_started" "updated=$TS"
  }
  lane_status starting
  say "$lane: $total command line(s) in $file, CUDA_VISIBLE_DEVICES=$gpu"
  for i in "${!QN[@]}"; do
    n=${QN[i]} text=${QT[i]}
    line_hash "$text" "$st.hash.tmp"; h=$H
    marker=$st.$n.done
    if [ -f "$marker" ]; then
      got=""; read -r got < "$marker"
      if [ "$got" = "$h" ]; then
        ndone=$((ndone + 1))
        stamp; printf '%s\tskip\t%s\tdone before\n' "$TS" "$n" >> "$st.history"
        say "$lane: line $n already done: skipped"
        continue
      fi
      say "$lane: line $n changed since its done-marker: runs again"
      rm -f "$marker"
    fi
    [ "$LANE_STOP" = 1 ] && break
    stamp; line_started=$TS t0=$EPOCH
    lane_status running "$n" "$text" "$line_started"
    printf '%s\tstart\t%s\t%s\n' "$line_started" "$n" "$text" >> "$st.history"
    printf '== %s job %s %s line %s (%d/%d) CUDA_VISIBLE_DEVICES=%s: %s\n' \
      "$line_started" "$JOB" "$lane" "$n" "$((i + 1))" "$total" "$gpu" "$text" >> "$log"
    say "$lane: line $n started: $text"
    set -m   # job control only for this spawn: the line gets its own process group (pgid = pid)
    UZTTS_LINENO=$n bash -c "$text" < /dev/null >> "$log" 2>&1 &
    CHILD=$!
    set +m
    printf '%s\n' "$CHILD" > "$st.pgid"
    [ "$LANE_STOP" = 1 ] && lane_forward   # TERM came between the stop check and the spawn
    while :; do                            # a trapped signal ends `wait` early: wait until the line has ended
      wait "$CHILD"; rc=$?
      [ "$LANE_STOP" = 1 ] || break
      kill -0 "$CHILD" 2>/dev/null || break
    done
    rm -f "$st.pgid"; CHILD=""
    stamp; dur=$(( EPOCH - t0 ))
    if [ "$LANE_STOP" = 1 ]; then
      printf '%s\tstopped\t%s\texit=%s\t%ss\n' "$TS" "$n" "$rc" "$dur" >> "$st.history"
      printf '== %s line %s interrupted by TERM, exit %s after %ss (no done-marker)\n' "$TS" "$n" "$rc" "$dur" \
        >> "$log"
      say "$lane: line $n interrupted (exit $rc): no done-marker, it runs again in the next job"
      lane_status stopped "$n" "$text" "$line_started"
      rm -f "$st.hash.tmp"
      exit 2
    fi
    printf '%s\tend\t%s\texit=%s\t%ss\n' "$TS" "$n" "$rc" "$dur" >> "$st.history"
    printf '== %s line %s exit %s after %ss\n' "$TS" "$n" "$rc" "$dur" >> "$log"
    if [ "$rc" -ne 0 ]; then
      put "$st.failed" "line=$n" "exit=$rc" "time=$TS" "job=$JOB" "cmd=$text"
      say "$lane: line $n FAILED (exit $rc): lane stopped, no retry ($st.failed, $log)"
      lane_status failed "$n" "$text" "$line_started"
      rm -f "$st.hash.tmp"
      exit 1
    fi
    put "$marker" "$h"
    ndone=$((ndone + 1))
    say "$lane: line $n done (exit 0, ${dur}s)"
  done
  rm -f "$st.hash.tmp"
  if [ "$LANE_STOP" = 1 ]; then
    say "$lane: stopped before the next line"; lane_status stopped; exit 2
  fi
  say "$lane: all $total line(s) done"
  lane_status done
  exit 0
}
lane_forward() {  # TERM, once, to the process group of the running line
  if [ -n "$CHILD" ] && [ "$FWD" != "$CHILD" ]; then
    FWD=$CHILD
    kill -TERM -- "-$CHILD" 2>/dev/null || kill -TERM "$CHILD" 2>/dev/null
  fi
}
lane_term() { LANE_STOP=1; lane_forward; }

# ---------------------------------------------------------------- the job
MAIN_STOP=0 STOP_DEADLINE="" P0="" P1="" SIG_AT=""
on_signal() {
  MAIN_STOP=1
  [ -n "$STOP_DEADLINE" ] && return 0
  stamp; STOP_DEADLINE=$(( EPOCH + GRACE )) SIG_AT=$TS
  say "signal received: no new line starts; TERM to the running lines; waiting up to ${GRACE}s for them"
  [ -n "$P0" ] && kill -TERM "$P0" 2>/dev/null
  [ -n "$P1" ] && kill -TERM "$P1" 2>/dev/null
  return 0
}
trap on_signal TERM INT HUP

stamp; START=$EPOCH START_TS=$TS
say "== job $JOB tag $TAG on $(hostname 2>/dev/null || echo '?'), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
say "   queue $QUEUE, root $ROOT, grace ${GRACE}s"
for k in 0 1; do
  if [ -f "$QUEUE/gpu$k.txt" ]; then
    say "   gpu$k.txt sha256 $(sha256sum < "$QUEUE/gpu$k.txt" | cut -c1-64)"
  else
    say "   gpu$k.txt missing: lane gpu$k has nothing to do"
  fi
done
put "$STATE/queue_dir" "$QUEUE"
put "$STATE/job.status" "job=$JOB" "state=running" "started=$START_TS" "queue=$QUEUE"

run_lane 0 & P0=$!
run_lane 1 & P1=$!
if [ "$MAIN_STOP" = 1 ]; then  # a signal arrived while the lanes were being started
  kill -TERM "$P0" "$P1" 2>/dev/null
fi

KILLED=0
while kill -0 "$P0" 2>/dev/null || kill -0 "$P1" 2>/dev/null; do
  if [ -n "$STOP_DEADLINE" ] && [ "$(now)" -ge "$STOP_DEADLINE" ]; then
    say "grace of ${GRACE}s is over: KILL to what is left"
    for f in "$STATE"/gpu0.pgid "$STATE"/gpu1.pgid; do
      [ -f "$f" ] || continue
      read -r pg < "$f" && [ -n "$pg" ] && { kill -KILL -- "-$pg" 2>/dev/null || kill -KILL "$pg" 2>/dev/null; }
    done
    kill -KILL "$P0" "$P1" 2>/dev/null
    KILLED=1
    break
  fi
  nap "$POLL"
done
R0=0 R1=0
wait "$P0" 2>/dev/null; R0=$?
wait "$P1" 2>/dev/null; R1=$?

# ---------------------------------------------------------------- summary
lane_summary() {  # lane -> "gpu0 done 3/3" / "gpu0 failed at line 4 (exit 2), 1/5 done" / ...
  local f=$STATE/$1.status state="" total="?" ndone="?" line=""
  if [ -f "$f" ]; then
    state=$(sed -n 's/^state=//p' "$f"); total=$(sed -n 's/^total=//p' "$f")
    ndone=$(sed -n 's/^done=//p' "$f"); line=$(sed -n 's/^line=//p' "$f")
  fi
  if [ "$KILLED" = 1 ] && [ "$state" = running ]; then
    state=killed
    put "$f" "$(grep -v -e '^state=' -e '^updated=' "$f")" "state=killed" "updated=$(ts)"
  fi
  case $state in
    failed) printf '%s failed at line %s (exit %s), %s/%s done' "$1" "$line" \
              "$(sed -n 's/^exit=//p' "$STATE/$1.failed" 2>/dev/null)" "$ndone" "$total" ;;
    stopped|killed) printf '%s %s%s, %s/%s done' "$1" "$state" "${line:+ at line $line}" "$ndone" "$total" ;;
    *) printf '%s %s %s/%s' "$1" "${state:-unknown}" "$ndone" "$total" ;;
  esac
}
# A lane exits 0 only when all its lines are done (a stopped lane exits 2), so "both 0" means everything is done,
# even if a signal came after the last line had ended.
if [ "$R0" -eq 0 ] && [ "$R1" -eq 0 ] && [ "$KILLED" = 0 ]; then RC=0; RESULT=done
elif [ "$MAIN_STOP" = 1 ]; then RC=143; RESULT=stopped
else RC=1; RESULT=failed; fi
S0=$(lane_summary gpu0) S1=$(lane_summary gpu1)
put "$STATE/job.status" "job=$JOB" "state=$RESULT" "started=$START_TS" \
    "ended=$(ts)" "exit=$RC" "signal_at=$SIG_AT" "gpu0=$S0" "gpu1=$S1" "queue=$QUEUE"
say "== SUMMARY job $JOB tag $TAG: $RESULT; $S0; $S1; $(( $(now) - START ))s; exit $RC"
exit "$RC"
