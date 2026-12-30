#!/bin/bash
# status.sh: what runs on the cluster and how far the uztts queue is (docs/CONTRACTS.md section 5).
#   bash tools/cluster/status.sh [tag] [-n LINES]
# Shows: our Slurm jobs (squeue; a PENDING one is flagged: the admin rule forbids it), our last jobs (sacct),
# everything in partition gpu, GPU memory/utilisation and compute processes, whether a new job may be submitted
# (check_free.sh), per-lane progress of the queue (done/total, current line, failure), and log tails.
# Without a tag it shows the tag of the last submitted job (state/cluster/last_job), else every tag in state/queue/.
# Read-only: it never submits, cancels or changes anything.
#
# Provenance: the layout follows tools/cluster/status.sh of the authors' CTC ASR code base
# (sha256 f28dfa82d5ab92aecd6827cf2d80c0696da5a9f49159b7fedcd23a33ebd3c1c5): its squeue format, the PENDING
# warning, "an squeue error means unknown" and the nvidia-smi query. The queue part is new.
cd "$(dirname "$0")/../.." || exit 1
USER_NAME=${UZTTS_USER:-clusteruser}
N=15 TAG=""
usage() { echo "status.sh: $1" >&2; echo "usage: bash tools/cluster/status.sh [tag] [-n LINES]" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case $1 in
    -n) [ $# -ge 2 ] || usage "-n needs a value"; N=$2; shift 2 ;;   # (a bare `shift 2` would loop forever)
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    -*) usage "unknown option $1" ;;
    *) [ -z "$TAG" ] || usage "more than one tag ($TAG, $1)"; TAG=$1; shift ;;
  esac
done
[[ $N =~ ^[0-9]+$ ]] || usage "-n LINES must be a number, got '$N'"
kv() { sed -n "s/^$1=//p" "$2" 2>/dev/null | head -n 1; }   # kv KEY FILE

echo "== our jobs (squeue -u $USER_NAME)"
if q=$(squeue -h -u "$USER_NAME" -o "%i %j %P %T %M %l %R" 2>&1); then
  if [[ $q =~ [^[:space:]] ]]; then
    printf '%s\n' "JOBID NAME PARTITION STATE TIME LIMIT REASON" "$q" | column -t 2>/dev/null \
      || printf '%s\n' "$q"
    for j in $(printf '%s\n' "$q" | awk '$4 == "PENDING" { print $1 }'); do
      echo "WARNING: job $j is PENDING: the admin rule forbids a waiting job. Cancel it now: scancel $j"
    done
  else
    echo "(none)"
  fi
else
  echo "squeue failed: job state unknown ($(printf '%s' "$q" | head -c 200))"
fi

echo; echo "== our last jobs (sacct, 7 days)"
if a=$(sacct -u "$USER_NAME" -X -n -S now-7days -o JobID%10,JobName%24,State%12,Elapsed%12,ExitCode,End 2>&1)
then
  if [[ $a =~ [^[:space:]] ]]; then printf '%s\n' "$a" | tail -n 5; else echo "(none)"; fi
else
  echo "sacct failed ($(printf '%s' "$a" | head -c 200))"
fi

echo; echo "== partition gpu (everyone)"
if p=$(squeue -h -p gpu -o "%i %u %j %T %M %R" 2>&1); then
  if [[ $p =~ [^[:space:]] ]]; then printf '%s\n' "$p"; else echo "(empty)"; fi
else
  echo "squeue failed: partition state unknown"
fi

echo; echo "== GPUs (index, util, memory used, total)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null \
  || echo "nvidia-smi failed"
apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)
[[ $apps =~ [^[:space:]] ]] && { echo "compute processes:"; printf '%s\n' "$apps" | sed 's/^/  /'; }

echo; echo "== may a new job be submitted? (check_free.sh)"
bash tools/cluster/check_free.sh 2>&1 | sed 's/^/  /'

# ---- queue progress
LAST_JOB=""
if [ -f state/cluster/last_job ]; then
  LAST_JOB=$(kv job state/cluster/last_job)
  [ -n "$TAG" ] || TAG=$(kv tag state/cluster/last_job)
  echo; echo "== last submit: job $LAST_JOB tag $(kv tag state/cluster/last_job) at $(kv submitted state/cluster/last_job)"
fi
if [ -n "$TAG" ]; then TAGS=("$TAG")
else TAGS=(); for d in state/queue/*/; do [ -d "$d" ] && TAGS+=("$(basename "$d")"); done; fi
[ "${#TAGS[@]}" -gt 0 ] || { echo; echo "no queue state yet (state/queue/ is empty)"; }

line_hash() { printf '%s' "$1" | sha256sum | cut -c1-64; }
for t in "${TAGS[@]}"; do
  S=state/queue/$t
  echo; echo "== queue $t"
  [ -d "$S" ] || { echo "  no state for tag $t ($S missing)"; continue; }
  Q=$(head -n 1 "$S/queue_dir" 2>/dev/null)
  [ -f "$S/job.status" ] && echo "  job $(kv job "$S/job.status"): $(kv state "$S/job.status")," \
    "started $(kv started "$S/job.status")${Q:+, queue $Q}$( e=$(kv ended "$S/job.status"); [ -n "$e" ] && echo ", ended $e, exit $(kv exit "$S/job.status")")"
  for lane in gpu0 gpu1; do
    total=0 ndone=0 next=""
    if [ -n "$Q" ] && [ -f "$Q/$lane.txt" ]; then
      n=0
      while IFS= read -r line || [ -n "$line" ]; do
        n=$((n + 1)); line=${line%$'\r'}
        [ "$n" = 1 ] && line=${line#$'\xef\xbb\xbf'}   # a UTF-8 BOM, as job.sbatch strips it
        line=${line#"${line%%[![:space:]]*}"}; line=${line%"${line##*[![:space:]]}"}
        [ -z "$line" ] || [ "${line:0:1}" = "#" ] && continue
        total=$((total + 1))
        got=""; [ -f "$S/$lane.$n.done" ] && read -r got < "$S/$lane.$n.done"
        if [ -n "$got" ] && [ "$got" = "$(line_hash "$line")" ]; then ndone=$((ndone + 1))
        elif [ -z "$next" ]; then next="line $n: $line"; fi
      done < "$Q/$lane.txt"
    fi
    st=$S/$lane.status
    state=$(kv state "$st")
    msg="  $lane: $ndone/$total done (current queue file)${state:+, lane $state}"
    if [ "$state" = running ] || [ "$state" = stopped ] || [ "$state" = killed ]; then
      msg+=" at line $(kv line "$st") since $(kv line_started "$st"): $(kv cmd "$st" | head -c 160)"
    fi
    echo "$msg"
    if [ -f "$S/$lane.failed" ]; then
      echo "    FAILED: line $(kv line "$S/$lane.failed"), exit $(kv exit "$S/$lane.failed")," \
           "at $(kv time "$S/$lane.failed"): $(kv cmd "$S/$lane.failed" | head -c 160)"
      echo "    fix the cause, then submit again: the failed line runs again (logs/$t/$lane.log)"
    fi
    [ -n "$next" ] && [ "$state" != running ] && echo "    next: $(printf '%s' "$next" | head -c 160)"
  done
  for lane in gpu0 gpu1; do
    if [ -f "logs/$t/$lane.log" ]; then
      echo "  -- logs/$t/$lane.log (last $N lines)"
      tail -n "$N" "logs/$t/$lane.log" | sed 's/^/  | /'
    fi
  done
done

if [ -n "$LAST_JOB" ] && [ -f "logs/slurm-$LAST_JOB.out" ]; then
  echo; echo "== logs/slurm-$LAST_JOB.out (last $N lines)"
  tail -n "$N" "logs/slurm-$LAST_JOB.out" | sed 's/^/  | /'
fi
exit 0
