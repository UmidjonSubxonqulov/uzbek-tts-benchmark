#!/bin/bash
# check_free.sh: may ONE uztts job be submitted right now? (docs/CONTRACTS.md section 5, docs/PLAN.md section 2)
#   bash tools/cluster/check_free.sh          exit 0 = free, 1 = not free (every reason is printed)
#
# Admin rule (re-confirmed on 2026-11-24): one job of ours at a time and NEVER a job of
# ours PENDING, not even briefly. A job may therefore only be submitted when it can start at once:
#   (a) `squeue -u <slurm-user> -h` prints nothing: no job of ours at all (uztts and any other job name count together, any state);
#   (b) `squeue -p gpu -h` prints nothing: nobody's job in partition gpu, PENDING ones included;
#   (c) nvidia-smi lists no compute process and every GPU (at least 2) uses <= 1000 MiB;
#   (d) the gpu node is up and has 2 GPUs, 48 CPUs and 160G unallocated (lesson from the authors' CTC ASR code base:
#       after an unplanned reboot the node stays DOWN, ReturnToService=1, and a job sent then would wait in the queue).
# Any command failure counts as NOT free: an squeue error is never taken for "no job".
#
# D-038 opt-in (unset = strict, as above): UZTTS_FOREIGN_GPU_OK_MIB=N (1000..16384) relaxes (c) only, for jobs whose
# results do not depend on speed (checkpoint selection, evaluation). GPU compute processes are then tolerated and each
# GPU may use up to N MiB. (a), (b) and (d) are unchanged, so the job still starts at once and is never PENDING; with
# an empty partition and no GPU allocated on the node, any such process runs outside Slurm (another user's).
#
# Provenance: node_capacity() below is copied verbatim from tools/cluster/submit.sh of the authors' CTC ASR code base
# (sha256 93ad6614084170baca67c553a26ee038eef94fe99e363113b61121bf79151871), as is the node-state regex and the
# 48 CPU / 160G need (= its run.sbatch, sha256 19adb4f64d128efcb8657f4e5b7e7c7bd67826261706a9c36e239d91d5b57d70).
# The rest is new.
set -u
USER_NAME=${UZTTS_USER:-clusteruser}
PARTITION=gpu
NODE=${UZTTS_NODE:-gpu-node}
NEED_GPUS=2
NEED_CPUS=48                 # = job.sbatch / submit.sh --cpus-per-task
NEED_MEM_MB=163840           # = job.sbatch / submit.sh --mem=160G
GPU_MEM_MAX_MIB=1000

TMP=$(mktemp -d 2>/dev/null) || { echo "NOT FREE: mktemp failed"; exit 1; }
trap 'rm -rf "$TMP"' EXIT
REASONS=()
NOTES=()
busy() { REASONS+=("$*"); }
FOREIGN_OK=${UZTTS_FOREIGN_GPU_OK_MIB:-}
if [ -n "$FOREIGN_OK" ]; then
  if [[ $FOREIGN_OK =~ ^[0-9]+$ ]] && [ "$FOREIGN_OK" -ge 1000 ] && [ "$FOREIGN_OK" -le 16384 ]; then
    GPU_MEM_MAX_MIB=$FOREIGN_OK
  else
    busy "UZTTS_FOREIGN_GPU_OK_MIB='$FOREIGN_OK' is not a whole number in 1000..16384 (D-038)"
    FOREIGN_OK=""
  fi
fi
# run CMD...: stdout -> OUT, exit code -> RC, first 300 characters of stderr (one line) -> ERR
run() {
  OUT=$("$@" 2>"$TMP/err"); RC=$?
  ERR=""
  if [ -s "$TMP/err" ]; then IFS= read -r -d '' ERR < "$TMP/err"; ERR=${ERR//$'\n'/ }; ERR=${ERR:0:300}; fi
}
has_text() { [[ $1 =~ [^[:space:]] ]]; }
first_lines() { printf '%s\n' "$1" | grep -v '^[[:space:]]*$' | head -n 5 | sed 's/^/    /'; }

# (a) no job of ours (any name, any state)
run squeue -u "$USER_NAME" -h
if [ "$RC" -ne 0 ]; then
  busy "squeue -u $USER_NAME failed (exit $RC): job state unknown. $ERR"
elif has_text "$OUT"; then
  busy "a job of $USER_NAME exists (one job at a time):"$'\n'"$(first_lines "$OUT")"
fi

# (b) nothing at all in partition gpu (anyone's job, PENDING included)
run squeue -p "$PARTITION" -h
if [ "$RC" -ne 0 ]; then
  busy "squeue -p $PARTITION failed (exit $RC): partition state unknown. $ERR"
elif has_text "$OUT"; then
  busy "partition $PARTITION is not empty (ours would wait behind it):"$'\n'"$(first_lines "$OUT")"
fi

# (c) GPUs: no compute process, at least 2 GPUs, each <= 1000 MiB used
run nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
APPS=""
while IFS= read -r l; do
  [[ $l =~ [^[:space:]] ]] || continue
  [[ ${l,,} == *"no running processes found"* ]] && continue
  APPS+="$l"$'\n'
done <<< "$OUT"
if [ "$RC" -ne 0 ]; then
  busy "nvidia-smi --query-compute-apps failed (exit $RC). $ERR"
elif has_text "$APPS"; then
  if [ -n "$FOREIGN_OK" ]; then
    NOTES+=("foreign GPU compute process(es) tolerated (D-038, UZTTS_FOREIGN_GPU_OK_MIB=$FOREIGN_OK):"$'\n'"$(first_lines "$APPS")")
  else
    busy "a GPU compute process is running (not necessarily Slurm's):"$'\n'"$(first_lines "$APPS")"
  fi
fi
run nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits
GPU_SUMMARY=""
if [ "$RC" -ne 0 ]; then
  busy "nvidia-smi --query-gpu failed (exit $RC). $ERR"
else
  n=0
  while IFS=, read -r idx mem rest; do
    idx=${idx//[[:space:]]/}; mem=${mem//[[:space:]]/}
    [ -z "$idx$mem" ] && continue
    n=$((n + 1))
    if ! [[ $mem =~ ^[0-9]+$ ]]; then
      busy "GPU $idx: memory.used is '$mem', not a number"
    elif [ "$mem" -gt "$GPU_MEM_MAX_MIB" ]; then
      busy "GPU $idx uses $mem MiB (> $GPU_MEM_MAX_MIB MiB)"
    fi
    GPU_SUMMARY+="${GPU_SUMMARY:+, }$idx: $mem MiB"
  done <<< "$OUT"
  [ "$n" -ge "$NEED_GPUS" ] || busy "nvidia-smi lists $n GPU(s), $NEED_GPUS needed"
fi

# (d) the node can start a 2-GPU / 48-CPU / 160G job at once
# Free capacity of the node from one `scontrol show node -o` line: "<gpus allocated> <cpus free> <mem free MB>
# <state>". AllocTRES=cpu=48,mem=160G,gres/gpu=2[,gres/gpu:a100=2] is empty when idle: the largest gres/gpu count.
node_capacity() {
  awk '{ for (i = 1; i <= NF; i++) {
           split($i, kv, "="); k = kv[1]; v = substr($i, length(k) + 2)
           if (k == "AllocTRES") { n = split(v, t, ",")
             for (j = 1; j <= n; j++) if (t[j] ~ /^gres\/gpu(:[^=]*)?=[0-9]+$/) { split(t[j], g, "="); if (g[2] + 0 > m) m = g[2] + 0 } }
           else if (k == "CPUAlloc") ca = v + 0; else if (k == "CPUEfctv") ce = v + 0; else if (k == "CPUTot") ct = v + 0
           else if (k == "RealMemory") rm = v + 0; else if (k == "AllocMem") am = v + 0; else if (k == "State") st = v } }
         END { if (!ce) ce = ct; print m + 0, ce - ca, rm - am, (st == "" ? "?" : st) }'
}
run scontrol show node "$NODE" -o
NODE_SUMMARY=""
if [ "$RC" -ne 0 ] || ! has_text "$OUT"; then
  busy "scontrol show node $NODE failed (exit $RC): node state unknown. $ERR"
else
  read -r gpus cpus mem state < <(node_capacity <<< "${OUT%%$'\n'*}")   # the first line only
  if [[ $state =~ DOWN|DRAIN|FAIL|NOT_RESPONDING|MAINT|RESERVED|REBOOT|POWER|\? ]]; then
    busy "node $NODE is not ready (State=$state); admin: scontrol update nodename=$NODE state=resume"
  fi
  if ! [[ $gpus =~ ^[0-9]+$ && $cpus =~ ^-?[0-9]+$ && $mem =~ ^-?[0-9]+$ ]]; then
    busy "could not parse scontrol output for $NODE"
  elif [ "$gpus" -gt 0 ] || [ "$cpus" -lt "$NEED_CPUS" ] || [ "$mem" -lt "$NEED_MEM_MB" ]; then
    busy "node $NODE has $gpus GPU(s) allocated, $cpus CPUs and $mem MB unallocated" \
         "(need 0 allocated, $NEED_CPUS CPUs, $NEED_MEM_MB MB)"
  fi
  NODE_SUMMARY="$NODE $state, $cpus CPUs and $mem MB unallocated"
fi

if [ "${#REASONS[@]}" -gt 0 ]; then
  for r in "${REASONS[@]}"; do echo "NOT FREE: $r"; done
  exit 1
fi
for n in ${NOTES[@]+"${NOTES[@]}"}; do echo "NOTE: $n"; done
if [ -n "$FOREIGN_OK" ]; then
  echo "FREE (D-038 relaxed): no job of $USER_NAME, partition $PARTITION empty, $NODE_SUMMARY," \
       "GPUs <= $FOREIGN_OK MiB used ($GPU_SUMMARY)"
else
  echo "FREE: no job of $USER_NAME, partition $PARTITION empty, $NODE_SUMMARY, GPUs idle ($GPU_SUMMARY)"
fi
exit 0
