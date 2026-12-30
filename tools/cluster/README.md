# tools/cluster: one uztts Slurm job at a time

Tools for the cluster (`<gpu-node>`, 2 x A100 80GB, Slurm partition `gpu`). Interface: `docs/CONTRACTS.md` section 5. Rules: `docs/PLAN.md` section 2. Before the scripts are used on a cluster, set `UZTTS_USER` to your Slurm user name (the name `squeue -u` takes) and `UZTTS_NODE` to the name of the GPU node (written `<slurm-user>` and `<gpu-node>` here); the script defaults `clusteruser` and `gpu-node` are placeholders.

## The admin rule

The admin rule is absolute: **one job of ours at a time, and never a job of ours PENDING**. `uztts` jobs and the account's jobs of any other name count together.

- **Free only when everything is idle.** `submit.sh` submits only when `check_free.sh` says the cluster is free:
  - there is no job of `<slurm-user>` at all;
  - the `gpu` partition is empty, including other users' PENDING jobs;
  - `<gpu-node>` is up and has nothing allocated;
  - both GPUs have no compute process and use 1000 MiB or less.
- **Relaxed GPU check (D-038, opt-in).** `UZTTS_FOREIGN_GPU_OK_MIB=N` (a whole number, 1000..16384) set for `check_free.sh` / `submit.sh` relaxes only the GPU condition:
  - GPU compute processes are tolerated;
  - each GPU may use up to N MiB.

  The other three conditions stay: no job of ours, an empty `gpu` partition, and nothing allocated on the node. So the job still starts at once and is never PENDING, and any tolerated process runs outside Slurm. Use the mode only for jobs whose results do not depend on speed (checkpoint selection, evaluation). Never use it for smokes or training, whose timings set the step budgets. Without the variable the check is strict, and an invalid value counts as not free.
- **Cancel a job that does not start.** A job that is not RUNNING within 120 s is cancelled. So is one that stays PENDING with a blocking reason (`Resources`, `Priority`, ...) for two polls in a row, and one in a held or unknown state (`REQUEUE_HOLD`, `SPECIAL_EXIT`, ...) at once. Only a final Slurm state (`COMPLETED`, `FAILED`, `CANCELLED`, `TIMEOUT`, `NODE_FAIL`, `OUT_OF_MEMORY`, `PREEMPTED`, `BOOT_FAIL`, `DEADLINE`, `REVOKED`) counts as "the job is gone".
- **An interrupted submit cancels its job.** Ctrl-C or a dropped ssh session with a tty (HUP) cancels the job unless it already runs. This also holds when the signal arrives while `sbatch` itself is running: the signal is held until the job id is known.
- **A closed stdout does not stop it.** Without a tty (`ssh <host> "bash tools/cluster/submit.sh ..."`), a dropped session only closes the pipe. `submit.sh` and `stop.sh` ignore SIGPIPE, so they carry on to the end: RUNNING, or cancelled after at most 120 s. The full story is always in `state/cluster/submit.log`.
- **Backstop.** If `submit.sh` ends in any other way (an error, an untrapped signal) before it has seen the job RUNNING or gone, its EXIT trap runs `scancel --state=PENDING <id>`.
- **Cancel only what waits.** The cancel is `scancel --state=PENDING <id>` for a PENDING job, so a job that starts in the same moment is kept. A held job gets a plain `scancel <id>`. Afterwards `submit.sh` confirms that the job has gone. If it cannot confirm this, it prints a loud `WARNING ... scancel <id>`.
- **A failed sbatch.** A failed or timed-out `sbatch` may still have queued the job, so `submit.sh` looks for `uztts-<tag>` in `squeue`. If `squeue` fails too, it cancels by name (`scancel --state=PENDING -u <slurm-user> -n uztts-<tag>`), retries `squeue` for about 30 s, then exits 5 with a `WARNING`.
- **No chains.** Never use `--dependency`, chains, watchdogs or auto-resubmission. The next job is submitted by hand, after the previous one has ended.
- **Never run `sbatch tools/cluster/job.sbatch` directly.** Always go through `submit.sh`.

## Commands

Run these on the cluster, from the repository root (`$ROOT`).

| Command | What it does |
|---|---|
| `bash tools/cluster/check_free.sh` | Exits 0 if a job may be submitted now. Otherwise exits 1 and prints every reason. Any command failure counts as not free. |
| `bash tools/cluster/submit.sh <tag> <queue_dir> [--time D-HH:MM:SS] [--dry-run]` | Runs the checks, then `sbatch`, then waits up to 120 s for RUNNING. The time limit defaults to the cap, `3-23:00:00`, and must be at least 10 minutes. |
| `bash tools/cluster/status.sh [tag] [-n LINES]` | Shows our jobs (and warns about any PENDING one), recent `sacct`, the `gpu` partition, the GPUs, whether a job may be submitted, per-lane progress and log tails. It is read-only. A bad option or a missing `-n` value exits 2. |
| `nohup setsid bash tools/cluster/step_line.sh <job> <tag> <owner_lane> <line> <free_lane> >/dev/null 2>&1 &` | D-032. When one lane has finished and the other still has lines, this runs one later line of the busy lane on the idle GPU as an `srun --jobid=<job> --overlap` step of the **same** running job, so no new job and nothing PENDING. It writes the line's done-marker only after exit 0 (or earlier, as a recorded `.claim`, when the owner lane starts the line before it), so the owner lane skips it. Logs go to `logs/<tag>/step_<owner>_line<n>.log`. The job does not wait for the step, so pick the owner's last line. |
| `nohup setsid bash tools/cluster/overlap_queue.sh <job> <job_tag> <ovl_tag> <queue_file> <gpu> >/dev/null 2>&1 &` | D-032 steps for a whole queue file, e.g. `3880 train2 metrics54a queues/metrics54a/ovl.txt 1`. It runs the file's lines one after another. Each line is one `srun --jobid=<job> --overlap` step of our **running** job `uztts-<job_tag>`, on GPU `<gpu>`, sharing it with the lane that uses it. So there is no new job and nothing PENDING. The srun flags and environment are those of `step_line.sh`, with `CUDA_VISIBLE_DEVICES=<gpu>`, `UZTTS_TAG=<ovl_tag>`, `UZTTS_LANE=ovl` and step name `uztts-<ovl_tag>-step`. It refuses (exit 3) unless the job is ours and RUNNING, `<gpu>` is the `gpu=` of this job's `gpu0.status` or `gpu1.status`, the queue file is readable, and no live instance holds `state/queue/<ovl_tag>/ovl.lock`. The queue is read once at the start (sha256 logged) in the `job.sbatch` format. Done-markers are `state/queue/<ovl_tag>/ovl.<n>.done` (sha256 of the line). A failing line writes `ovl.failed` and stops, with no retry (exit 1). A job that is no longer RUNNING stops it, with no marker (exit 4). TERM sends `scancel --signal=TERM <job>.<step>`, then KILL after `UZTTS_STEP_GRACE_S` (240) s, and exits 143 with no marker. State is in `state/queue/<ovl_tag>/ovl.status`, the log in `logs/<ovl_tag>/ovl.log`. |
| `bash tools/cluster/stop.sh [timeout_s]` | Sends `scancel --signal=TERM --full` to our RUNNING `uztts-*` job(s), then waits (default 420 s) until they are gone. A PENDING, held or CONFIGURING `uztts-*` job (no line started yet) gets a plain `scancel`. Never touches a job of another name. Exits 0 when no `uztts` job is left, 1 otherwise. |

### `submit.sh` exit codes

| Code | Meaning |
|---|---|
| 0 | The job is RUNNING, or already COMPLETED. |
| 2 | Usage error: bad tag, queue dir or time, or a queue file with a BOM or not in UTF-8. |
| 3 | The cluster is not free, or another `submit.sh` holds the lock. Nothing was submitted. |
| 4 | The job did not start in time, or was held, and was cancelled. |
| 5 | `sbatch` failed and nothing is queued. If `squeue` failed too, a `WARNING` says so: check `squeue -u <slurm-user>` by hand. |
| 6 | The job reached a final state other than COMPLETED before it was seen RUNNING. |

Every action is logged with UTC timestamps to `state/cluster/submit.log`; `stop.sh` writes `stop:` lines there.

### Examples

```bash
# Smoke test: 30 minutes, see the exact sbatch command first
bash tools/cluster/submit.sh smoke queues/smoke --time 00:30:00 --dry-run
bash tools/cluster/submit.sh smoke queues/smoke --time 00:30:00

# RQ3 Matcha runs, full time limit
bash tools/cluster/submit.sh rq3 queues/rq3
bash tools/cluster/status.sh rq3
bash tools/cluster/stop.sh                 # lines checkpoint and stop
bash tools/cluster/submit.sh rq3 queues/rq3   # later: done lines are skipped, interrupted ones resume
```

## Queue format (`<queue_dir>/gpu0.txt`, `gpu1.txt`)

- **One shell command per line.**
  - A line whose first non-blank character is `#` is a comment. Blank lines are ignored.
  - CR is stripped, and the command is trimmed.
  - Line numbers are physical file lines.
- **Encoding.** Save the files as UTF-8 without a BOM. `submit.sh` refuses a file with a BOM or with bytes that are not UTF-8 (exit 2). PowerShell 5.1 `Set-Content -Encoding utf8` / `Out-File` write a BOM; use `[IO.File]::WriteAllText(path, text)` instead. The runner and `status.sh` also strip a leading BOM.
- **Lanes.** Lane `gpuK` runs its lines one after another; the two lanes run in parallel. A missing file means an empty lane.
- **How each line runs.** Each line runs as `bash -c "<line>"` from the repo root in its own process group, with stdin `/dev/null` and this environment:
  - `CUDA_VISIBLE_DEVICES`: the K-th id of the job's GPUs. The job refuses to start unless Slurm gave exactly 2.
  - `HF_HOME=<root>/.cache/hf`, `HF_HUB_OFFLINE=1`
  - `PYTHONUNBUFFERED=1`, `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`
  - `UZTTS_TAG`, `UZTTS_LANE`, `UZTTS_LINENO`, `UZTTS_JOB`
- **Done-markers.** A line that exits 0 writes `state/queue/<tag>/<lane>.<lineno>.done`, holding the sha256 of the trimmed line text. A later job skips that line only if the marker exists and matches the current text, so a changed line runs again.
  - Append new lines at the end. Inserting a line shifts the line numbers, and the lines below it run again.
- **Failure.** A failing line stops its lane, with no retry, and writes `<lane>.failed` (line, exit, time, job, cmd). The other lane goes on.
  - Fix the cause, then submit again: the failed line runs again. The old file is kept as `<lane>.failed.prev`.
- **TERM.** TERM comes from Slurm 300 s before the time limit (`--signal=B:TERM@300`) or from `stop.sh`. Then:
  1. No new line starts.
  2. Each running line's process group gets TERM once.
  3. The job waits up to 240 s (`UZTTS_TERM_GRACE_S`), then KILLs what is left.
  4. The job exits 143.

  An interrupted line never gets a done-marker, even if it exits 0, so the next job runs it again.
- **What commands must do.**
  - Resume from their own checkpoints.
  - Save quickly on TERM.
  - Tolerate a second TERM: `--full` also signals them directly.
  - Expect TERM in every process of the line, PyTorch DataLoader workers included. The runner signals the line's whole process group, and `--full` signals every process of the job. A worker killed by TERM makes the main process raise `DataLoader worker ... is killed by signal`, possibly before it has saved.
    - So in DataLoader workers, ignore TERM: use `worker_init_fn` with `signal.signal(signal.SIGTERM, signal.SIG_IGN)`.
    - Save the checkpoint in the main process.
  - Use only `CUDA_VISIBLE_DEVICES` (one GPU per lane).
- **Job exit codes.** 0 means every line is done, 1 means a lane failed, 143 means it was stopped by a signal, 2 means bad input. The last line of `logs/slurm-<jobid>.out` is `== SUMMARY ...`.

## Files

| Path | Content |
|---|---|
| `state/cluster/submit.log` | Log of every submit and stop action |
| `state/cluster/last_job` | Job id, tag, queue, time and submit time of the last RUNNING submit |
| `state/cluster/submit.lock/` | Present while a `submit.sh` runs. It is stale if its pid is dead, and is then taken over. |
| `state/queue/<tag>/<lane>.<n>.done` | Done-markers (sha256 of the line) |
| `state/queue/<tag>/<lane>.status` | `key=value`: state (starting / running / done / failed / stopped / killed), total, done, current line, cmd, start times |
| `state/queue/<tag>/<lane>.history` | Tab-separated start / end / skip / stopped events with exit code and duration |
| `state/queue/<tag>/<lane>.failed` | The failed line |
| `state/queue/<tag>/job.status` | Job id, result, start and end, the summaries of both lanes |
| `state/queue/<tag>/queue_dir` | Absolute path of the queue |
| `logs/<tag>/<lane>.log` | Output of every line of the lane, with `==` header and footer lines |
| `logs/slurm-<jobid>.out` | Runner log and summary |

## Resources (copied from `tools/cluster/run.sbatch` of the authors' CTC ASR code base)

`-p gpu --gres=gpu:2 --cpus-per-task=48 --mem=160G --no-requeue --signal=B:TERM@300 --time<=3-23:00:00 -o logs/slurm-%j.out`.

These are passed on the `sbatch` command line by `submit.sh`. The `#SBATCH` lines in `job.sbatch` repeat them, and a test keeps the two equal.

## Tests

`.venv/Scripts/python.exe -m pytest tests/test_cluster_tools.py -q` runs the scripts in a temporary repo. Stub `squeue`, `sbatch`, `scancel`, `sacct`, `scontrol` and `nvidia-smi` executables come first on PATH. The tests use Git Bash on Windows and bash on Linux.

The tests are safe on the cluster too:
- `srun`, `salloc`, `sinfo`, `sbcast`, `sattach` and `strigger` are stubbed as guards that fail.
- The SIGPIPE tests pipe a script's stdout into a reader that goes away, and check that the scancel still happens.
- `test_stubs_shadow_the_real_tools` checks that every one of these names resolves into the stub directory, so no test can reach real Slurm.
- `SLURM_*`, `UZTTS_*` and `CUDA_VISIBLE_DEVICES` are removed from the test environment.

The test-only environment knobs are:
- `UZTTS_SUBMIT_WAIT_S`, `UZTTS_SUBMIT_POLL_S`
- `UZTTS_TERM_GRACE_S`, `UZTTS_POLL_S`
- `UZTTS_STOP_WAIT_S`, `UZTTS_STOP_POLL_S`

`UZTTS_USER` and `UZTTS_NODE` are not test-only: they name the Slurm user and the GPU node, and both must be set before the scripts are used on a cluster (see the top of this file).
