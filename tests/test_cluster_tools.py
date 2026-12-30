"""Tests for tools/cluster/ (docs/CONTRACTS.md section 5) in a stubbed Slurm environment.

The scripts are copied into a temporary repo root and driven through bash ("C:/Program Files/Git/bin/bash.exe"
on Windows, bash on Linux). Stub squeue / sbatch / scancel / sacct / scontrol / nvidia-smi executables sit first
on PATH; they read their answers from small files in the stub directory and append every call to calls.log.
No network, no GPU, no real Slurm.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import time

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
SRC = REPO / "tools" / "cluster"
SCRIPTS = ("submit.sh", "check_free.sh", "job.sbatch", "status.sh", "stop.sh")


def _find_bash() -> str | None:
    if os.name == "nt":
        p = pathlib.Path("C:/Program Files/Git/bin/bash.exe")
        return str(p) if p.exists() else None
    return shutil.which("bash")


BASH = _find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="bash not found")

TS_RE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ ")

# ----------------------------------------------------------------------------------------------- stubs
STUBS = {
    "squeue": r"""#!/bin/bash
D=${0%/*}
echo "squeue $*" >> "$D/calls.log"
job="" mode=""
while [ $# -gt 0 ]; do
  case $1 in
    -j) job=$2; shift ;;
    -u) mode=user; shift ;;
    -p) mode=part; shift ;;
    -n|-o|-t) shift ;;
  esac
  shift
done
if [ -n "$job" ]; then
  [ -f "$D/squeue_j.rc" ] && { read -r rc < "$D/squeue_j.rc"; exit "$rc"; }
  f="$D/job_$job.state"
  if [ -f "$D/job_$job.after" ]; then          # "N STATE": the job shows STATE from the N-th poll on
    read -r k nst < "$D/job_$job.after"
    c=0; [ -f "$D/job_$job.polls" ] && read -r c < "$D/job_$job.polls"
    c=$((c + 1)); echo "$c" > "$D/job_$job.polls"
    if [ "$c" -ge "$k" ]; then echo "$nst" > "$f"; rm -f "$D/job_$job.after"; fi
  fi
  [ -f "$f" ] && { read -r st < "$f"; echo "$st"; }
  exit 0
fi
if [ -f "$D/squeue_gate" ]; then   # answer only once the file named in squeue_gate exists (at most ~10 s)
  read -r g < "$D/squeue_gate"; i=0
  while [ ! -e "$g" ] && [ "$i" -lt 200 ]; do sleep 0.05; i=$((i + 1)); done
fi
if [ -f "$D/squeue_$mode.rc" ]; then echo "squeue: error: stub failure" >&2; read -r rc < "$D/squeue_$mode.rc"; exit "$rc"; fi
[ -f "$D/squeue_$mode.out" ] && cat "$D/squeue_$mode.out"
exit 0
""",
    "sbatch": r"""#!/bin/bash
D=${0%/*}
echo "sbatch $*" >> "$D/calls.log"
printf '%s\n' "$@" > "$D/sbatch_args.txt"
id=1001; [ -f "$D/next_job_id" ] && read -r id < "$D/next_job_id"
if [ -f "$D/sbatch.rc" ]; then
  if [ -f "$D/sbatch_queues_on_fail" ]; then echo "$id" > "$D/squeue_user.out"; echo PENDING > "$D/job_$id.state"; fi
  [ -f "$D/sbatch_breaks_squeue" ] && echo 1 > "$D/squeue_user.rc"   # from now on squeue -u fails
  echo "sbatch: error: stub failure" >&2; read -r rc < "$D/sbatch.rc"; exit "$rc"
fi
[ -f "$D/sbatch_sleep" ] && { read -r s < "$D/sbatch_sleep"; sleep "$s"; }   # a slow sbatch
st=RUNNING; [ -f "$D/sbatch_state" ] && read -r st < "$D/sbatch_state"
echo "$st" > "$D/job_$id.state"
echo "$id"
""",
    "scancel": r"""#!/bin/bash
D=${0%/*}
echo "scancel $*" >> "$D/calls.log"
only="" sig="" name="" ids=()
while [ $# -gt 0 ]; do
  case $1 in
    --state=*) only=${1#--state=} ;;
    --signal=*) sig=1 ;;
    -u) shift ;;
    -n) name=$2; shift ;;
    -*) ;;
    *) ids+=("$1") ;;
  esac
  shift
done
if [ -n "$name" ] && [ "${#ids[@]}" -eq 0 ]; then   # by name: every stub job counts as ours with that name
  for f in "$D"/job_*.state; do [ -f "$f" ] && { f=${f##*/job_}; ids+=("${f%.state}"); }; done
fi
for id in "${ids[@]}"; do
  f="$D/job_$id.state"
  if [ -f "$f" ] && [ -z "$sig" ]; then
    read -r cur < "$f"
    if [ -z "$only" ] || [ "${cur%%|*}" = "$only" ]; then echo CANCELLED > "$f"; fi
  fi
  if [ -f "$D/squeue_user.out" ] && [ ! -f "$D/scancel_keeps_job" ]; then   # the job leaves the queue
    grep -v -E "^$id( |$)" "$D/squeue_user.out" > "$D/squeue_user.tmp"; mv -f "$D/squeue_user.tmp" "$D/squeue_user.out"
  fi
done
exit 0
""",
    "sacct": r"""#!/bin/bash
D=${0%/*}
echo "sacct $*" >> "$D/calls.log"
[ -f "$D/sacct.out" ] && cat "$D/sacct.out"
exit 0
""",
    "scontrol": r"""#!/bin/bash
D=${0%/*}
echo "scontrol $*" >> "$D/calls.log"
[ -f "$D/scontrol.rc" ] && { echo "scontrol: error: stub failure" >&2; read -r rc < "$D/scontrol.rc"; exit "$rc"; }
cat "$D/scontrol.out"
""",
    "nvidia-smi": r"""#!/bin/bash
D=${0%/*}
echo "nvidia-smi $*" >> "$D/calls.log"
case "$*" in
  *--query-compute-apps*) f=apps ;;
  *memory.used*--format=csv,noheader,nounits*) f=gpu ;;
  *) f=full ;;
esac
[ -f "$D/nvsmi_$f.rc" ] && { echo "nvidia-smi: stub failure" >&2; read -r rc < "$D/nvsmi_$f.rc"; exit "$rc"; }
[ -f "$D/nvsmi_$f.out" ] && cat "$D/nvsmi_$f.out"
exit 0
""",
}
# Slurm commands the scripts never call: stubbed anyway, so that a test run on the cluster itself can never reach
# the real ones (test_stubs_shadow_the_real_tools checks that every name resolves into the stub directory).
GUARD = r"""#!/bin/bash
echo "${0##*/} $* (GUARD: must never be called)" >> "${0%/*}/calls.log"
echo "stub guard: ${0##*/} must never be called by the cluster tools" >&2
exit 99
"""
for _name in ("srun", "salloc", "sinfo", "sbcast", "sattach", "strigger"):
    STUBS[_name] = GUARD

NODE_IDLE = (
    "NodeName=gpu-node Arch=x86_64 CoresPerSocket=24 CPUAlloc=0 CPUEfctv=96 CPUTot=96 CPULoad=2.10 "
    "Gres=gpu:a100:2 RealMemory=257000 AllocMem=0 FreeMem=120000 State=IDLE Partitions=gpu "
    "CfgTRES=cpu=96,mem=257000M,billing=96,gres/gpu=2 AllocTRES="
)
DEFAULTS = {
    "scontrol.out": NODE_IDLE + "\n",
    "nvsmi_gpu.out": "0, 3\n1, 5\n",
    "nvsmi_full.out": "0, 0 %, 3 MiB, 81920 MiB\n1, 0 %, 5 MiB, 81920 MiB\n",
}


def write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))  # LF only, as bash needs


def bash_path(p: pathlib.Path) -> str:
    """The path as the bash under test spells it (/c/Users/... on Git Bash)."""
    s = str(pathlib.Path(p).resolve())
    if os.name != "nt":
        return s
    s = s.replace("\\", "/")
    if len(s) > 1 and s[1] == ":":
        s = "/" + s[0].lower() + s[2:]
    return s


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Cluster:
    """A temporary repo root with the cluster scripts plus a stub directory that plays Slurm and nvidia-smi."""

    def __init__(self, tmp: pathlib.Path):
        self.root = tmp / "repo"
        for s in SCRIPTS:
            dst = self.root / "tools" / "cluster" / s
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SRC / s, dst)
        self.stub = tmp / "stub"
        for name, body in STUBS.items():
            write(self.stub / name, body)
            os.chmod(self.stub / name, 0o755)
        for name, body in DEFAULTS.items():
            write(self.stub / name, body)

    # stub answers
    def set(self, name: str, text: str) -> None:
        write(self.stub / name, text)

    def unset(self, name: str) -> None:
        (self.stub / name).unlink(missing_ok=True)

    def calls(self) -> list[str]:
        f = self.stub / "calls.log"
        return f.read_text(encoding="utf-8").splitlines() if f.exists() else []

    def env(self, **extra: str) -> dict[str, str]:
        e = {k: v for k, v in os.environ.items()
             if not k.startswith(("UZTTS_", "SLURM_")) and k != "CUDA_VISIBLE_DEVICES"}
        e["PATH"] = str(self.stub) + os.pathsep + e.get("PATH", "")
        e.update(extra)
        return e

    def script(self, name: str) -> str:
        return bash_path(self.root / "tools" / "cluster" / name)

    def run(self, name: str, *args: str, timeout: float = 60, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run([BASH, self.script(name), *args], cwd=self.root, env=self.env(**env),
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout)

    # queues and the runner
    def queue(self, name: str, gpu0: list[str] | str | None = None, gpu1: list[str] | str | None = None):
        q = self.root / "queues" / name
        q.mkdir(parents=True, exist_ok=True)
        for lane, lines in (("gpu0", gpu0), ("gpu1", gpu1)):
            if lines is None:
                (q / f"{lane}.txt").unlink(missing_ok=True)
            else:
                write(q / f"{lane}.txt", lines if isinstance(lines, str) else "".join(x + "\n" for x in lines))
        return q

    def job_env(self, tag: str, q: pathlib.Path, cvd: str | None = "0,1", **extra: str) -> dict[str, str]:
        env = {"SLURM_JOB_ID": "4242", "SLURM_SUBMIT_DIR": bash_path(self.root), "UZTTS_TAG": tag,
               "UZTTS_QUEUE": bash_path(q), "UZTTS_POLL_S": "0.2"}
        if cvd is not None:
            env["CUDA_VISIBLE_DEVICES"] = cvd
        env.update(extra)
        return env

    def run_job(self, tag: str, q: pathlib.Path, **kw: str) -> subprocess.CompletedProcess:
        cvd = kw.pop("cvd", "0,1")
        return self.run("job.sbatch", **self.job_env(tag, q, cvd=cvd, **kw))

    def start(self, name: str, *args: str, **env: str):
        """Start a script in the background; returns (Popen, bash pid, stdout+stderr file)."""
        pidfile = self.root / f"bg_{name}.pid"
        out = self.root / f"bg_{name}.out"
        pidfile.unlink(missing_ok=True)
        fh = open(out, "wb")
        p = subprocess.Popen([BASH, "-c", 'echo $$ > "$0"; exec bash "$@"', bash_path(pidfile),
                              self.script(name), *args], cwd=self.root,
                             env=self.env(**env), stdout=fh, stderr=subprocess.STDOUT)
        fh.close()
        pid = wait_for(lambda: pidfile.exists() and pidfile.read_text().strip(), what=f"{name} pid")
        return p, pid, out

    def start_job(self, tag: str, q: pathlib.Path, **kw: str):
        """Start the runner in the background; returns (Popen, bash pid, stdout file)."""
        return self.start("job.sbatch", **self.job_env(tag, q, **kw))

    def signal(self, pid: str, sig: str = "TERM") -> None:
        subprocess.run([BASH, "-c", f"kill -{sig} {pid}"], check=True, timeout=20)


def wait_for(cond, timeout: float = 20.0, what: str = "condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = cond()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture()
def cl(tmp_path: pathlib.Path) -> Cluster:
    return Cluster(tmp_path)


# ------------------------------------------------------------------------------------------ safety
def test_stubs_shadow_the_real_tools(cl: Cluster):
    """Every Slurm / nvidia-smi name resolves into the stub dir, so no test can reach a real cluster tool."""
    names = sorted(STUBS)
    probe = ('d=$1; shift; for n in "$@"; do p=$(command -v "$n"); '
             'if [ -n "$p" ] && [ "${p%/*}" -ef "$d" ]; then echo "OK $n"; else echo "BAD $n ${p:-missing}"; fi; done')
    r = subprocess.run([BASH, "-c", probe, "x", bash_path(cl.stub), *names],
                       env=cl.env(), capture_output=True, text=True, timeout=30)
    assert r.stdout.split("\n")[:-1] == [f"OK {n}" for n in names], r.stdout + r.stderr


# ------------------------------------------------------------------------------------------ check_free.sh
def test_check_free_when_everything_is_idle(cl: Cluster):
    cl.set("nvsmi_apps.out", "No running processes found\n")
    r = cl.run("check_free.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith("FREE:")
    calls = cl.calls()  # the stubs, not real tools, answered
    assert "squeue -u clusteruser -h" in calls
    assert "squeue -p gpu -h" in calls
    assert any(c.startswith("nvidia-smi --query-compute-apps") for c in calls)
    assert any(c.startswith("scontrol show node gpu-node") for c in calls)


NOT_FREE = {
    "other_users_pending_job_in_gpu": ({"squeue_part.out": "2001 gpu md_run alice PD 0:00 1 (Resources)\n"},
                                       "partition gpu is not empty"),
    "other_users_running_job_in_gpu": ({"squeue_part.out": "2002 gpu md_run alice R 5:00 1 gpu-node\n"},
                                       "partition gpu is not empty"),
    "our_job_exists": ({"squeue_user.out": "1500 cpu otherjob clusteruser R 1:00 1 cpu-node01\n"}, "a job of clusteruser"),
    "our_pending_job": ({"squeue_user.out": "1501 gpu uztts-x clusteruser PD 0:00 1 (Priority)\n"}, "a job of clusteruser"),
    "gpu_compute_process": ({"nvsmi_apps.out": "GPU-1234, 777, otherapp, 30000 MiB\n"}, "compute process"),
    "gpu_memory_used": ({"nvsmi_gpu.out": "0, 3\n1, 1001\n"}, "GPU 1 uses 1001 MiB"),
    "only_one_gpu": ({"nvsmi_gpu.out": "0, 3\n"}, "1 GPU(s), 2 needed"),
    "squeue_user_fails": ({"squeue_user.rc": "1"}, "squeue -u clusteruser failed"),
    "squeue_partition_fails": ({"squeue_part.rc": "1"}, "squeue -p gpu failed"),
    "nvidia_smi_fails": ({"nvsmi_gpu.rc": "9"}, "nvidia-smi --query-gpu failed"),
    "nvidia_smi_apps_fails": ({"nvsmi_apps.rc": "9"}, "nvidia-smi --query-compute-apps failed"),
    "scontrol_fails": ({"scontrol.rc": "1"}, "scontrol show node gpu-node failed"),
    "node_down": ({"scontrol.out": NODE_IDLE.replace("State=IDLE", "State=DOWN+NOT_RESPONDING")}, "not ready"),
    "node_cpus_taken": ({"scontrol.out": NODE_IDLE.replace("CPUAlloc=0", "CPUAlloc=60")}, "36 CPUs"),
    "node_gpu_allocated": ({"scontrol.out": NODE_IDLE.replace("AllocTRES=", "AllocTRES=cpu=8,gres/gpu=1")},
                           "1 GPU(s) allocated"),
}


@pytest.mark.parametrize("case", sorted(NOT_FREE))
def test_check_free_refuses(cl: Cluster, case: str):
    files, reason = NOT_FREE[case]
    for name, text in files.items():
        cl.set(name, text)
    r = cl.run("check_free.sh")
    assert r.returncode == 1, r.stdout
    assert "NOT FREE:" in r.stdout and reason in r.stdout, r.stdout
    assert "FREE: no job" not in r.stdout


# D-038: UZTTS_FOREIGN_GPU_OK_MIB relaxes only the GPU check (c); the Slurm checks (a), (b), (d) stay strict.
FOREIGN_APPS = "GPU-aaaa, 1111, otherapp, 476 MiB\nGPU-aaaa, 2222, /bin/python3.11, 852 MiB\nGPU-bbbb, 3333, otherapp, 476 MiB\n"


def test_check_free_relaxed_tolerates_foreign_gpu_processes(cl: Cluster):
    cl.set("nvsmi_apps.out", FOREIGN_APPS)
    cl.set("nvsmi_gpu.out", "0, 1339\n1, 483\n")
    strict = cl.run("check_free.sh")
    assert strict.returncode == 1 and "compute process" in strict.stdout and "GPU 0 uses 1339 MiB" in strict.stdout
    r = cl.run("check_free.sh", UZTTS_FOREIGN_GPU_OK_MIB="8192")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "NOT FREE" not in r.stdout
    assert "NOTE: foreign GPU compute process(es) tolerated (D-038" in r.stdout and "otherapp" in r.stdout
    assert r.stdout.splitlines()[-1].startswith("FREE (D-038 relaxed):") and "<= 8192 MiB" in r.stdout


RELAXED_STILL_REFUSES = {
    "partition_not_empty": ({"squeue_part.out": "2003 gpu md_run alice R 6:00 1 gpu-node\n"},
                            "partition gpu is not empty"),
    "our_job_exists": ({"squeue_user.out": "1501 gpu uztts-x clusteruser R 0:10 1 gpu-node\n"}, "a job of clusteruser"),
    "node_gpu_allocated": ({"scontrol.out": NODE_IDLE.replace("AllocTRES=", "AllocTRES=cpu=16,gres/gpu=1")},
                           "1 GPU(s) allocated"),
    "gpu_memory_over_limit": ({"nvsmi_gpu.out": "0, 9000\n1, 483\n"}, "GPU 0 uses 9000 MiB (> 8192 MiB)"),
    "apps_query_fails": ({"nvsmi_apps.rc": "9"}, "nvidia-smi --query-compute-apps failed"),
}


@pytest.mark.parametrize("case", sorted(RELAXED_STILL_REFUSES))
def test_check_free_relaxed_keeps_the_other_checks(cl: Cluster, case: str):
    cl.set("nvsmi_apps.out", FOREIGN_APPS)
    cl.set("nvsmi_gpu.out", "0, 1339\n1, 483\n")
    files, reason = RELAXED_STILL_REFUSES[case]
    for name, text in files.items():
        cl.set(name, text)
    r = cl.run("check_free.sh", UZTTS_FOREIGN_GPU_OK_MIB="8192")
    assert r.returncode == 1, r.stdout
    assert reason in r.stdout, r.stdout
    assert not any(l.startswith("FREE") for l in r.stdout.splitlines()), r.stdout


@pytest.mark.parametrize("value", ["abc", "999", "16385", "-5", "8192MiB"])
def test_check_free_relaxed_rejects_bad_values(cl: Cluster, value: str):
    cl.set("nvsmi_apps.out", "No running processes found\n")
    r = cl.run("check_free.sh", UZTTS_FOREIGN_GPU_OK_MIB=value)
    assert r.returncode == 1 and "UZTTS_FOREIGN_GPU_OK_MIB" in r.stdout, r.stdout


def test_submit_logs_the_relaxed_mode(cl: Cluster):
    cl.set("nvsmi_apps.out", FOREIGN_APPS)
    cl.set("nvsmi_gpu.out", "0, 1339\n1, 483\n")
    cl.queue("q", gpu0=["echo a"])
    r = cl.run("submit.sh", "sel", "queues/q", "--time", "0-01:00:00", "--dry-run", UZTTS_FOREIGN_GPU_OK_MIB="8192")
    assert r.returncode == 0, r.stdout + r.stderr
    log = "\n".join(submit_log(cl))
    assert "FREE (D-038 relaxed)" in log and "tolerated (D-038" in log
    r = cl.run("submit.sh", "sel", "queues/q", "--time", "0-01:00:00", "--dry-run")   # strict without the variable
    assert r.returncode == 3, r.stdout + r.stderr


# ---------------------------------------------------------------------------------------------- submit.sh
def submit_log(cl: Cluster) -> list[str]:
    return (cl.root / "state" / "cluster" / "submit.log").read_text(encoding="utf-8").splitlines()


def test_submit_runs_sbatch_with_the_required_options(cl: Cluster):
    cl.queue("q", gpu0=["echo a"], gpu1=["# only a comment"])
    r = cl.run("submit.sh", "rq3a", "queues/q", "--time", "1-00:00:00", UZTTS_SUBMIT_POLL_S="0.2")
    assert r.returncode == 0, r.stdout + r.stderr
    args = (cl.stub / "sbatch_args.txt").read_text(encoding="utf-8").splitlines()
    for a in ("--parsable", "--gres=gpu:2", "--cpus-per-task=48", "--mem=160G", "--no-requeue",
              "--signal=B:TERM@300", "--time=1-00:00:00", "logs/slurm-%j.out"):
        assert a in args, (a, args)
    assert args[args.index("-p") + 1] == "gpu"
    assert args[args.index("-J") + 1] == "uztts-rq3a"
    assert args[args.index("-o") + 1] == "logs/slurm-%j.out"
    export = [a for a in args if a.startswith("--export=")]
    assert len(export) == 1
    assert export[0].startswith("--export=ALL,UZTTS_TAG=rq3a,UZTTS_QUEUE=")
    assert export[0].split("UZTTS_QUEUE=")[1].split(",")[0].endswith("/queues/q")
    assert args[-1] == "tools/cluster/job.sbatch"
    assert not any("dependency" in a or a == "-d" for a in args)
    calls = cl.calls()
    i_sbatch = next(i for i, c in enumerate(calls) if c.startswith("sbatch"))
    assert calls.index("squeue -u clusteruser -h") < i_sbatch and calls.index("squeue -p gpu -h") < i_sbatch
    assert any(c.startswith("squeue -h -j 1001") for c in calls[i_sbatch:])
    assert not any(c.startswith("scancel") for c in calls)
    log = submit_log(cl)
    assert log and all(TS_RE.match(line) for line in log)
    assert any("RUNNING" in line for line in log)
    last = (cl.root / "state" / "cluster" / "last_job").read_text(encoding="utf-8")
    assert "job=1001" in last and "tag=rq3a" in last
    assert (cl.root / "logs").is_dir()


def test_submit_default_time_is_the_cap(cl: Cluster):
    cl.queue("q", gpu0=["echo a"])
    r = cl.run("submit.sh", "t", "queues/q", UZTTS_SUBMIT_POLL_S="0.2")
    assert r.returncode == 0, r.stdout
    assert "--time=3-23:00:00" in (cl.stub / "sbatch_args.txt").read_text(encoding="utf-8").splitlines()


# one case per kind of check (partition, GPU, command failure); test_check_free_refuses covers every reason
@pytest.mark.parametrize("case", ["other_users_pending_job_in_gpu", "gpu_compute_process", "squeue_user_fails"])
def test_submit_refuses_when_not_free(cl: Cluster, case: str):
    files, reason = NOT_FREE[case]
    cl.queue("q", gpu0=["echo a"])
    for name, text in files.items():
        cl.set(name, text)
    r = cl.run("submit.sh", "t", "queues/q")
    assert r.returncode == 3, r.stdout
    assert not any(c.startswith(("sbatch", "scancel")) for c in cl.calls())
    log = submit_log(cl)
    assert all(TS_RE.match(line) for line in log)
    assert any("refused: cluster not free" in line for line in log)
    assert any(reason in line for line in log), log  # the reason is logged, not only printed


def test_submit_cancels_a_job_that_stays_pending(cl: Cluster):
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch_state", "PENDING\n")
    r = cl.run("submit.sh", "t", "queues/q", UZTTS_SUBMIT_WAIT_S="1", UZTTS_SUBMIT_POLL_S="0.2")
    assert r.returncode == 4, r.stdout
    assert "scancel --state=PENDING 1001" in cl.calls()
    assert (cl.stub / "job_1001.state").read_text().strip() == "CANCELLED"
    log = "\n".join(submit_log(cl))
    assert "not RUNNING after 1 s" in log and "cancelled" in log
    assert not (cl.root / "state" / "cluster" / "last_job").exists()


def test_submit_cancels_at_once_when_slurm_gives_a_blocking_reason(cl: Cluster):
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch_state", "PENDING|Priority\n")  # squeue -o "%T|%r"
    t0 = time.monotonic()
    r = cl.run("submit.sh", "t", "queues/q", UZTTS_SUBMIT_WAIT_S="60", UZTTS_SUBMIT_POLL_S="0.2")
    assert r.returncode == 4, r.stdout
    assert time.monotonic() - t0 < 30  # did not sit out the 60 s wait
    assert (cl.stub / "job_1001.state").read_text().strip() == "CANCELLED"
    assert "scancel --state=PENDING 1001" in cl.calls()
    assert "PENDING (Priority)" in "\n".join(submit_log(cl))


@pytest.mark.parametrize("when", ["during_sbatch", "while_waiting"])
def test_submit_interrupted_cancels_its_pending_job(cl: Cluster, when: str):
    """A signal to submit.sh (Ctrl-C, ssh HUP) never leaves a PENDING job behind, even one sent while sbatch runs."""
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch_state", "PENDING|None\n")  # would wait the full (60 s) window
    if when == "during_sbatch":
        cl.set("sbatch_sleep", "1\n")
    p, pid, out = cl.start("submit.sh", "t", "queues/q", UZTTS_SUBMIT_WAIT_S="60", UZTTS_SUBMIT_POLL_S="0.2")
    try:
        if when == "during_sbatch":
            wait_for(lambda: any(c.startswith("sbatch") for c in cl.calls()), what="sbatch to start")
        else:
            wait_for(lambda: any(c.startswith("squeue -h -j 1001") for c in cl.calls()), what="the first poll")
        cl.signal(pid, "HUP")
        rc = p.wait(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    text = out.read_text(encoding="utf-8", errors="replace")
    assert rc == 4, text
    assert "scancel --state=PENDING 1001" in cl.calls()
    assert (cl.stub / "job_1001.state").read_text().strip() == "CANCELLED"
    log = "\n".join(submit_log(cl))
    assert ("interrupted during sbatch" if when == "during_sbatch" else "submit.sh was interrupted") in log
    assert not (cl.root / "state" / "cluster" / "submit.lock").exists()  # the lock is released


def test_submit_waits_for_a_job_that_starts_in_time(cl: Cluster):
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch_state", "PENDING|None\n")
    cl.set("job_1001.after", "3 RUNNING|None\n")
    r = cl.run("submit.sh", "t", "queues/q", UZTTS_SUBMIT_WAIT_S="20", UZTTS_SUBMIT_POLL_S="0.2")
    assert r.returncode == 0, r.stdout
    assert not any(c.startswith("scancel") for c in cl.calls())


@pytest.mark.parametrize("bad", ["4-00:00:00", "3-23:00:01", "3-24:00:00", "1-00:60:00", "00:05:00", "90",
                                 "1-2:3:4", "abc", ""])
def test_submit_rejects_bad_or_too_long_times(cl: Cluster, bad: str):
    cl.queue("q", gpu0=["echo a"])
    r = cl.run("submit.sh", "t", "queues/q", "--time", bad)
    assert r.returncode == 2, r.stdout + r.stderr
    assert not any(c.startswith(("sbatch", "squeue")) for c in cl.calls())


@pytest.mark.parametrize("good,canonical", [("3-23:00:00", "3-23:00:00"), ("12:00:00", "0-12:00:00"),
                                            ("0-00:10:00", "0-00:10:00")])
def test_submit_dry_run_accepts_times_up_to_the_cap(cl: Cluster, good: str, canonical: str):
    cl.queue("q", gpu0=["echo a"])
    r = cl.run("submit.sh", "t", "queues/q", f"--time={good}", "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"--time={canonical}" in r.stdout
    assert not any(c.startswith("sbatch") for c in cl.calls())


@pytest.mark.parametrize("args,env", [
    (["bad/tag", "queues/q"], {}), (["-x", "queues/q"], {}), (["t"], {}), (["t", "queues/missing"], {}),
    (["t", "queues/empty"], {}), (["t", "queues/q", "extra"], {}), (["t", "queues/q", "--time"], {}),
    (["t", "queues/q"], {"UZTTS_SUBMIT_WAIT_S": "600"}),  # the knob may not lengthen the 120 s rule
    (["t", "queues/q"], {"UZTTS_SUBMIT_POLL_S": "30"}),
    (["t", "queues/q"], {"UZTTS_SUBMIT_POLL_S": "0.0"}),  # no busy loop
])
def test_submit_usage_errors(cl: Cluster, args: list[str], env: dict[str, str]):
    cl.queue("q", gpu0=["echo a"])
    cl.queue("empty", gpu0=["# nothing", "   ", ""], gpu1=None)
    r = cl.run("submit.sh", *args, **env)
    assert r.returncode == 2, r.stdout + r.stderr
    assert not any(c.startswith("sbatch") for c in cl.calls())


def test_submit_reports_sbatch_failure(cl: Cluster):
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch.rc", "1")
    r = cl.run("submit.sh", "t", "queues/q", UZTTS_SUBMIT_POLL_S="0.2")
    assert r.returncode == 5, r.stdout
    assert not any(c.startswith("scancel") for c in cl.calls())


def test_submit_cancels_a_job_queued_by_a_failed_sbatch(cl: Cluster):
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch.rc", "1")
    cl.set("sbatch_queues_on_fail", "")
    r = cl.run("submit.sh", "t", "queues/q", UZTTS_SUBMIT_WAIT_S="1", UZTTS_SUBMIT_POLL_S="0.2")
    assert r.returncode == 4, r.stdout
    assert "scancel --state=PENDING 1001" in cl.calls()


def test_submit_cancels_by_name_when_sbatch_and_squeue_both_fail(cl: Cluster):
    """sbatch fails but queued a job, then squeue fails: the job id is unknown, so the cancel goes by name."""
    cl.queue("q", gpu0=["echo a"])
    for name in ("sbatch.rc", "sbatch_queues_on_fail", "sbatch_breaks_squeue"):
        cl.set(name, "1")
    r = cl.run("submit.sh", "t", "queues/q", UZTTS_SUBMIT_POLL_S="0.05")
    assert r.returncode == 5, r.stdout
    calls = cl.calls()
    assert "scancel --state=PENDING -u clusteruser -n uztts-t" in calls
    assert (cl.stub / "job_1001.state").read_text().strip() == "CANCELLED"
    assert sum(c.startswith("squeue -h -u clusteruser -n uztts-t") for c in calls) == 10  # 3 tries, then 7 more
    assert "WARNING: squeue keeps failing" in r.stdout


def test_submit_survives_a_closed_stdout_and_still_cancels(cl: Cluster):
    """A reader that goes away (ssh died with no tty, a hung-up `| tee`) must not kill submit.sh by SIGPIPE
    between its 'cancelling' line and the scancel."""
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch_state", "PENDING|None\n")
    rcfile = cl.root / "pipe_rc"
    script = ('bash "$1" t queues/q | { while IFS= read -r l; do case $l in *"waiting up to"*) exit 0 ;; esac; done; }'
              '; echo "${PIPESTATUS[0]}" > "$2"')
    subprocess.run([BASH, "-c", script, "x", cl.script("submit.sh"), bash_path(rcfile)], cwd=cl.root,
                   env=cl.env(UZTTS_SUBMIT_WAIT_S="1", UZTTS_SUBMIT_POLL_S="0.2"), capture_output=True, timeout=60)
    assert rcfile.read_text().strip() == "4"  # not 141 (killed by SIGPIPE)
    assert "scancel --state=PENDING 1001" in cl.calls()
    assert (cl.stub / "job_1001.state").read_text().strip() == "CANCELLED"
    assert "cancelled, nothing queued" in "\n".join(submit_log(cl))


# SPECIAL_EXIT, RESV_DEL_HOLD and REQUEUE_FED take the same branch as REQUEUE_HOLD: every non-final state does
@pytest.mark.parametrize("state", ["REQUEUE_HOLD|JobHeldAdmin", "SOME_NEW_STATE|None"])
def test_submit_cancels_a_job_in_a_held_or_unknown_state(cl: Cluster, state: str):
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch_state", state + "\n")
    t0 = time.monotonic()
    r = cl.run("submit.sh", "t", "queues/q", UZTTS_SUBMIT_WAIT_S="60", UZTTS_SUBMIT_POLL_S="0.2")
    assert r.returncode == 4, r.stdout
    assert time.monotonic() - t0 < 30  # cancelled at once, not after the 60 s wait
    assert "scancel 1001" in cl.calls()  # a plain cancel: --state=PENDING would not match a held job
    assert (cl.stub / "job_1001.state").read_text().strip() == "CANCELLED"
    assert "is gone (state CANCELLED)" in "\n".join(submit_log(cl))


def test_submit_exit_6_only_for_a_final_state(cl: Cluster):
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch_state", "NODE_FAIL|None\n")
    r = cl.run("submit.sh", "t", "queues/q", UZTTS_SUBMIT_POLL_S="0.2")
    assert r.returncode == 6, r.stdout
    assert not any(c.startswith("scancel") for c in cl.calls())


def test_submit_exit_backstop_cancels_a_pending_job(cl: Cluster):
    """An untrapped fatal signal ends submit.sh at once; the EXIT trap still cancels the PENDING job."""
    cl.queue("q", gpu0=["echo a"])
    cl.set("sbatch_state", "PENDING|None\n")
    p, pid, out = cl.start("submit.sh", "t", "queues/q", UZTTS_SUBMIT_WAIT_S="60", UZTTS_SUBMIT_POLL_S="0.2")
    try:
        wait_for(lambda: any(c.startswith("squeue -h -j 1001") for c in cl.calls()), what="the first poll")
        cl.signal(pid, "USR1")
        rc = p.wait(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    assert rc not in (0, 4), out.read_text(encoding="utf-8", errors="replace")  # it died of the signal
    assert "scancel --state=PENDING 1001" in cl.calls()
    assert (cl.stub / "job_1001.state").read_text().strip() == "CANCELLED"
    assert "backstop" in "\n".join(submit_log(cl))
    assert not (cl.root / "state" / "cluster" / "submit.lock").exists()


@pytest.mark.parametrize("content,rc", [
    (b"\xef\xbb\xbf# only a comment\n", 2),           # PowerShell 5.1 BOM: the comment must not count as a command
    (b"echo a\n\xef\xbb\xbfecho b\n", 2),             # a BOM anywhere (concatenated files)
    (b"echo caf\xe9\n", 2),                           # Latin-1 / cp1251 bytes: not UTF-8
    ("echo 'salom — dunyo'\n".encode("utf-8"), 0),    # valid UTF-8 with non-ASCII text is fine
])
def test_submit_checks_the_queue_file_encoding(cl: Cluster, content: bytes, rc: int):
    q = cl.queue("q")
    (q / "gpu0.txt").write_bytes(content)
    r = cl.run("submit.sh", "t", "queues/q", "--dry-run")
    assert r.returncode == rc, r.stdout + r.stderr
    assert not any(c.startswith("sbatch") for c in cl.calls())
    if rc == 2:
        assert not cl.calls()  # refused before check_free.sh asked anything
        assert "BOM" in r.stdout or "not valid UTF-8" in r.stdout, r.stdout


def test_job_sbatch_directives_match_submit(cl: Cluster):
    cl.queue("q", gpu0=["echo a"])
    r = cl.run("submit.sh", "t", "queues/q", "--dry-run")
    assert r.returncode == 0, r.stdout
    cmd = next(line for line in r.stdout.splitlines() if line.startswith("would run: sbatch "))
    toks = cmd.split()
    directives = dict(
        line[len("#SBATCH --"):].split("=", 1) if "=" in line else (line[len("#SBATCH --"):], "")
        for line in (SRC / "job.sbatch").read_text(encoding="utf-8").splitlines() if line.startswith("#SBATCH --"))
    assert directives["partition"] == toks[toks.index("-p") + 1]
    assert directives["output"] == toks[toks.index("-o") + 1]
    for key in ("gres", "cpus-per-task", "mem", "time", "signal"):
        assert f"--{key}={directives[key]}" in toks, key
    assert "no-requeue" in directives and "--no-requeue" in toks
    assert "dependency" not in directives


# ------------------------------------------------------------------------------------------- job.sbatch
def test_runner_skips_done_lines_and_reruns_changed_ones(cl: Cluster):
    q = cl.queue("q", gpu0=["echo x >> c0.txt", "echo y >> c1.txt"], gpu1=["echo z >> c2.txt"])
    r = cl.run_job("t", q)
    assert r.returncode == 0, r.stdout
    st = cl.root / "state" / "queue" / "t"
    assert (st / "gpu0.1.done").read_text().strip() == sha("echo x >> c0.txt")
    assert (st / "gpu0.2.done").read_text().strip() == sha("echo y >> c1.txt")
    assert (st / "gpu1.1.done").read_text().strip() == sha("echo z >> c2.txt")
    assert "SUMMARY job 4242 tag t: done; gpu0 done 2/2; gpu1 done 1/1" in r.stdout

    r = cl.run_job("t", q)  # same queue again: nothing runs
    assert r.returncode == 0, r.stdout
    assert [(cl.root / f"c{i}.txt").read_text().split() for i in range(3)] == [["x"], ["y"], ["z"]]
    assert r.stdout.count("already done: skipped") == 3

    cl.queue("q", gpu0=["echo x >> c0.txt", "echo yy >> c1.txt"], gpu1=["echo z >> c2.txt"])
    r = cl.run_job("t", q)  # only the changed line runs again
    assert r.returncode == 0, r.stdout
    assert [(cl.root / f"c{i}.txt").read_text().split() for i in range(3)] == [["x"], ["y", "yy"], ["z"]]
    assert (st / "gpu0.2.done").read_text().strip() == sha("echo yy >> c1.txt")
    assert "line 2 changed since its done-marker" in r.stdout


def test_runner_failure_stops_only_its_lane_without_retry(cl: Cluster):
    q = cl.queue("q", gpu0=["true", "echo try >> tries.txt; exit 3", "touch never.txt"],
                 gpu1=["touch g1a", "touch g1b"])
    r = cl.run_job("t", q)
    assert r.returncode == 1, r.stdout
    st = cl.root / "state" / "queue" / "t"
    failed = (st / "gpu0.failed").read_text(encoding="utf-8")
    assert "line=2" in failed and "exit=3" in failed
    assert (cl.root / "tries.txt").read_text().split() == ["try"]  # ran once: no automatic retry
    assert not (cl.root / "never.txt").exists()
    assert (cl.root / "g1a").exists() and (cl.root / "g1b").exists()  # the other lane went on
    assert not (st / "gpu0.2.done").exists()
    assert "state=failed" in (st / "gpu0.status").read_text()
    summary = [line for line in r.stdout.splitlines() if "SUMMARY" in line]
    assert len(summary) == 1 and "gpu0 failed at line 2 (exit 3), 1/3 done" in summary[0]
    assert "gpu1 done 2/2" in summary[0]
    log = (cl.root / "logs" / "t" / "gpu0.log").read_text(encoding="utf-8")
    assert "line 2 exit 3" in log

    cl.queue("q", gpu0=["true", "echo try >> tries.txt", "touch never.txt"], gpu1=["touch g1a", "touch g1b"])
    r = cl.run_job("t", q)  # a new job after the fix: the failed line runs again, done lines are skipped
    assert r.returncode == 0, r.stdout
    assert (cl.root / "never.txt").exists()
    assert not (st / "gpu0.failed").exists() and (st / "gpu0.failed.prev").exists()
    assert (cl.root / "tries.txt").read_text().split() == ["try", "try"]


def test_runner_runs_the_two_lanes_in_parallel(cl: Cluster):
    # each lane's line waits (up to ~10 s) for the other lane's line to start: only parallel lanes pass
    wait0 = "touch r0; for i in $(seq 100); do [ -e r1 ] && exit 0; sleep 0.1; done; exit 1"
    wait1 = "touch r1; for i in $(seq 100); do [ -e r0 ] && exit 0; sleep 0.1; done; exit 1"
    q = cl.queue("q", gpu0=[wait0], gpu1=[wait1])
    r = cl.run_job("t", q)
    assert r.returncode == 0, r.stdout


def test_runner_lane_environment_comments_and_line_numbers(cl: Cluster):
    probe = ('echo "$CUDA_VISIBLE_DEVICES|$HF_HUB_OFFLINE|$PYTHONUNBUFFERED|$UZTTS_LINENO|$UZTTS_LANE" > env0.txt; '
             '[ . -ef "$SLURM_SUBMIT_DIR" ] && [ "$HF_HOME" -ef ./.cache/hf ] && touch ok0')
    q = cl.queue("q", gpu0="# comment line\n\n   \n  " + probe + "  \r\n", gpu1=["echo \"$CUDA_VISIBLE_DEVICES\" > env1.txt"])
    r = cl.run_job("t", q, cvd="5,7")
    assert r.returncode == 0, r.stdout
    assert (cl.root / "env0.txt").read_text().strip() == "5|1|1|4|gpu0"
    assert (cl.root / "env1.txt").read_text().strip() == "7"
    assert (cl.root / "ok0").exists()  # ran from the repo root, HF_HOME = <root>/.cache/hf
    st = cl.root / "state" / "queue" / "t"
    assert (st / "gpu0.4.done").read_text().strip() == sha(probe)  # physical line 4, trimmed text
    assert sorted(p.name for p in st.glob("*.done")) == ["gpu0.4.done", "gpu1.1.done"]


def test_runner_needs_two_gpus_under_slurm(cl: Cluster):
    q = cl.queue("q", gpu0=["touch ran"])
    r = cl.run_job("t", q, cvd="0")
    assert r.returncode == 1 and "did not give 2 GPUs" in r.stdout
    r = cl.run_job("t", q, cvd=None)
    assert r.returncode == 1
    assert not (cl.root / "ran").exists()


def test_runner_forwards_term_and_leaves_interrupted_lines_undone(cl: Cluster):
    line0 = "trap 'echo term >> term0.txt; exit 0' TERM; touch s0; sleep 30 & wait $!; touch late0"
    line1 = "trap 'echo term >> term1.txt; exit 7' TERM; touch s1; sleep 30 & wait $!; touch late1"
    q = cl.queue("q", gpu0=[line0, "touch next0"], gpu1=[line1])
    p, pid, out = cl.start_job("t", q)
    try:
        wait_for(lambda: (cl.root / "s0").exists() and (cl.root / "s1").exists(), what="lines started")
        t0 = time.monotonic()
        cl.signal(pid)
        rc = p.wait(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    text = out.read_text(encoding="utf-8", errors="replace")
    assert rc == 143, text
    assert time.monotonic() - t0 < 20
    assert (cl.root / "term0.txt").read_text().split() == ["term"]  # TERM reached each line exactly once
    assert (cl.root / "term1.txt").read_text().split() == ["term"]
    st = cl.root / "state" / "queue" / "t"
    assert not list(st.glob("*.done"))  # even the line that exited 0 after TERM is not done
    assert not (cl.root / "next0").exists() and not (cl.root / "late0").exists()
    assert not list(st.glob("*.failed"))
    assert "state=stopped" in (st / "gpu0.status").read_text()
    assert "SUMMARY job 4242 tag t: stopped" in text


def test_runner_terms_the_whole_process_group_of_a_line(cl: Cluster):
    # a compound line whose real work is a grandchild: only a process-group TERM reaches it
    line = ("bash -c 'trap \"echo gc >> gc_term.txt; exit 0\" TERM; touch gc_up; sleep 30 & wait $!' & "
            "wait $!; touch outer_survived")
    q = cl.queue("q", gpu0=[line])
    p, pid, out = cl.start_job("t", q)
    try:
        wait_for(lambda: (cl.root / "gc_up").exists(), what="grandchild started")
        cl.signal(pid)
        rc = p.wait(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    text = out.read_text(encoding="utf-8", errors="replace")
    assert rc == 143, text
    wait_for(lambda: (cl.root / "gc_term.txt").exists(), timeout=10, what="the grandchild's TERM")
    assert (cl.root / "gc_term.txt").read_text().split() == ["gc"]
    assert not (cl.root / "outer_survived").exists()  # the outer line shell got TERM too


def test_runner_kills_lines_that_ignore_term_after_the_grace(cl: Cluster):
    line = "trap '' TERM; echo $$ > pid0; sleep 30; touch survived"
    q = cl.queue("q", gpu0=[line])
    p, pid, out = cl.start_job("t", q, UZTTS_TERM_GRACE_S="1")
    try:
        wait_for(lambda: (cl.root / "pid0").exists() and (cl.root / "pid0").read_text().strip(), what="line pid")
        t0 = time.monotonic()
        cl.signal(pid)
        rc = p.wait(timeout=30)
        elapsed = time.monotonic() - t0
    finally:
        if p.poll() is None:
            p.kill()
    text = out.read_text(encoding="utf-8", errors="replace")
    assert rc != 0 and rc == 143, text
    assert elapsed < 15, elapsed
    assert "grace of 1s is over" in text
    child = (cl.root / "pid0").read_text().strip()
    wait_for(lambda: subprocess.run([BASH, "-c", f"kill -0 {child} 2>/dev/null"], timeout=20).returncode != 0,
             timeout=10, what="the line's process to be killed")  # polled: a zombie may linger a moment
    assert not (cl.root / "survived").exists()
    assert "state=killed" in (cl.root / "state" / "queue" / "t" / "gpu0.status").read_text()


# ------------------------------------------------------------------------------------- status.sh / stop.sh
def test_status_shows_jobs_pending_warning_and_lane_progress(cl: Cluster):
    # gpu0.txt starts with a UTF-8 BOM (PowerShell 5.1): the runner must not run '﻿touch ...' (exit 127), and
    # status.sh must count line 1 the same way ("gpu0: 2/2 done" below covers both)
    q = cl.queue("q", gpu0="﻿touch first_ran\ntrue\n", gpu1=["exit 4", "true"])
    assert cl.run_job("rq", q).returncode == 1
    assert (cl.root / "first_ran").exists()
    assert (cl.root / "state" / "queue" / "rq" / "gpu0.1.done").read_text().strip() == sha("touch first_ran")
    cl.set("squeue_user.out", "1234 uztts-rq gpu PENDING 0:00 3-23:00:00 (Resources)\n")
    cl.set("squeue_part.out", "1234 clusteruser uztts-rq PENDING 0:00 (Resources)\n")
    r = cl.run("status.sh", "rq")
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert "WARNING: job 1234 is PENDING" in out and "scancel 1234" in out
    assert "gpu0: 2/2 done" in out
    assert "gpu1: 0/2 done" in out and "FAILED: line 1, exit 4" in out
    assert "logs/rq/gpu0.log" in out
    assert "NOT FREE" in out
    assert not any(c.startswith(("scancel", "sbatch")) for c in cl.calls())  # read-only


@pytest.mark.parametrize("args", [["rq", "-n"], ["-x"], ["rq", "-n", "many"], ["rq", "other"]])
def test_status_usage_errors_return_at_once(cl: Cluster, args: list[str]):
    r = cl.run("status.sh", *args, timeout=20)  # `-n` as the last argument used to loop forever
    assert r.returncode == 2, r.stdout + r.stderr
    assert "usage:" in r.stderr
    assert not cl.calls()


def test_stop_terms_only_our_running_uztts_job(cl: Cluster):
    cl.set("squeue_user.out", "1234 uztts-rq RUNNING\n1300 otherjob RUNNING\n")
    r = cl.run("stop.sh", UZTTS_STOP_POLL_S="0.2")
    assert r.returncode == 0, r.stdout
    calls = [c for c in cl.calls() if c.startswith("scancel")]
    assert calls == ["scancel --signal=TERM --full 1234"]
    assert "stopped" in r.stdout
    log = submit_log(cl)
    assert all(TS_RE.match(line) for line in log) and any("stop:" in line for line in log)


def test_stop_cancels_a_pending_uztts_job_and_ignores_others(cl: Cluster):
    cl.set("squeue_user.out", "1235 uztts-x PENDING\n")
    r = cl.run("stop.sh", UZTTS_STOP_POLL_S="0.2")
    assert r.returncode == 0, r.stdout
    assert [c for c in cl.calls() if c.startswith("scancel")] == ["scancel 1235"]

    cl.set("squeue_user.out", "1300 otherjob RUNNING\n")
    r = cl.run("stop.sh", UZTTS_STOP_POLL_S="0.2")
    assert r.returncode == 0 and "nothing to stop" in r.stdout
    assert [c for c in cl.calls() if c.startswith("scancel")] == ["scancel 1235"]


@pytest.mark.parametrize("state", ["CONFIGURING", "REQUEUE_HOLD"])
def test_stop_cancels_a_configuring_or_held_job_plainly(cl: Cluster, state: str):
    # CONFIGURING: batch script not started, nothing to checkpoint; a held job cannot take --signal at all
    cl.set("squeue_user.out", f"1236 uztts-y {state}\n")
    r = cl.run("stop.sh", UZTTS_STOP_POLL_S="0.2")
    assert r.returncode == 0, r.stdout
    assert [c for c in cl.calls() if c.startswith("scancel")] == ["scancel 1236"]


def test_stop_survives_a_closed_stdout_and_still_cancels(cl: Cluster):
    """stop.sh logs before it is done; a reader that is gone must not kill it by SIGPIPE before its scancel."""
    cl.set("squeue_user.out", "1235 uztts-x PENDING\n")
    cl.set("job_1235.state", "PENDING\n")
    gone = cl.root / "reader_gone"
    cl.set("squeue_gate", bash_path(gone) + "\n")  # squeue answers only after the reader has closed the pipe
    rcfile = cl.root / "pipe_rc"
    script = 'bash "$1" | { exec 0<&-; : > "$2"; }; echo "${PIPESTATUS[0]}" > "$3"'
    subprocess.run([BASH, "-c", script, "x", cl.script("stop.sh"), bash_path(gone), bash_path(rcfile)],
                   cwd=cl.root, env=cl.env(UZTTS_STOP_POLL_S="0.2"), capture_output=True, timeout=60)
    assert rcfile.read_text().strip() == "0"  # not 141 (killed by SIGPIPE)
    assert [c for c in cl.calls() if c.startswith("scancel")] == ["scancel 1235"]
    assert (cl.stub / "job_1235.state").read_text().strip() == "CANCELLED"


def test_stop_reports_a_job_that_does_not_end(cl: Cluster):
    cl.set("squeue_user.out", "1234 uztts-rq RUNNING\n")
    cl.set("scancel_keeps_job", "")
    r = cl.run("stop.sh", "1", UZTTS_STOP_POLL_S="0.2")
    assert r.returncode == 1, r.stdout
    assert "still in the queue" in r.stdout


def test_stop_does_nothing_when_squeue_fails(cl: Cluster):
    cl.set("squeue_user.rc", "1")
    r = cl.run("stop.sh", UZTTS_STOP_POLL_S="0.1")
    assert r.returncode == 1, r.stdout
    assert not any(c.startswith("scancel") for c in cl.calls())
