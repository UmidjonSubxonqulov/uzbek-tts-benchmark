"""Tests for tools/cluster/overlap_queue.sh (queue lines as D-032 overlap steps of our RUNNING job), stubbed Slurm.

The script is copied into a temporary repo root and driven through bash ("C:/Program Files/Git/bin/bash.exe" on
Windows, bash on Linux), as in tests/test_cluster_tools.py. Stub executables sit first on PATH and append every
call to calls.log:
- squeue -j <job> answers from job_<job>.state ("STATE NAME USER"); squeue -s -j <job> from steps_<job>.txt;
- srun records its arguments (srun_args_<k>.txt), registers step <job>.<k> under its -J name in steps_<job>.txt,
  runs the command (env ... bash -c LINE) in --chdir and exits with its exit code, as a real step would;
- scancel --signal=SIG <job>.<k> sends SIG to that step's process; a scancel of a whole job is a guard failure.
sbatch, salloc, sinfo, sbcast, sattach, strigger, sacct, scontrol and nvidia-smi are guards that must never be
called. No network, no GPU, no real Slurm.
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


def _find_bash() -> str | None:
    if os.name == "nt":
        p = pathlib.Path("C:/Program Files/Git/bin/bash.exe")
        return str(p) if p.exists() else None
    return shutil.which("bash")


BASH = _find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="bash not found")

JOB = "3880"
JTAG = "train2"
OTAG = "m54"
QREL = "queues/m54/ovl.txt"
ARGS = (JOB, JTAG, OTAG, QREL, "1")
STEP = f"uztts-{OTAG}-step"
RUNNING = f"RUNNING uztts-{JTAG} clusteruser"

STUBS = {
    "squeue": r"""#!/bin/bash
D=${0%/*}
echo "squeue $*" >> "$D/calls.log"
job="" steps=0
while [ $# -gt 0 ]; do
  case $1 in
    -j) job=$2; shift ;;
    -s) steps=1 ;;
    -o|-u|-n|-t|-p) shift ;;
  esac
  shift
done
[ -n "$job" ] || exit 0
if [ "$steps" = 1 ]; then [ -f "$D/steps_$job.txt" ] && cat "$D/steps_$job.txt"; exit 0; fi
if [ -f "$D/job_$job.when" ]; then   # line 1: a path; line 2: what squeue shows once that path exists
  { IFS= read -r p; IFS= read -r nst; } < "$D/job_$job.when"
  if [ -e "$p" ]; then printf '%s\n' "$nst" > "$D/job_$job.state"; rm -f "$D/job_$job.when"; fi
fi
if [ -f "$D/job_$job.signal_when" ]; then   # line 1: a path; line 2: the slurm log job.sbatch's signal line goes to
  { IFS= read -r p; IFS= read -r slog; } < "$D/job_$job.signal_when"
  if [ -e "$p" ]; then
    echo "2026-12-03T20:00:00Z signal received: no new line starts; TERM to the running lines" >> "$slog"
    rm -f "$D/job_$job.signal_when"
  fi
fi
[ -f "$D/job_$job.state" ] || { echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1; }
cat "$D/job_$job.state"
""",
    "srun": r"""#!/bin/bash
D=${0%/*}
echo "srun $*" >> "$D/calls.log"
args=("$@")
job="" name="" dir=""
while [ $# -gt 0 ]; do
  case $1 in
    --jobid=*) job=${1#--jobid=} ;;
    -J) name=$2; shift ;;
    --chdir=*) dir=${1#--chdir=} ;;
    -*) ;;
    *) break ;;
  esac
  shift
done
k=1; [ -f "$D/step_counter" ] && read -r k < "$D/step_counter"
echo $((k + 1)) > "$D/step_counter"
id=$job.$k
printf '%s\n' "${args[@]}" > "$D/srun_args_$k.txt"
cd "$dir" || exit 98
echo "$id $name" >> "$D/steps_$job.txt"
"$@" &
child=$!
echo "$child" > "$D/step_$id.pid"
wait "$child"; rc=$?
if [ ! -f "$D/srun_keeps_steps" ]; then   # a finished step leaves squeue (unless it lingers, COMPLETING)
  grep -v -x -F "$id $name" "$D/steps_$job.txt" > "$D/steps_$job.tmp"; mv -f "$D/steps_$job.tmp" "$D/steps_$job.txt"
fi
exit "$rc"
""",
    "scancel": r"""#!/bin/bash
D=${0%/*}
echo "scancel $*" >> "$D/calls.log"
sig=TERM ids=()
for a in "$@"; do
  case $a in
    --signal=*) sig=${a#--signal=} ;;
    -*) ;;
    *) ids+=("$a") ;;
  esac
done
for id in "${ids[@]}"; do
  case $id in
    *.*) [ -f "$D/step_$id.pid" ] && { read -r p < "$D/step_$id.pid"; kill "-$sig" "$p" 2>/dev/null; } ;;
    *) echo "scancel $* (GUARD: a whole job must never be signalled or cancelled)" >> "$D/calls.log"; exit 99 ;;
  esac
done
exit 0
""",
}
GUARD = r"""#!/bin/bash
echo "${0##*/} $* (GUARD: must never be called)" >> "${0%/*}/calls.log"
echo "stub guard: ${0##*/} must never be called by overlap_queue.sh" >&2
exit 99
"""
for _name in ("sbatch", "salloc", "sinfo", "sbcast", "sattach", "strigger", "sacct", "scontrol", "nvidia-smi"):
    STUBS[_name] = GUARD


def write(path: pathlib.Path, text: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))  # LF only, as bash needs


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


def wait_for(cond, timeout: float = 20.0, what: str = "condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = cond()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def bash_ok(cmd: str) -> bool:
    return subprocess.run([BASH, "-c", cmd], capture_output=True, timeout=20).returncode == 0


class Ovl:
    """A temporary repo root with overlap_queue.sh, the lane status files of a RUNNING job 3880 (uztts-train2,
    gpu0 on GPU 0, gpu1 on GPU 1) and a stub directory that plays Slurm."""

    def __init__(self, tmp: pathlib.Path):
        self.root = tmp / "repo"
        dst = self.root / "tools" / "cluster" / "overlap_queue.sh"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SRC / "overlap_queue.sh", dst)
        self.stub = tmp / "stub"
        for name, body in STUBS.items():
            write(self.stub / name, body)
            os.chmod(self.stub / name, 0o755)
        self.set_job(RUNNING)
        self.lane("gpu0", gpu="0")
        self.lane("gpu1", gpu="1")
        write(self.stub / f"steps_{JOB}.txt", f"{JOB}.batch batch\n")

    # the job and its lanes
    def set_job(self, line: str | None) -> None:
        f = self.stub / f"job_{JOB}.state"
        if line is None:
            f.unlink(missing_ok=True)
        else:
            write(f, line + "\n")

    def lane(self, lane: str, job: str = JOB, gpu: str = "0", state: str = "running") -> None:
        write(self.root / "state" / "queue" / JTAG / f"{lane}.status",
              f"lane={lane}\njob={job}\ngpu={gpu}\nstate={state}\ntotal=15\ndone=1\nline=6\ncmd=x\n")
        write(self.root / "state" / "queue" / JTAG / f"{lane}.3.done", sha("lane line") + "\n")

    def slurm_signal(self) -> None:
        """What job.sbatch on_signal logs in logs/slurm-<job>.out when the batch script gets TERM."""
        f = self.root / "logs" / f"slurm-{JOB}.out"
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("ab") as fh:
            fh.write(b"2026-12-03T20:00:00Z signal received: no new line starts; TERM to the running lines; "
                     b"waiting up to 240s for them\n")

    def lanes(self) -> dict[str, bytes]:
        d = self.root / "state" / "queue" / JTAG
        return {p.name: p.read_bytes() for p in sorted(d.iterdir())}

    # the overlap queue
    def queue(self, lines: list[str] | str | bytes, rel: str = QREL) -> pathlib.Path:
        q = self.root / rel
        write(q, lines if isinstance(lines, (str, bytes)) else "".join(x + "\n" for x in lines))
        return q

    def st(self, name: str, tag: str = OTAG) -> pathlib.Path:
        return self.root / "state" / "queue" / tag / name

    def status(self) -> dict[str, str]:
        text = self.st("ovl.status").read_text(encoding="utf-8")
        return dict(line.split("=", 1) for line in text.splitlines())

    def log(self, tag: str = OTAG) -> str:
        f = self.root / "logs" / tag / "ovl.log"
        return f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""

    def calls(self) -> list[str]:
        f = self.stub / "calls.log"
        return f.read_text(encoding="utf-8").splitlines() if f.exists() else []

    def sruns(self) -> list[str]:
        return [c for c in self.calls() if c.startswith("srun ")]

    def scancels(self) -> list[str]:
        return [c for c in self.calls() if c.startswith("scancel ")]

    # running the script
    def env(self, **extra: str) -> dict[str, str]:
        e = {k: v for k, v in os.environ.items()
             if not k.startswith(("UZTTS_", "SLURM_")) and k != "CUDA_VISIBLE_DEVICES"}
        e["PATH"] = str(self.stub) + os.pathsep + e.get("PATH", "")
        e["UZTTS_STEP_POLL_S"] = "0.2"
        e.update(extra)
        return e

    def script(self) -> str:
        return bash_path(self.root / "tools" / "cluster" / "overlap_queue.sh")

    def run(self, *args: str, input: str | None = None, timeout: float = 60, **env: str):
        return subprocess.run([BASH, self.script(), *args], cwd=self.root, env=self.env(**env), input=input,
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)

    def start(self, *args: str, **env: str):
        """Start the script in the background; returns (Popen, bash pid)."""
        pidfile = self.root / "bg.pid"
        pidfile.unlink(missing_ok=True)
        p = subprocess.Popen([BASH, "-c", 'echo $$ > "$0"; exec bash "$@"', bash_path(pidfile), self.script(),
                              *args], cwd=self.root, env=self.env(**env),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pid = wait_for(lambda: pidfile.exists() and pidfile.read_text().strip(), what="script pid")
        return p, pid

    def signal(self, pid: str, sig: str = "TERM") -> None:
        subprocess.run([BASH, "-c", f"kill -{sig} {pid}"], check=True, timeout=20)

    def assert_safe(self) -> None:
        """Nothing but steps of job 3880: no guard tool, no scancel of a whole job, only --overlap steps."""
        calls = self.calls()
        assert not [c for c in calls if "GUARD" in c], calls
        for c in self.scancels():
            assert re.fullmatch(rf"scancel --signal=(TERM|KILL) {JOB}\.\d+", c), c
        for c in self.sruns():
            assert c.startswith(f"srun --jobid={JOB} --overlap "), c


@pytest.fixture()
def ov(tmp_path: pathlib.Path) -> Ovl:
    return Ovl(tmp_path)


def stop(p: subprocess.Popen) -> None:
    if p.poll() is None:
        p.kill()
        p.wait(timeout=20)


# ------------------------------------------------------------------------------------------ safety
def test_stubs_shadow_the_real_tools(ov: Ovl):
    """Every Slurm / nvidia-smi name resolves into the stub dir, so no test can reach a real cluster tool."""
    names = sorted(STUBS)
    probe = ('d=$1; shift; for n in "$@"; do p=$(command -v "$n"); '
             'if [ -n "$p" ] && [ "${p%/*}" -ef "$d" ]; then echo "OK $n"; else echo "BAD $n ${p:-missing}"; fi; done')
    r = subprocess.run([BASH, "-c", probe, "x", bash_path(ov.stub), *names],
                       env=ov.env(), capture_output=True, text=True, timeout=30)
    assert r.stdout.split("\n")[:-1] == [f"OK {n}" for n in names], r.stdout + r.stderr


# ------------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize("args", [
    [], [JOB, JTAG, OTAG, QREL], [*ARGS, "extra"], ["38a0", JTAG, OTAG, QREL, "1"], [JOB, "bad/tag", OTAG, QREL, "1"],
    [JOB, JTAG, "-x", QREL, "1"], [JOB, JTAG, OTAG, "", "1"], [JOB, JTAG, OTAG, QREL, "gpu1"],
])
def test_usage_errors(ov: Ovl, args: list[str]):
    ov.queue(["touch ran"])
    r = ov.run(*args)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "usage:" in r.stderr
    assert not ov.calls()
    assert not (ov.root / "logs").exists() and not (ov.root / "ran").exists()


REFUSALS = {
    "job_not_ours": (lambda o: o.set_job(f"RUNNING uztts-{JTAG} alice"), ARGS, "is not our RUNNING uztts-train2"),
    "job_pending": (lambda o: o.set_job(f"PENDING uztts-{JTAG} clusteruser"), ARGS, "state=PENDING"),
    "job_completing": (lambda o: o.set_job(f"COMPLETING uztts-{JTAG} clusteruser"), ARGS, "state=COMPLETING"),
    "job_name_mismatch": (lambda o: o.set_job("RUNNING uztts-train1 clusteruser"), ARGS, "name=uztts-train1"),
    "job_gone": (lambda o: o.set_job(None), ARGS, "state=none"),
    "gpu_not_in_job": (lambda o: None, (JOB, JTAG, OTAG, QREL, "2"), "gpu 2 is not a GPU of job 3880"),
    "gpu_of_another_job": (lambda o: o.lane("gpu1", job="3353", gpu="1"), ARGS, "gpu 1 is not a GPU of job 3880"),
    "queue_file_missing": (lambda o: (o.root / QREL).unlink(), ARGS, "does not exist or is not readable"),
    "ovl_tag_is_the_job_tag": (lambda o: None, (JOB, JTAG, JTAG, QREL, "1"), "is the job's own tag"),
    "ovl_tag_of_a_queue_job": (lambda o: write(o.st("job.status", "train1"), "job=3353\nstate=done\n"),
                               (JOB, JTAG, "train1", QREL, "1"), "belongs to a queue job"),
    # stop.sh / the time limit: job.sbatch logged its signal, the job is still RUNNING during its grace
    "job_stopping": (lambda o: o.slurm_signal(), ARGS, "job 3880 is stopping"),
    # a step of an earlier instance (killed with -9) may still run a line of this queue in its run directory
    "own_step_already_there": (lambda o: write(o.stub / f"steps_{JOB}.txt", f"{JOB}.batch batch\n{JOB}.5 {STEP}\n"),
                               ARGS, f"already has step(s) named {STEP}: {JOB}.5"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_refuses(ov: Ovl, case: str):
    prepare, args, reason = REFUSALS[case]
    ov.queue(["touch ran"])
    prepare(ov)
    before = ov.lanes()
    r = ov.run(*args)
    assert r.returncode == 3, r.stdout + r.stderr
    tag = args[2]
    log = ov.log(tag)
    assert "REFUSED: " in log and reason in log, log
    assert not ov.sruns() and not ov.scancels()
    assert not (ov.root / "ran").exists()
    assert not ov.st("ovl.status", tag).exists() and not ov.st("ovl.lock", tag).exists()
    assert ov.lanes() == before  # the job's lanes and their markers are untouched
    ov.assert_safe()


def test_refuses_while_another_instance_holds_the_lock(ov: Ovl):
    ov.queue(["touch a_up; for i in $(seq 300); do [ -e release ] && exit 0; sleep 0.1; done; exit 1"])
    p, pid = ov.start(*ARGS)
    try:
        wait_for(lambda: (ov.root / "a_up").exists(), what="the first instance's line")
        assert f"pid={pid}" in (ov.st("ovl.lock") / "owner").read_text()
        r = ov.run(*ARGS)
        assert r.returncode == 3, r.stdout + r.stderr
        assert f"REFUSED: another overlap_queue.sh (pid {pid}) holds" in ov.log()
        assert (ov.st("ovl.lock") / "owner").exists()  # the refused instance left the lock alone
        write(ov.root / "release", "")
        assert p.wait(timeout=30) == 0, ov.log()
    finally:
        stop(p)
    assert len(ov.sruns()) == 1  # only the first instance ran a step
    assert not ov.st("ovl.lock").exists()  # released at the end
    ov.assert_safe()


@pytest.mark.parametrize("owner,reason", [
    (None, "exists without a pid"),
    ("pid=1\nhost=elsewhere\n", "is held by pid 1 on elsewhere"),
])
def test_refuses_a_lock_it_cannot_prove_stale(ov: Ovl, owner: str | None, reason: str):
    ov.queue(["touch ran"])
    ov.st("ovl.lock").mkdir(parents=True)
    if owner is not None:
        write(ov.st("ovl.lock") / "owner", owner)
    r = ov.run(*ARGS)
    assert r.returncode == 3, r.stdout + r.stderr
    assert reason in ov.log(), ov.log()
    assert ov.st("ovl.lock").is_dir()  # not removed
    assert not ov.sruns() and not (ov.root / "ran").exists()


def test_takes_over_a_stale_lock(ov: Ovl):
    dead = subprocess.run([BASH, "-c", "echo $$"], capture_output=True, text=True, timeout=20).stdout.strip()
    host = subprocess.run([BASH, "-c", "hostname"], capture_output=True, text=True, timeout=20).stdout.strip()
    assert not bash_ok(f"kill -0 {dead}")
    write(ov.st("ovl.lock") / "owner", f"pid={dead}\nhost={host}\n")
    ov.queue(["touch ran"])
    r = ov.run(*ARGS)
    assert r.returncode == 0, ov.log()
    assert f"stale lock state/queue/{OTAG}/ovl.lock (pid {dead} is dead): taken over" in ov.log()
    assert (ov.root / "ran").exists() and not ov.st("ovl.lock").exists()


# ------------------------------------------------------------------------------------------ running lines
def test_runs_lines_writes_markers_skips_done_and_reruns_changed(ov: Ovl):
    # a BOM (PowerShell 5.1), CRLF lines, comments, blanks and padding: parsed exactly as job.sbatch read_queue
    raw = "\ufeff# PREREG 5.4\r\n\r\necho one >> out.txt\r\n   echo two >> out.txt  \n# later\necho three >> out.txt\n"
    q = ov.queue(raw)
    before = ov.lanes()
    r = ov.run(*ARGS)
    assert r.returncode == 0, ov.log()
    assert (ov.root / "out.txt").read_text().split() == ["one", "two", "three"]
    texts = {3: "echo one >> out.txt", 4: "echo two >> out.txt", 6: "echo three >> out.txt"}
    for n, text in texts.items():
        assert ov.st(f"ovl.{n}.done").read_text().strip() == sha(text)  # physical line numbers, trimmed text
    assert sorted(p.name for p in ov.st("").glob("*.done")) == ["ovl.3.done", "ovl.4.done", "ovl.6.done"]
    s = ov.status()
    assert (s["state"], s["total"], s["done"], s["job"], s["gpu"], s["job_tag"]) == ("done", "3", "3", JOB, "1", JTAG)
    log = ov.log()
    assert f"sha256 {hashlib.sha256(q.read_bytes()).hexdigest()}: 3 runnable line(s)" in log
    assert ov.st("ovl.queue").read_bytes() == q.read_bytes()  # the copy that was read
    headers = [line for line in log.splitlines() if line.startswith("== ") and " step " in line]
    assert len(headers) == 3
    assert re.fullmatch(rf"== \d{{4}}-\d\d-\d\dT\d\d:\d\d:\d\dZ job {JOB} {OTAG} line 3 \(1/3\) gpu 1 step {STEP}: "
                        r"echo one >> out\.txt", headers[0]), headers[0]
    assert "line 6 (3/3)" in headers[2] and "line 6 exit 0 after" in log
    assert len(ov.sruns()) == 3
    assert not ov.st("ovl.lock").exists() and not ov.st("ovl.failed").exists()
    assert ov.lanes() == before

    r = ov.run(*ARGS)  # again: every line is done, no step at all
    assert r.returncode == 0, ov.log()
    assert len(ov.sruns()) == 3
    assert (ov.root / "out.txt").read_text().split() == ["one", "two", "three"]
    assert ov.log().count("already done: skipped") == 3

    ov.queue(raw.replace("echo two", "echo TWO"))  # a changed line runs again, the others are skipped
    r = ov.run(*ARGS)
    assert r.returncode == 0, ov.log()
    assert len(ov.sruns()) == 4
    assert (ov.root / "out.txt").read_text().split() == ["one", "two", "three", "TWO"]
    assert ov.st("ovl.4.done").read_text().strip() == sha("echo TWO >> out.txt")
    assert "line 4 changed since its done-marker: runs again" in ov.log()
    assert ov.lanes() == before
    ov.assert_safe()


@pytest.mark.parametrize("gpu", ["0", "1"])
def test_srun_argument_shape_environment_cwd_and_stdin(ov: Ovl, gpu: str):
    probe = ('printf "%s\\n" "$OMP_NUM_THREADS" "$OPENBLAS_NUM_THREADS" "$MKL_NUM_THREADS" "$NUMEXPR_NUM_THREADS" '
             '"$CUDA_VISIBLE_DEVICES" "$HF_HUB_OFFLINE" "$PYTHONUNBUFFERED" "$PYTHONUTF8" "$PYTHONIOENCODING" '
             '"$UZTTS_TAG" "$UZTTS_LANE" "$UZTTS_JOB" "$UZTTS_LINENO" > env.txt; pwd -P > cwd.txt; '
             '[ "$HF_HOME" = "$(pwd -P)/.cache/hf" ] && touch hf_ok; '
             'if read -r x; then echo "got:$x" > stdin.txt; else echo eof > stdin.txt; fi')
    ov.queue(["# probe", probe])
    r = ov.run(JOB, JTAG, OTAG, QREL, gpu, input="secret\n")
    assert r.returncode == 0, ov.log()
    root = (ov.root / "cwd.txt").read_text().strip()
    assert bash_ok(f"[ '{root}' -ef '{bash_path(ov.root)}' ]")  # the step ran from the repo root
    args = (ov.stub / "srun_args_1.txt").read_text(encoding="utf-8").splitlines()
    assert args == [
        f"--jobid={JOB}", "--overlap", "--gres=gpu:2", "-n1", "-c8", "-J", STEP, f"--chdir={root}",
        "env", f"CUDA_VISIBLE_DEVICES={gpu}", f"HF_HOME={root}/.cache/hf", "HF_HUB_OFFLINE=1", "PYTHONUNBUFFERED=1",
        "PYTHONUTF8=1", "PYTHONIOENCODING=utf-8", f"UZTTS_TAG={OTAG}", "UZTTS_LANE=ovl", f"UZTTS_JOB={JOB}",
        "UZTTS_LINENO=2", "OMP_NUM_THREADS=4", "OPENBLAS_NUM_THREADS=4", "MKL_NUM_THREADS=4",
        "NUMEXPR_NUM_THREADS=4", "bash", "-c", probe,
    ]
    assert (ov.root / "env.txt").read_text().split("\n")[:-1] == [
        "4", "4", "4", "4", gpu, "1", "1", "1", "utf-8", OTAG, "ovl", JOB, "2"]
    assert (ov.root / "hf_ok").exists()
    assert (ov.root / "stdin.txt").read_text().strip() == "eof"  # stdin is /dev/null, not the caller's
    # the marker of a line with $(...), quotes, % and a backslash: sha256 of the exact text, as job.sbatch line_hash
    assert "$(pwd -P)" in probe and '"' in probe and "%s\\n" in probe
    assert ov.st("ovl.2.done").read_text() == sha(probe) + "\n"
    ov.assert_safe()


def _srun_block(path: pathlib.Path) -> tuple[list[str], list[str], str]:
    """(srun options, names of the env variables, the command) of the script's one srun call."""
    text = path.read_text(encoding="utf-8")
    m = re.search(r"^[ \t]*srun (.*?)\bbash -c (\S+) < /dev/null &$", text, re.S | re.M)
    assert m, path
    toks = m.group(1).replace("\\\n", " ").split()
    i = toks.index("env")
    return toks[:i], [t.split("=", 1)[0] for t in toks[i + 1:]], m.group(2)


def test_srun_call_is_a_copy_of_step_line():
    """The D-032 precedent: the same srun options, the same environment variables, `bash -c "<line>" < /dev/null`."""
    s_opts, s_env, s_cmd = _srun_block(SRC / "step_line.sh")
    o_opts, o_env, o_cmd = _srun_block(SRC / "overlap_queue.sh")
    # the only difference: -c is configurable (UZTTS_OVL_CPUS, default 8 = step_line.sh's -c8)
    assert '-c"$CPUS"' in o_opts and "-c8" in s_opts
    assert [("-c8" if o == '-c"$CPUS"' else o) for o in o_opts] == s_opts
    assert o_env == s_env
    assert {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES"} <= set(o_env)
    assert s_cmd == '"$TEXT"' and o_cmd == '"$text"'
    body = (SRC / "overlap_queue.sh").read_text(encoding="utf-8")
    code = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r"(^|[\s;&|(`])(sbatch|salloc)\b", code) and "--dependency" not in code


def test_failure_stops_writes_failed_and_the_next_start_reruns_it(ov: Ovl):
    ov.queue(["true", "echo try >> tries.txt; exit 3", "touch never.txt"])
    r = ov.run(*ARGS)
    assert r.returncode == 1, ov.log()
    failed = dict(line.split("=", 1) for line in ov.st("ovl.failed").read_text().splitlines())
    assert (failed["line"], failed["exit"], failed["job"], failed["gpu"]) == ("2", "3", JOB, "1")
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", failed["time"])
    assert failed["cmd"] == "echo try >> tries.txt; exit 3"
    assert (ov.root / "tries.txt").read_text().split() == ["try"]  # ran once: no retry
    assert not (ov.root / "never.txt").exists()
    assert ov.st("ovl.1.done").exists() and not ov.st("ovl.2.done").exists()
    s = ov.status()
    assert (s["state"], s["line"], s["done"]) == ("failed", "2", "1")
    assert "line 2 exit 3 after" in ov.log() and "line 2 FAILED (exit 3)" in ov.log()
    assert len(ov.sruns()) == 2 and not ov.st("ovl.lock").exists()

    ov.queue(["true", "echo try >> tries.txt", "touch never.txt"])  # fixed: the failed line runs again
    r = ov.run(*ARGS)
    assert r.returncode == 0, ov.log()
    assert (ov.root / "never.txt").exists()
    assert (ov.root / "tries.txt").read_text().split() == ["try", "try"]
    assert not ov.st("ovl.failed").exists() and ov.st("ovl.failed.prev").exists()
    assert len(ov.sruns()) == 4  # line 1 was skipped
    ov.assert_safe()


@pytest.mark.parametrize("after,shown", [(f"COMPLETED uztts-{JTAG} clusteruser", "COMPLETED"), ("", "gone")])
def test_stops_before_a_line_when_the_job_is_no_longer_running(ov: Ovl, after: str, shown: str):
    ov.queue(["touch first", "touch second"])
    # squeue shows `after` once line 1's done-marker exists: after line 1, before line 2
    write(ov.stub / f"job_{JOB}.when", bash_path(ov.st("ovl.1.done")) + "\n" + after + "\n")
    r = ov.run(*ARGS)
    assert r.returncode == 4, ov.log()
    assert (ov.root / "first").exists() and not (ov.root / "second").exists()
    assert ov.st("ovl.1.done").exists() and not ov.st("ovl.2.done").exists()
    assert not ov.st("ovl.failed").exists()
    s = ov.status()
    assert (s["state"], s["line"], s["done"]) == ("stopped", "2", "1")
    assert f"job {JOB} is no longer RUNNING (state={shown}): stopped before line 2" in ov.log()
    assert len(ov.sruns()) == 1
    ov.assert_safe()


@pytest.mark.parametrize("rc", [0, 137])
def test_job_that_ends_during_a_step_gives_no_marker(ov: Ovl, rc: int):
    # the line ends the job (as when both lanes finish): the step's exit code does not matter then
    end_job = f"echo 'COMPLETING uztts-{JTAG} clusteruser' > '{bash_path(ov.stub)}/job_{JOB}.state'; exit {rc}"
    ov.queue([end_job, "touch never"])
    r = ov.run(*ARGS)
    assert r.returncode == 4, ov.log()
    assert not ov.st("ovl.1.done").exists() and not ov.st("ovl.failed").exists()
    assert not (ov.root / "never").exists()
    s = ov.status()
    assert (s["state"], s["line"]) == ("stopped", "1")
    assert f"line 1: job {JOB} is no longer RUNNING (state COMPLETING), exit {rc} after" in ov.log()
    assert len(ov.sruns()) == 1
    ov.assert_safe()


def test_job_stopping_after_a_line_that_exits_0_gives_no_marker(ov: Ovl):
    # stop.sh's scancel --signal=TERM --full reaches the step directly; a line that saves and exits 0 is not done,
    # although the job is still RUNNING (job.sbatch waits up to 240 s for its lanes)
    slog = bash_path(ov.root / "logs" / f"slurm-{JOB}.out")
    line = (f"printf '%s\\n' '2026-12-03T20:00:00Z signal received: no new line starts; TERM ...' >> '{slog}'; "
            "touch first; exit 0")
    ov.queue([line, "touch never"])
    r = ov.run(*ARGS)
    assert r.returncode == 4, ov.log()
    assert (ov.root / "first").exists() and not (ov.root / "never").exists()
    assert not ov.st("ovl.1.done").exists() and not ov.st("ovl.failed").exists()
    s = ov.status()
    assert (s["state"], s["line"]) == ("stopped", "1")
    assert f"line 1: job {JOB} is stopping (job.sbatch got a signal), exit 0 after" in ov.log()
    assert len(ov.sruns()) == 1
    ov.assert_safe()


def test_job_stopping_before_a_line_starts_no_new_step(ov: Ovl):
    # the signal line appears while line 1's post-step job check runs (line 1 had ended: it is done), so the
    # check before line 2 sees it: line 2 must not start a step in a job that ends within its grace
    slog = ov.root / "logs" / f"slurm-{JOB}.out"
    write(ov.stub / f"job_{JOB}.signal_when", bash_path(ov.root / "first") + "\n" + bash_path(slog) + "\n")
    ov.queue(["touch first", "touch second"])
    r = ov.run(*ARGS)
    assert r.returncode == 4, ov.log()
    assert "signal received" in slog.read_text()
    assert (ov.root / "first").exists() and not (ov.root / "second").exists()
    assert ov.st("ovl.1.done").exists() and not ov.st("ovl.2.done").exists()
    s = ov.status()
    assert (s["state"], s["line"], s["done"]) == ("stopped", "2", "1")
    assert f"job {JOB} is stopping (job.sbatch got a signal, logs/slurm-{JOB}.out): stopped before line 2" in ov.log()
    assert len(ov.sruns()) == 1
    ov.assert_safe()


def test_job_stopping_during_a_step_sends_term_and_gives_no_marker(ov: Ovl):
    line = "trap 'echo term >> term.txt; exit 0' TERM; touch up; for i in $(seq 300); do sleep 0.1; done; exit 1"
    ov.queue([line, "touch never"])
    p, pid = ov.start(*ARGS)
    try:
        wait_for(lambda: f"line 1 runs as step {JOB}.1" in ov.log(), what="the step id")
        ov.slurm_signal()  # the time limit's B:TERM@300 (or stop.sh) reached job.sbatch
        rc = p.wait(timeout=30)
    finally:
        stop(p)
    assert rc == 4, ov.log()
    assert (ov.root / "term.txt").read_text().split() == ["term"]
    assert ov.scancels() == [f"scancel --signal=TERM {JOB}.1"]
    assert not ov.st("ovl.1.done").exists() and not ov.st("ovl.failed").exists()
    assert not (ov.root / "never").exists()
    log = ov.log()
    assert f"job {JOB} is stopping (job.sbatch got a signal, logs/slurm-{JOB}.out): TERM to the step" in log
    assert f"line 1: job {JOB} is stopping (job.sbatch got a signal), exit 0 after" in log
    assert ov.status()["state"] == "stopped" and not ov.st("ovl.lock").exists()
    ov.assert_safe()


@pytest.mark.parametrize("sig", ["TERM", "INT"])
def test_term_is_forwarded_to_the_running_step(ov: Ovl, sig: str):
    # other steps of the job, among them a step_line.sh step and another overlap queue, must not be signalled;
    # line 1's finished step lingers in squeue (COMPLETING) and must not be taken for line 2's step either;
    # a row with our name but no <job>.<number> id is never taken for a step (scancel of a whole job = guard)
    write(ov.stub / f"steps_{JOB}.txt",
          f"{JOB}.batch batch\n{JOB} {STEP}\n{JOB}.7 uztts-{JTAG}-step\n{JOB}.9 uztts-other-step\n")
    write(ov.stub / "srun_keeps_steps", "")
    line = "trap 'echo term >> term.txt; exit 0' TERM; touch up; for i in $(seq 300); do sleep 0.1; done; exit 1"
    ov.queue(["true", line, "touch never"])
    p, pid = ov.start(*ARGS)
    try:
        wait_for(lambda: (ov.root / "up").exists() and (ov.stub / f"step_{JOB}.2.pid").exists(), what="line 2")
        wait_for(lambda: f"line 2 runs as step {JOB}.2" in ov.log(), what="the step id")
        t0 = time.monotonic()
        ov.signal(pid, sig)
        rc = p.wait(timeout=30)
    finally:
        stop(p)
    assert rc == 143, ov.log()
    assert time.monotonic() - t0 < 20
    assert (ov.root / "term.txt").read_text().split() == ["term"]  # the step's task got TERM, once
    assert ov.scancels() == [f"scancel --signal=TERM {JOB}.2"]
    assert ov.st("ovl.1.done").exists() and not ov.st("ovl.2.done").exists()  # exit 0 after TERM: no marker
    assert not (ov.root / "never").exists() and not ov.st("ovl.failed").exists()
    s = ov.status()
    assert (s["state"], s["line"], s["step"]) == ("stopped", "2", f"{JOB}.2")
    log = ov.log()
    assert f"TERM sent to step {JOB}.2 (scancel exit 0)" in log and "line 2 interrupted by TERM, exit 0" in log
    assert not ov.st("ovl.lock").exists()
    ov.assert_safe()


def test_term_grace_then_kill_for_a_step_that_ignores_term(ov: Ovl):
    ov.queue(["trap '' TERM; echo $$ > pid.txt; for i in $(seq 300); do sleep 0.1; done; touch survived",
              "touch never"])
    p, pid = ov.start(*ARGS, UZTTS_STEP_GRACE_S="1")
    try:
        wait_for(lambda: (ov.root / "pid.txt").exists() and (ov.root / "pid.txt").read_text().strip(),
                 what="the line's pid")
        wait_for(lambda: f"line 1 runs as step {JOB}.1" in ov.log(), what="the step id")
        t0 = time.monotonic()
        ov.signal(pid)
        rc = p.wait(timeout=30)
        elapsed = time.monotonic() - t0
    finally:
        stop(p)
    assert rc == 143, ov.log()
    assert elapsed < 15, elapsed
    assert ov.scancels() == [f"scancel --signal=TERM {JOB}.1", f"scancel --signal=KILL {JOB}.1"]
    assert "still there 1s after TERM: KILL" in ov.log()
    child = (ov.root / "pid.txt").read_text().strip()
    wait_for(lambda: not bash_ok(f"kill -0 {child} 2>/dev/null"), timeout=10, what="the line's process to die")
    assert not (ov.root / "survived").exists() and not (ov.root / "never").exists()
    assert not ov.st("ovl.1.done").exists()
    assert ov.status()["state"] == "stopped"
    ov.assert_safe()


def test_cpus_per_step_is_configurable(ov: Ovl):
    """UZTTS_OVL_CPUS sets srun -c for every line (default 8, see test_srun_argument_shape...)."""
    ov.queue(["true"])
    r = ov.run(*ARGS, UZTTS_OVL_CPUS="16")
    assert r.returncode == 0, ov.log()
    args = (ov.stub / "srun_args_1.txt").read_text(encoding="utf-8").splitlines()
    assert "-c16" in args and "-c8" not in args
    assert "-c16" in ov.log()


@pytest.mark.parametrize("bad", ["0", "33", "x", "8a", "-4", "100"])
def test_cpus_per_step_invalid_is_a_usage_error(ov: Ovl, bad: str):
    ov.queue(["touch ran.txt"])
    r = ov.run(*ARGS, UZTTS_OVL_CPUS=bad)
    assert r.returncode == 2, r.stdout + r.stderr
    assert not (ov.root / "ran.txt").exists()
