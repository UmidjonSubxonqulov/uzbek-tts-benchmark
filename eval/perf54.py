"""R3 perf54 (D-046 R3, eval/README.md R3 and section 7.1.9, D-053): RTF on the GPU and on the CPU (batch 1), peak
VRAM and parameter count of every system in the PREREG 5.4 tables, on a clean GPU with a frozen sentence list.

Commands (from the repo root):

    python -m eval.perf54 ids                       # login node, envs/eval: JSON and file lists only, no model
    python -m eval.perf54 plan-queue --out queues/perf54 [--smoke]
    <family env>/bin/python -m eval.perf54 run --system NAME --device {cuda,cpu} --out experiments/perf54/NAME/<dev>.json
    python -m eval.perf54 table --out results/metrics54/perf_table.json

Sentences (README R3): `data/tts_eval/perf54_ids.txt` = per TTS-Eval category the first 10 ids (sorted) among those
every PREREG 5.4 system synthesised without failure (so within F5's 30 s), 110 ids, plain lines. Warm-up:
`perf54_warmup_ids.txt` = the 11th such id of each category (11 ids, never timed). CPU set: the first id of each
category (11 ids). Both files' sha256 go into DECISIONS before measuring.

Measurement (one process per system and device, so CUDA memory and caches start empty):

- **The evaluation's own inference path.** Each system is rebuilt from the `synth.json` of its TTS-Eval synthesis
  (the one PREREG 5.4 scored): the same checkpoint (sha256 checked), vocoder, settings and per-utterance seed rule,
  through the recipe's own functions. The per-utterance calls copy the recipe's synthesis loop (the sha256 of each
  recipe file is recorded) and use the same seeds, so on the GPU the output should equal the evaluation's wav
  (`eval_check`).
- **Timed region** (README 7.1.9): `time.perf_counter` with `torch.cuda.synchronize()` at both ends, from the token
  ids (built on the device inside the region; F5's API takes the character list, so its char -> id lookup is inside)
  to the waveform at the model's native rate as a float32 array in host memory (README says "on the GPU": the
  device-to-host copy is inside, as in the evaluation): acoustic model, vocoder (Matcha's denoiser, F5's reference
  conditioning). The frontend (text -> ids) is timed separately (`frontend_s`). OmniVoice's API takes the text, so its
  region holds its
  own frontend and its CPU post-processing (silence removal, loudness normalisation, 0.1 s pads), exactly as the
  evaluation timed it; its RTF denominator is that post-processed output. Seeding happens just before the region.
  Prompts built once per run (the OmniVoice P1 clone prompt, the F5 reference loudness) are outside it, as in the
  evaluation. Resampling to 16 kHz is timed separately in pass 1; nothing is written to disk.
- **RTF** = sum of times / sum of native output seconds (corpus RTF) per pass. GPU: 11 warm-up sentences, then 3
  passes over the 110 ids; the reported value is the median pass. CPU: 1 warm-up sentence, then 1 pass over the 11
  CPU ids. Per-sentence RTF medians are kept too.
- **Threads.** `THREADS` intra-op threads; the process is pinned to that many distinct physical cores (preferably on
  the NUMA node of the lane's GPU) before torch is imported, on both devices. CPU runs hide the GPUs and run fp32: F5
  and OmniVoice run fp16 on the GPU, as in the evaluation; on the CPU, F5's own `inference_dtype` picks fp32 and
  OmniVoice is loaded in fp32 like upstream's evaluation scripts do off CUDA (its CLI would load fp16 even there).
- **Memory.** The CUDA cache left by loading (e.g. F5 reads its 2.7 GB training checkpoint onto the GPU) is released
  before the warm-up, so the warm-up sizes the allocator and the timed passes start warm. GPU:
  `max_memory_allocated` / `max_memory_reserved` over the timed passes (peaks set back to the current values after
  the warm-up; the weights stay allocated, so they are included), the allocation right after loading, and the largest
  memory nvidia-smi shows for our process (CUDA context included) in samples begun after the warm-up; the peaks before
  the timed passes (loading, prompt, warm-up) are kept separately. Host: peak RSS (VmHWM, set back to the current RSS
  through /proc/self/clear_refs after the warm-up) over the timed passes, which includes the pass-1 waveforms kept
  for the eval check, and the peak before them.
- **Parameters.** Unique parameter tensors of every module the run loads, per component with dtype ("all loaded
  modules"); those owned by modules entered while one warm-up sentence is synthesised (forward pre-hooks:
  "inference modules"; training-only parts such as the VITS posterior encoder drop out); and those entered while the
  per-run prompt is built (OmniVoice P1's tokenizer encoder), with the union of both.
- **Clean GPU.** A thread runs nvidia-smi (pinned to the job's other cores) every few seconds, from before the model
  is loaded to the end. Any compute process that is not ours, on any GPU, makes the run `contaminated`: the JSON is
  written with `clean: false` and the command exits 3, which stops the lane (README 7.1.9). `--allow-foreign` (smoke
  only) records the processes without failing.
- **Free cores.** Over the timed passes, the busy time of the pinned CPUs that is not this process's, plus the busy
  time of their hyperthread siblings, as a share of the cores' time (`cpu_share`, from /proc/stat and
  /proc/self/stat). Above `CPU_FOREIGN_MAX` the run is `contended`.
- **Invalid runs.** `contaminated` / `monitor_failed` exit 3 and `failures` (an empty or non-finite output) exit 1: the
  lane stops and no done-marker is written. `eval_mismatch` (GPU output differs from the evaluation's wav),
  `contended` and `unpinned` exit 0 (the lane goes on). None of them enters the table (`run_gates`). Re-measuring:
  submit the same queue under a new tag; each line keeps a valid record with the same lists and code at once and
  measures anything else again, archiving the old record under `_invalid/`; an `eval_mismatch` is measured again
  once only (`MAX_EVAL_MISMATCH_RERUNS`).

Output: one JSON per system and device with numbers and ids only (never text).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from eval.common import REPO_ROOT, EvalError, iter_jsonl, log, rel, sha256_file, utc_now, write_json

TOOL = "eval.perf54"
VERSION = 1
TTS_EVAL = Path("data") / "tts_eval" / "tts_eval_v1.jsonl"
TTS_EVAL_SHA256 = "0ea34e15087aad78a4e3ff8f6fffe92307f1809960dc773584ef250dbff772ca"
IDS_FILE = Path("data") / "tts_eval" / "perf54_ids.txt"
WARMUP_FILE = Path("data") / "tts_eval" / "perf54_warmup_ids.txt"
OUT_ROOT = Path("experiments") / "perf54"
SMOKE_ROOT = Path("experiments") / "perf54_smoke"
TABLE_OUT = Path("results") / "metrics54" / "perf_table.json"
PER_CATEGORY = 10           # README R3: the first 10 sorted ids per category
PASSES = {"cuda": 3, "cpu": 1}
N_WARMUP = {"cuda": 11, "cpu": 1}
THREADS = 8
MONITOR_S = {"cuda": 2.0, "cpu": 5.0}
MONITOR_MAX_ERRORS = 2      # failed nvidia-smi queries tolerated per run (or 5 % of the attempts, if more)
MONITOR_MAX_ERROR_FRAC = 0.05
CPU_FOREIGN_MAX = 0.10      # foreign CPU time on the measured cores (and their siblings) above this: "contended"
MAX_EVAL_MISMATCH_RERUNS = 1  # a GPU run whose outputs differ from the evaluation is measured again once, no more
EVAL_CLOSE = 1e-3           # max |perf - eval| (16 kHz float) at or below this counts as the same audio
EXIT_CONTAMINATED = 3
SMOKE = {"n_measure": 2, "n_warmup": 1, "passes": 1, "n_cpu": 1}

FAMILY_ENV = {"vits": "envs/vits", "matcha": "envs/matcha", "f5": "envs/f5", "omnivoice": "envs/trackc/omnivoice"}
SYNTH_MODEL = {"vits": "vits", "matcha": "matcha", "f5": "f5tts_v1_base", "omnivoice": "omnivoice"}
RECIPE_FILES = {"vits": ("recipes/m3m5_vits/synth.py", "recipes/m3m5_vits/models.py", "recipes/m3m5_vits/text.py"),
                "matcha": ("recipes/m4_matcha/synth.py", "recipes/m4_matcha/tokens.py", "recipes/m4_matcha/compat.py",
                           "recipes/vocoder_hifigan/model_io.py"),
                "f5": ("recipes/m6_f5/synth.py", "recipes/m6_f5/compat.py", "recipes/m6_f5/text.py"),
                "omnivoice": ("recipes/trackc/omnivoice_synth.py", "recipes/trackc/common.py",
                              "recipes/trackc/pins.py")}


class PerfError(EvalError):
    """A setup or consistency problem: the run stops before it measures anything wrong."""


# --------------------------------------------------------------------------------------------- systems

def _systems() -> dict[str, dict[str, str]]:
    """Every system of the PREREG 5.4 tables (D-048, D-050, D-052): family, architecture group, TTS-Eval folder."""
    out: dict[str, dict[str, str]] = {}

    def add(name: str, family: str, group: str, eval_dir: str | None = None) -> None:
        out[name] = {"family": family, "group": group,
                     "eval_dir": eval_dir or f"experiments/{name}/eval/tts_eval"}

    add("m3_vits_scratch_s1", "vits", "vits")
    add("m3_vits_scratch_eqsteps_s1", "vits", "vits", "experiments/m3_vits_scratch_s1/eval_eqsteps/tts_eval")
    add("m5_mms_ft_s1", "vits", "vits")
    add("trackc_mms_zeroshot", "vits", "vits")
    for variant, sizes in (("A", ("full",)), ("B", ("full", "10h", "2h")), ("C", ("full", "10h", "2h"))):
        for size in sizes:
            for seed in (1, 2, 3):
                add(f"m4_matcha_{variant}_{size}_s{seed}", "matcha", f"matcha_{variant}")
    for variant in ("B", "C"):
        for size in ("2h", "10h"):
            for seed in (1, 2, 3):
                add(f"m4_matcha_{variant}_{size}_s{seed}_init-usc", "matcha", f"matcha_{variant}")
    add("m6_f5_A_s1", "f5", "f5_A")
    add("m6_f5_Asyl_s1", "f5", "f5_Asyl")
    add("trackc_omnivoice_design", "omnivoice", "omnivoice_P0")
    add("trackc_omnivoice_fzref", "omnivoice", "omnivoice_P1")
    return out


SYSTEMS = _systems()
FAMILY_ORDER = ("vits", "matcha", "f5", "omnivoice")


def system_info(name: str) -> dict[str, str]:
    if name not in SYSTEMS:
        raise PerfError(f"unknown system {name!r} (known: the {len(SYSTEMS)} PREREG 5.4 systems)")
    return SYSTEMS[name]


def env_python(family: str) -> str:
    return f"{FAMILY_ENV[family]}/.venv/bin/python"


# --------------------------------------------------------------------------------------------- sentence lists

def read_tts_eval(root: Path = REPO_ROOT, check_sha: bool = True) -> list[dict[str, Any]]:
    path = Path(root) / TTS_EVAL
    if check_sha and sha256_file(path) != TTS_EVAL_SHA256:
        raise PerfError(f"{TTS_EVAL} sha256 differs from the frozen TTS-Eval v1 ({TTS_EVAL_SHA256[:12]})")
    rows = list(iter_jsonl(path))
    for r in rows:
        if not r.get("id") or not r.get("category") or r.get("text_norm") is None:
            raise PerfError(f"{TTS_EVAL}: a record lacks id / category / text_norm")
    if len({r["id"] for r in rows}) != len(rows):
        raise PerfError(f"{TTS_EVAL}: duplicate ids")
    return rows


def synth_ok_ids(eval_dir: Path) -> tuple[set[str], dict[str, Any]]:
    """Ids with a wav in `eval_dir` that its `synth.json` does not list as failures, and that synth.json."""
    sj = Path(eval_dir) / "synth.json"
    if not sj.is_file():
        raise PerfError(f"{sj} is missing")
    rec = json.loads(sj.read_text(encoding="utf-8"))
    fails = rec.get("failures") or {}
    failed = set(fails) if isinstance(fails, dict) else {f["id"] if isinstance(f, dict) else str(f) for f in fails}
    wavs = {p.name[:-4] for p in Path(eval_dir).glob("*.wav") if ".tmp" not in p.name}
    return wavs - failed, rec


def build_pool(root: Path = REPO_ROOT, rows: list[dict[str, Any]] | None = None,
               systems: Iterable[str] | None = None) -> dict[str, Any]:
    """TTS-Eval ids every system synthesised without failure (file order), with the missing count per system."""
    rows = read_tts_eval(root) if rows is None else rows
    all_ids = [r["id"] for r in rows]
    ok = set(all_ids)
    missing: dict[str, int] = {}
    for name in (SYSTEMS if systems is None else systems):
        good, rec = synth_ok_ids(Path(root) / system_info(name)["eval_dir"])
        if rec.get("texts_sha256") != TTS_EVAL_SHA256:
            raise PerfError(f"{name}: its TTS-Eval synthesis used texts {str(rec.get('texts_sha256'))[:12]}")
        missing[name] = len(set(all_ids) - good)
        ok &= good
    return {"ids": [u for u in all_ids if u in ok], "n_tts_eval": len(all_ids), "missing_per_system": missing}


def select_ids(pool: list[str], category: dict[str, str], per_category: int = PER_CATEGORY
               ) -> tuple[list[str], list[str]]:
    """(measured, warm-up): per category the first `per_category` pool ids in sorted order, and the next one."""
    by_cat: dict[str, list[str]] = {}
    for uid in pool:
        by_cat.setdefault(category[uid], []).append(uid)
    measured, warm = [], []
    for c in sorted(by_cat):
        ids = sorted(by_cat[c])
        if len(ids) < per_category + 1:
            raise PerfError(f"category {c} has only {len(ids)} usable ids")
        measured += ids[:per_category]
        warm.append(ids[per_category])
    return sorted(measured), sorted(warm)


def cpu_ids(measured: list[str], category: dict[str, str]) -> list[str]:
    """The CPU set: the first (sorted) measured id of each category."""
    first: dict[str, str] = {}
    for uid in sorted(measured):
        first.setdefault(category[uid], uid)
    return [first[c] for c in sorted(first)]


def ids_text(ids: list[str]) -> str:
    return "".join(f"{u}\n" for u in ids)


def read_id_file(path: Path) -> list[str]:
    """Plain ids, one per line (the format eval/README.md R3 fixes: no comments, sorted, unique)."""
    ids = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(set(ids)) != len(ids):
        raise PerfError(f"{path}: duplicate ids")
    if ids != sorted(ids):
        raise PerfError(f"{path}: ids are not sorted")
    return ids


def _write_frozen(path: Path, text: str, overwrite: bool) -> None:
    if path.exists() and path.read_text(encoding="utf-8") != text and not overwrite:
        raise PerfError(f"{path} exists with other content (a frozen list; --overwrite only before measuring)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def cmd_ids(args) -> int:
    root = Path(args.root)
    rows = read_tts_eval(root)
    category = {r["id"]: str(r["category"]) for r in rows}
    pool = build_pool(root, rows=rows)
    measured, warm = select_ids(pool["ids"], category)
    _write_frozen(root / IDS_FILE, ids_text(measured), args.overwrite)
    _write_frozen(root / WARMUP_FILE, ids_text(warm), args.overwrite)
    lengths = {r["id"]: len(str(r["text_norm"])) for r in rows}
    cpu = cpu_ids(measured, category)
    print(json.dumps({
        "ids_file": IDS_FILE.as_posix(), "ids_sha256": sha256_file(root / IDS_FILE), "n_ids": len(measured),
        "warmup_file": WARMUP_FILE.as_posix(), "warmup_sha256": sha256_file(root / WARMUP_FILE), "n_warmup": len(warm),
        "cpu_ids": cpu, "n_pool": len(pool["ids"]), "n_tts_eval": pool["n_tts_eval"],
        "missing_per_system": {k: v for k, v in pool["missing_per_system"].items() if v},
        "chars": {"measured": _stats([lengths[u] for u in measured]), "cpu": _stats([lengths[u] for u in cpu]),
                  "warmup": _stats([lengths[u] for u in warm]), "pool": _stats([lengths[u] for u in pool["ids"]])},
    }, indent=2))
    return 0


def _stats(xs: list[float]) -> dict[str, float] | None:
    if not xs:
        return None
    s = sorted(xs)
    return {"n": len(s), "mean": round(statistics.fmean(s), 9), "median": statistics.median(s),
            "p10": round(_pct(s, 10), 9), "p90": round(_pct(s, 90), 9), "min": s[0], "max": s[-1]}


def _pct(sorted_xs: list[float], p: float) -> float:
    """Linear-interpolation percentile (numpy's default) of a sorted list."""
    if len(sorted_xs) == 1:
        return float(sorted_xs[0])
    k = (len(sorted_xs) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return float(sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (k - lo))


# --------------------------------------------------------------------------------------------- threads

def _read_int(path: Path) -> int:
    return int(path.read_text().strip())


def _topology(cpu: int, sysfs: Path = Path("/sys/devices/system/cpu")) -> tuple[int, int]:
    base = sysfs / f"cpu{cpu}" / "topology"
    return _read_int(base / "physical_package_id"), _read_int(base / "core_id")


def parse_cpulist(text: str) -> set[int]:
    out: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def choose_cpus(n: int, allowed: Iterable[int], topo: Callable[[int], tuple[int, int]],
                prefer: set[int] | None = None) -> dict[str, Any]:
    """`n` logical CPUs on distinct physical cores: from the preferred set (the GPU's NUMA node) when it has `n`
    distinct allowed cores, else from the package with the most allowed cores; the lowest CPU of each core, cores in
    (package, core id) order. Falls back to sibling threads, then to other packages, when there are too few."""
    allowed = sorted(set(allowed))
    cores: dict[tuple[int, int], list[int]] = {}
    for c in allowed:
        cores.setdefault(topo(c), []).append(c)
    pref_cores = sorted(k for k, cpus in cores.items() if prefer and set(cpus) & prefer)
    if prefer and len(pref_cores) >= n:
        pool_cores, source = pref_cores, "gpu_numa_node"
    else:
        by_pkg: dict[int, list[tuple[int, int]]] = {}
        for k in cores:
            by_pkg.setdefault(k[0], []).append(k)
        pkg = sorted(by_pkg, key=lambda p: (-len(by_pkg[p]), p))[0]
        pool_cores, source = sorted(by_pkg[pkg]), f"package_{pkg}"
    chosen = [min(cores[k]) for k in pool_cores][:n]
    distinct = len(chosen) == n
    if not distinct:
        rest = [c for c in allowed if c not in chosen]
        chosen += rest[:n - len(chosen)]
    used_cores = {topo(c) for c in chosen}
    return {"chosen": sorted(chosen), "source": source, "distinct_cores": distinct,
            "packages": sorted({k[0] for k in used_cores}),
            # cores of the job not used by the measured threads (their hyperthread siblings excluded): nvidia-smi runs
            # there
            "others": [c for c in allowed if topo(c) not in used_cores], "n_allowed": len(allowed)}


def gpu_numa_cpus(visible: str | None, runner: Callable[[list[str]], str]) -> set[int] | None:
    """CPUs of the NUMA node of the lane's GPU (CUDA_VISIBLE_DEVICES index), or None."""
    if not visible or "," in visible or visible.startswith("GPU-"):
        return None
    try:
        out = runner(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"])
        bus = next((ln.split(",")[1].strip() for ln in out.splitlines()
                    if ln.strip() and ln.split(",")[0].strip() == visible.strip()), None)
        if not bus:
            return None
        bus = bus.lower()
        if bus.count(":") == 2 and len(bus.split(":")[0]) == 8:   # 00000000:17:00.0 -> 0000:17:00.0
            bus = bus[4:]
        node = _read_int(Path("/sys/bus/pci/devices") / bus / "numa_node")
        if node < 0:
            return None
        return parse_cpulist((Path("/sys/devices/system/node") / f"node{node}" / "cpulist").read_text())
    except Exception:  # noqa: BLE001 - a preference only
        return None


def explicit_cpus(n: int, cpus: list[int], allowed: Iterable[int], topo: Callable[[int], tuple[int, int]]
                  ) -> dict[str, Any]:
    """The smoke-only `--cpus` list (e.g. cores a foreign process does not use): n allowed CPUs, checked."""
    allowed = sorted(set(allowed))
    if len(cpus) != n or len(set(cpus)) != n or not set(cpus) <= set(allowed):
        raise PerfError(f"--cpus needs {n} distinct CPUs of this job's {len(allowed)} allowed ones")
    cores = {topo(c) for c in cpus}
    return {"chosen": sorted(cpus), "source": "explicit", "distinct_cores": len(cores) == n,
            "packages": sorted({k[0] for k in cores}), "others": [c for c in allowed if topo(c) not in cores],
            "n_allowed": len(allowed)}


def pin_threads(n: int, prefer: set[int] | None, cpus: list[int] | None = None) -> dict[str, Any]:
    """Pin this process to `n` cores and set the thread variables; must run before torch / numpy are imported."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)
    if not hasattr(os, "sched_getaffinity"):
        return {"pinned": False, "reason": "no sched_getaffinity on this platform", "others": []}
    try:
        info = explicit_cpus(n, cpus, os.sched_getaffinity(0), _topology) if cpus else \
            choose_cpus(n, os.sched_getaffinity(0), _topology, prefer)
    except (OSError, ValueError) as e:
        return {"pinned": False, "reason": f"topology unreadable: {type(e).__name__}", "others": []}
    os.sched_setaffinity(0, set(info["chosen"]))
    return {"pinned": True, **info}


# --------------------------------------------------------------------------------------------- monitor

def _nvsmi(cmd: list[str], prefix: list[str] | None = None) -> str:
    res = subprocess.run((prefix or []) + cmd, capture_output=True, text=True, timeout=30, check=False)
    if res.returncode != 0:
        raise RuntimeError("nvidia-smi failed")
    return res.stdout


APPS_QUERY = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
              "--format=csv,noheader,nounits"]
GPU_QUERY = ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,clocks.sm,temperature.gpu",
             "--format=csv,noheader,nounits"]


def parse_apps(text: str) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        if not line.strip() or "no running processes" in line.lower():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            raise ValueError("unexpected nvidia-smi compute-apps line")
        try:
            mem: float | None = float(parts[-1])
        except ValueError:
            mem = None
        rows.append({"gpu_uuid": parts[0], "pid": int(parts[1]),
                     "name": os.path.basename(",".join(parts[2:-1]).strip()), "mib": mem})
    return rows


def _num(x: str) -> float | None:
    try:
        return float(x)
    except ValueError:
        return None


def parse_gpus(text: str) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6:
            raise ValueError("unexpected nvidia-smi gpu line")
        rows.append({"index": int(p[0]), "uuid": p[1], "util": _num(p[2]), "mib": _num(p[3]), "sm_mhz": _num(p[4]),
                     "temp_c": _num(p[5])})
    return rows


class Monitor(threading.Thread):
    """nvidia-smi and the load average every `interval` s; see the module docstring ("Clean GPU")."""

    def __init__(self, interval: float, our_pid: int, our_gpu_uuid: str | None, other_cpus: list[int],
                 runner: Callable[[list[str]], str] | None = None, loadavg: Callable[[], float | None] | None = None):
        super().__init__(daemon=True)
        self.interval = float(interval)
        self.our_pid = int(our_pid)
        self.our_gpu = our_gpu_uuid
        self.prefix = ["taskset", "-c", ",".join(map(str, other_cpus))] \
            if other_cpus and shutil.which("taskset") else []
        self.runner = runner or (lambda cmd: _nvsmi(cmd, self.prefix))
        self.loadavg = loadavg or _loadavg
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.samples = 0
        self.errors = 0
        self.foreign: dict[tuple[str, int], dict[str, Any]] = {}
        self.own_seen = False
        self.own_mib_max: float | None = None             # whole process (loading included)
        self.own_mib_measure_max: float | None = None     # from the end of the warm-up (`measure` set) to the end
        self.measure = False
        self.load_max: float | None = None
        self.query_s_max = 0.0
        self.gpu: dict[str, dict[str, Any]] = {}
        self.t0 = time.time()

    def start_measure(self) -> None:
        """From now on our own nvidia-smi memory also counts as the measurement-phase value; one sample now."""
        with self.lock:
            self.measure = True
        self.sample()

    def sample(self) -> None:
        with self.lock:
            measuring = self.measure          # the phase when the query starts: a sample begun earlier never counts
        t = round(time.time() - self.t0, 1)
        q0 = time.perf_counter()
        try:
            apps = parse_apps(self.runner(APPS_QUERY))
            gpus = parse_gpus(self.runner(GPU_QUERY))
        except Exception:  # noqa: BLE001 - counted; a run with many query errors is not clean
            with self.lock:
                self.errors += 1
            return
        q = time.perf_counter() - q0
        la = self.loadavg()
        with self.lock:
            self.samples += 1
            self.query_s_max = max(self.query_s_max, q)
            for a in apps:
                if a["pid"] == self.our_pid and self.our_gpu is not None and a["gpu_uuid"] == self.our_gpu:
                    self.own_seen = True
                    if a["mib"] is not None:
                        self.own_mib_max = max(self.own_mib_max or 0.0, a["mib"])
                        if measuring:
                            self.own_mib_measure_max = max(self.own_mib_measure_max or 0.0, a["mib"])
                    continue
                f = self.foreign.setdefault((a["gpu_uuid"], a["pid"]), {
                    "gpu_uuid": a["gpu_uuid"], "pid": a["pid"], "name": a["name"], "first_s": t, "last_s": t,
                    "mib_max": a["mib"]})
                f["last_s"] = t
                if a["mib"] is not None:
                    f["mib_max"] = max(f["mib_max"] or 0.0, a["mib"])
            for g in gpus:
                s = self.gpu.setdefault(g["uuid"], {"index": g["index"], "util_max": None, "sm_mhz_min": None,
                                                    "sm_mhz_max": None, "temp_max": None, "mib_max": None})
                for key, val, fn in (("util_max", g["util"], max), ("sm_mhz_min", g["sm_mhz"], min),
                                     ("sm_mhz_max", g["sm_mhz"], max), ("temp_max", g["temp_c"], max),
                                     ("mib_max", g["mib"], max)):
                    if val is not None:
                        s[key] = val if s[key] is None else fn(s[key], val)
            if la is not None:
                self.load_max = la if self.load_max is None else max(self.load_max, la)

    def contaminated(self) -> bool:
        with self.lock:
            return bool(self.foreign)

    def run(self) -> None:
        while not self.stop_event.wait(self.interval):
            self.sample()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=60)
        self.sample()                                      # a last look at the end
        return self.summary()

    def summary(self) -> dict[str, Any]:
        cuda = self.our_gpu is not None
        with self.lock:
            # a rare failed query (timeout) is tolerated; a monitor that mostly fails is not a clean run
            errors_ok = self.errors <= max(MONITOR_MAX_ERRORS, MONITOR_MAX_ERROR_FRAC * (self.samples + self.errors))
            clean = self.samples > 0 and errors_ok and not self.foreign and (self.own_seen or not cuda)
            return {"clean": clean, "samples": self.samples, "errors": self.errors, "interval_s": self.interval,
                    "foreign": sorted(self.foreign.values(), key=lambda f: (f["gpu_uuid"], f["pid"])),
                    "own_pid_seen": self.own_seen if cuda else None, "own_mib_max": self.own_mib_max,
                    "own_mib_measure_max": self.own_mib_measure_max, "loadavg1_max": self.load_max,
                    "query_s_max": round(self.query_s_max, 3), "gpus": dict(self.gpu), "taskset": bool(self.prefix)}


def _loadavg() -> float | None:
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def gpu_uuid_of(visible: str | None, runner: Callable[[list[str]], str]) -> str | None:
    """UUID of the one GPU named by CUDA_VISIBLE_DEVICES (an index or a UUID)."""
    if not visible:
        return None
    v = [x.strip() for x in visible.split(",") if x.strip()]
    if len(v) != 1:
        raise PerfError(f"CUDA_VISIBLE_DEVICES={visible!r}: a perf run needs exactly one GPU")
    if v[0].startswith("GPU-"):
        return v[0]
    for g in parse_gpus(runner(GPU_QUERY)):
        if g["index"] == int(v[0]):
            return g["uuid"]
    raise PerfError(f"no GPU with index {v[0]}")


# --------------------------------------------------------------------------------------------- CPU contention

def proc_stat_cpus(cpus: set[int], path: Path = Path("/proc/stat")) -> dict[int, tuple[int, int]]:
    """{cpu: (busy, total)} jiffies from /proc/stat (idle and iowait count as not busy)."""
    out: dict[int, tuple[int, int]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("cpu") and line[3:4].isdigit():
            parts = line.split()
            n = int(parts[0][3:])
            if n in cpus:
                vals = [int(v) for v in parts[1:9]]
                idle = vals[3] + vals[4]
                out[n] = (sum(vals) - idle, sum(vals))
    return out


def self_cpu_ticks(path: Path = Path("/proc/self/stat")) -> int:
    """utime + stime of this process (all threads), in clock ticks (the /proc/stat unit)."""
    fields = path.read_text().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])           # fields 14 and 15 of proc(5)


def siblings_of(cpus: Iterable[int], sysfs: Path = Path("/sys/devices/system/cpu")) -> set[int]:
    out: set[int] = set()
    for c in cpus:
        out |= parse_cpulist((sysfs / f"cpu{c}" / "topology" / "thread_siblings_list").read_text())
    return out - set(cpus)


class CpuShare:
    """Foreign CPU time on the measured cores during the timed passes: busy time of our pinned CPUs that is not ours
    plus busy time of their hyperthread siblings (which share the physical cores), as a share of the cores' time.
    Our process only runs on its pinned CPUs, so busy(ours) - our own ticks is someone else's work."""

    def __init__(self, chosen: list[int]):
        self.chosen = set(chosen)
        try:
            self.sib = siblings_of(self.chosen)
            self.ok = bool(self.chosen)
        except (OSError, ValueError):
            self.sib, self.ok = set(), False

    def start(self) -> None:
        if self.ok:
            try:
                self.s0, self.p0 = proc_stat_cpus(self.chosen | self.sib), self_cpu_ticks()
            except (OSError, ValueError, IndexError):
                self.ok = False

    def stop(self) -> dict[str, Any] | None:
        if not self.ok:
            return None
        try:
            s1, p1 = proc_stat_cpus(self.chosen | self.sib), self_cpu_ticks()
        except (OSError, ValueError, IndexError):
            return None
        d = {c: (s1[c][0] - self.s0[c][0], s1[c][1] - self.s0[c][1]) for c in s1 if c in self.s0}
        cap = sum(d[c][1] for c in self.chosen if c in d)
        busy = sum(d[c][0] for c in self.chosen if c in d)
        sib_busy = sum(d[c][0] for c in self.sib if c in d)
        own = p1 - self.p0
        if cap <= 0:
            return None
        foreign = max(0, busy - own) + sib_busy
        return {"foreign_share": round(foreign / cap, 4), "own_share": round(own / cap, 4),
                "busy_share": round(busy / cap, 4), "sibling_busy_share": round(sib_busy / cap, 4),
                "cpus": sorted(self.chosen), "siblings": sorted(self.sib), "ticks": cap,
                "contended": foreign / cap > CPU_FOREIGN_MAX}


# --------------------------------------------------------------------------------------------- host memory

def proc_status_kib(key: str, path: Path = Path("/proc/self/status")) -> int | None:
    try:
        for line in path.read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def reset_hwm(path: Path = Path("/proc/self/clear_refs")) -> bool:
    """Reset VmHWM to the current RSS (Linux >= 4.0: write 5 to clear_refs)."""
    try:
        path.write_text("5")
        return True
    except OSError:
        return False


# --------------------------------------------------------------------------------------------- parameters

def _params(mod, recurse: bool = True) -> list[Any]:
    """`mod.parameters(recurse=...)`; objects that only offer `parameters()` (test fakes) count as leaves."""
    try:
        return list(mod.parameters(recurse=recurse))
    except TypeError:
        return list(mod.parameters()) if recurse else []


def _is_module(mod) -> bool:
    return all(hasattr(mod, a) for a in ("modules", "named_children", "register_forward_pre_hook"))


def count_params(components: dict[str, Any]) -> dict[str, Any]:
    """All loaded modules: unique parameter tensors per component (a tensor shared by two components counts once,
    in the first), the dtype split, and the top-level children of each component."""
    seen: set[int] = set()
    by: dict[str, int] = {}
    children: dict[str, dict[str, int]] = {}
    dtypes: dict[str, dict[str, int]] = {}
    for name, mod in components.items():
        n = 0
        dt: dict[str, int] = {}
        for p in _params(mod):
            if id(p) not in seen:
                seen.add(id(p))
                n += int(p.numel())
                k = str(getattr(p, "dtype", "unknown")).replace("torch.", "")
                dt[k] = dt.get(k, 0) + int(p.numel())
        by[name] = n
        dtypes[name] = dt
        ch: dict[str, int] = {}
        if _is_module(mod):
            for cname, cmod in mod.named_children():
                k = sum(int(p.numel()) for p in _params(cmod))
                if k:
                    ch[cname] = k
            direct = sum(int(p.numel()) for p in _params(mod, recurse=False))
            if direct:
                ch["(direct)"] = direct
        children[name] = ch
    return {"total": sum(by.values()), "by_component": by, "dtype": dtypes, "children": children}


def used_params(components: dict[str, Any], fn: Callable[[], Any], collect: dict[int, int] | None = None
                ) -> dict[str, Any]:
    """Inference modules: parameters directly owned by modules entered (forward pre-hook) while `fn()` runs
    (`collect`, if given, receives {id(param): numel} for unions). A component that is not a torch module cannot be
    hooked: it counts 0 and is listed under `not_hooked`."""
    entered: set[int] = set()
    mods = {id(m): m for comp in components.values() if _is_module(comp) for m in comp.modules()}
    handles = [m.register_forward_pre_hook(lambda mod, _inp: entered.add(id(mod))) for m in mods.values()]
    try:
        fn()
    finally:
        for h in handles:
            h.remove()
    seen: set[int] = set()
    by: dict[str, int] = {}
    for name, comp in components.items():
        n = 0
        if _is_module(comp):
            for m in comp.modules():
                if id(m) not in entered:
                    continue
                for p in _params(m, recurse=False):
                    if id(p) not in seen:
                        seen.add(id(p))
                        n += int(p.numel())
                        if collect is not None:
                            collect[id(p)] = int(p.numel())
        by[name] = n
    return {"total": sum(by.values()), "by_component": by, "modules_entered": len(entered & set(mods)),
            "modules_total": len(mods), "not_hooked": [n for n, c in components.items() if not _is_module(c)]}


# --------------------------------------------------------------------------------------------- adapters

class Adapter:
    """One family's inference rebuilt from the evaluation's synth.json: `prepare` is the frontend (text -> model
    input, timed separately), `infer` the timed region (model input -> native float32 waveform on the host)."""
    family = ""
    sr = 0
    frontend_in_region = False

    def __init__(self, system: str, synth: dict[str, Any], device: str, root: Path = REPO_ROOT):
        self.system, self.synth, self.device, self.root = system, synth, device, Path(root)
        self.seed_value = int((synth.get("params") or {}).get("seed", 1234))
        self.notes: dict[str, Any] = {}

    def load(self) -> None:
        raise NotImplementedError

    def prompt(self) -> None:
        """Per-run conditioning built once after loading (outside the timed region); only OmniVoice has one."""

    def components(self) -> dict[str, Any]:
        raise NotImplementedError

    def prepare(self, uid: str, text: str) -> Any:
        raise NotImplementedError

    def seed(self, uid: str) -> None:
        import torch

        from recipes.m4_matcha.synth import utterance_seed

        torch.manual_seed(utterance_seed(self.seed_value, uid))

    def infer(self, uid: str, inputs: Any):
        raise NotImplementedError

    def to_eval(self, wave):
        """The evaluation's 16 kHz audio (clipped) from a native waveform, for the eval check (never in the region)."""
        import numpy as np

        from recipes.m4_matcha.synth import resample

        return np.clip(resample(np.asarray(wave, dtype=np.float32), self.sr, 16000), -1.0, 1.0)

    def finish(self) -> dict[str, Any]:
        return {}

    def _path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else self.root / q

    def _check_sha(self, path: Path, want: str | None, what: str) -> str:
        got = sha256_file(path)
        if want is None or got != want:
            raise PerfError(f"{self.system}: {what} sha256 {got[:12]} != the evaluation's {str(want)[:12]}")
        return got


class VitsAdapter(Adapter):
    """recipes/m3m5_vits/synth.py `synthesize` (training checkpoint folder or from_pretrained folder, batch 1)."""
    family = "vits"
    sr = 16000

    def load(self) -> None:
        import torch

        from recipes.m3m5_vits import models as M

        M.quiet_transformers()
        self.dev = torch.device(self.device)
        p = self.synth["params"]
        if p.get("batch_size") != 1:
            raise PerfError(f"{self.system}: the evaluation did not use batch 1")
        self.model, info = M.inference_model(self._path(self.synth["ckpt"]), str(self.dev))
        if info.get("weights_sha256") != self.synth.get("weights_sha256") or not info.get("weights_sha256"):
            raise PerfError(f"{self.system}: weights sha256 differs from the evaluation's")
        self.model.noise_scale = p["noise_scale"]
        self.model.noise_scale_duration = p["noise_scale_duration"]
        self.model.speaking_rate = p["speaking_rate"]
        self.oov = p["oov"]
        self.notes = {"weights_sha256": info.get("weights_sha256"), "source": info.get("source"),
                      "global_step": info.get("global_step")}

    def components(self) -> dict[str, Any]:
        return {"vits": self.model}

    def prepare(self, uid: str, text: str) -> Any:
        from recipes.m3m5_vits.synth import text_ids

        ids, note = text_ids(text, self.oov)
        if note:
            raise PerfError(f"{self.system}: {uid}: characters dropped, the evaluation dropped none")
        return ids

    def infer(self, uid: str, inputs: Any):
        import torch

        x = torch.tensor([inputs], dtype=torch.long, device=self.dev)
        with torch.inference_mode():
            wav = self.model(input_ids=x, attention_mask=torch.ones_like(x)).waveform[0]
        return wav.float().cpu().numpy()

    def to_eval(self, wave):
        import numpy as np

        return np.clip(np.asarray(wave, dtype=np.float32), -1.0, 1.0)       # native 16 kHz, written as is


class MatchaAdapter(Adapter):
    """recipes/m4_matcha/synth.py `synthesize`: Matcha + the shared HiFi-GAN + the bias denoiser."""
    family = "matcha"
    sr = 22050

    def load(self) -> None:
        import torch

        from recipes.m4_matcha import compat
        from recipes.m4_matcha import synth as S
        from recipes.m4_matcha import tokens as T

        info = compat.prepare_matcha("auto")
        from matcha.hifigan.denoiser import Denoiser
        from matcha.models.matcha_tts import MatchaTTS

        from recipes.vocoder_hifigan.model_io import load_generator

        self.T = T
        self.dev = torch.device(self.device)
        p = self.synth["params"]
        ckpt, voc_path = self._path(self.synth["ckpt"]), self._path(self.synth["vocoder"])
        self._check_sha(ckpt, self.synth.get("ckpt_sha256"), "checkpoint")
        self._check_sha(voc_path, self.synth.get("vocoder_sha256"), "vocoder")
        ck = compat.torch_load_trusted(ckpt)
        ck_variant = S.variant_from_checkpoint(ck)
        del ck
        self.variant = self.synth["variant"]
        if ck_variant != self.variant:
            raise PerfError(f"{self.system}: checkpoint variant {ck_variant} != the evaluation's {self.variant}")
        if T.vocab_sha256(self.variant) != self.synth.get("vocab_sha256"):
            raise PerfError(f"{self.system}: vocab {self.variant} differs from the evaluation's")
        self.model = MatchaTTS.load_from_checkpoint(str(ckpt), map_location=self.dev, weights_only=False)
        self.model.eval()
        if int(self.model.n_vocab) != len(T.get_vocab(self.variant)):
            raise PerfError(f"{self.system}: n_vocab differs from vocab {self.variant}")
        self.voc, _h = load_generator(voc_path, self.dev)
        self.p = {k: p[k] for k in ("n_timesteps", "temperature", "length_scale", "denoiser_strength")}
        if p.get("denoiser_mode", "zeros") != "zeros":
            raise PerfError(f"{self.system}: unexpected denoiser mode")
        self.denoiser = Denoiser(self.voc, mode="zeros") if self.p["denoiser_strength"] > 0 else None
        self.notes = {"variant": self.variant, "ckpt_global_step": self.synth.get("ckpt_global_step"),
                      "mas_impl": info.get("mas_impl")}

    def components(self) -> dict[str, Any]:
        comps = {"matcha": self.model, "hifigan": self.voc}
        if self.denoiser is not None:
            comps["denoiser"] = self.denoiser
        return comps

    def prepare(self, uid: str, text: str) -> Any:
        T = self.T
        toks = T.token_string(text, self.variant).split(" ")
        return T.intersperse(T.encode_tokens(toks, self.variant), 0)

    def infer(self, uid: str, inputs: Any):
        import torch

        p, dev = self.p, self.dev
        x = torch.tensor(inputs, dtype=torch.long, device=dev)[None]
        x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=dev)
        with torch.inference_mode():
            output = self.model.synthesise(x, x_lengths, n_timesteps=p["n_timesteps"], temperature=p["temperature"],
                                           spks=None, length_scale=p["length_scale"])
            audio = self.voc(output["mel"]).clamp(-1, 1)
            if self.denoiser is not None:
                audio = self.denoiser(audio.squeeze(), strength=p["denoiser_strength"])
            audio = audio.float().cpu().squeeze().numpy()
        return audio


class F5Adapter(Adapter):
    """recipes/m6_f5/synth.py `synthesize` / `synthesize_items` (fixed durations, the fixed reference clip)."""
    family = "f5"
    sr = 24000

    def load(self) -> None:
        import torch

        from recipes.m6_f5 import compat
        from recipes.m6_f5 import synth as S
        from recipes.m6_f5 import text as TX
        from recipes.m6_f5.common import HOP, SAMPLE_RATE

        if SAMPLE_RATE != self.sr:
            raise PerfError("the F5 sample rate changed")
        compat.prepare_f5()
        self.S, self.TX = S, TX
        self.dev = torch.device(self.device)
        p = self.synth["params"]
        self.p = p
        ckpt, vocab = self._path(self.synth["ckpt"]), self._path(self.synth["vocab"])
        self._check_sha(ckpt, self.synth.get("ckpt_sha256"), "checkpoint")
        self._check_sha(vocab, self.synth.get("vocab_sha256"), "vocab")
        voc_dir = self._path(self.synth["vocoder"])
        voc_sha = self.synth.get("vocoder_sha256") or {}
        if set(voc_sha) != {"config.yaml", "pytorch_model.bin"}:
            raise PerfError(f"{self.system}: the evaluation's vocoder hashes are incomplete")
        for name, want in voc_sha.items():
            self._check_sha(voc_dir / name, want, f"vocoder {name}")
        self.model, meta = S.load_model(ckpt, vocab, weights=p["weights"], device=self.dev, dtype="auto")
        if self.dev.type == "cuda" and meta["dtype"] != p["dtype"]:
            raise PerfError(f"{self.system}: dtype {meta['dtype']} on the GPU, the evaluation used {p['dtype']}")
        run_meta = meta.get("uztts") or {}
        if run_meta.get("variant") != p["variant"]:
            raise PerfError(f"{self.system}: checkpoint variant differs from the evaluation's")
        self.variant = p["variant"]
        self.cmap = TX.char_map(TX.read_vocab(vocab))
        self.vocoder = compat.load_vocos(voc_dir, device=str(self.dev))
        ref = S.load_reference(self.root, p["ref_id"])
        if ref["audio_sha256"] != p["ref_audio_sha256"]:
            raise PerfError(f"{self.system}: the reference clip differs from the evaluation's")
        durations = S.plan_durations(S.read_items(self.root / TTS_EVAL), ref, speed=float(p["speed"]))
        if durations["sha256"] != p["durations_sha256"]:
            raise PerfError(f"{self.system}: the planned durations differ from the evaluation's")
        self.durations = durations["items"]
        # synthesize_items, before its loop: once per run, as in the evaluation
        self.refs = S.ref_strings(ref)
        audio = torch.from_numpy(ref["audio"]).float()[None]
        self.rms = float(torch.sqrt(torch.mean(torch.square(audio))))
        self.target_rms = float(p["target_rms"])
        if self.target_rms > 0 and self.rms < self.target_rms:
            audio = audio * self.target_rms / self.rms
        self.audio = audio.to(self.dev)
        self.ref_audio_len = ref["samples"] // HOP
        self.cond_frames = ref["samples"] // HOP + 1
        self.seed_u: int | None = None
        self.notes = {"variant": self.variant, "weights": p["weights"], "dtype": meta["dtype"],
                      "dtype_eval": p["dtype"], "ckpt_update": meta.get("update"), "nfe_step": p["nfe_step"]}
        del ref

    def components(self) -> dict[str, Any]:
        return {"cfm": self.model, "vocos": self.vocoder}

    def prepare(self, uid: str, text: str) -> Any:
        p = self.p
        dur = self.durations.get(uid)
        chars, err = self.S._check_item(uid, text, self.variant, self.refs, dur, self.cmap, float(p["max_total_s"]),
                                        self.cond_frames)
        if err:
            raise PerfError(f"{self.system}: {uid}: F5 item check failed ({err.split(':')[0]})")
        return chars, int(dur["total_frames"])

    def seed(self, uid: str) -> None:
        import torch

        from recipes.m6_f5.common import utterance_seed

        self.seed_u = utterance_seed(self.seed_value, uid)
        torch.manual_seed(self.seed_u)

    def infer(self, uid: str, inputs: Any):
        import torch

        p = self.p
        chars, total_frames = inputs
        with torch.inference_mode():
            generated, _ = self.model.sample(cond=self.audio, text=[chars], duration=total_frames,
                                             steps=int(p["nfe_step"]), cfg_strength=float(p["cfg_strength"]),
                                             sway_sampling_coef=float(p["sway_sampling_coef"]), seed=self.seed_u)
            generated = generated.to(torch.float32)
            generated = generated[:, self.ref_audio_len:, :].permute(0, 2, 1)
            wave = self.vocoder.decode(generated)
            if self.target_rms > 0 and self.rms < self.target_rms:
                wave = wave * self.rms / self.target_rms
            wave = wave.squeeze().float().cpu().numpy()
        return wave


class OmniVoiceAdapter(Adapter):
    """recipes/trackc/omnivoice_synth.py `synthesize` (prompt built once; `generate` takes the text)."""
    family = "omnivoice"
    sr = 24000
    frontend_in_region = True

    def load(self) -> None:
        from recipes.trackc import common as C
        from recipes.trackc import omnivoice_synth as OS
        from recipes.trackc import pins

        self.C, self.OS = C, OS
        system = self.synth.get("system")
        if system != self.system:
            raise PerfError(f"{self.system}: synth.json is of system {system}")
        sysdef = OS._check_system(system)
        cuda = self.device.startswith("cuda")
        dtype = pins.OMNIVOICE_CALL["dtype"] if cuda else "float32"
        self.model, info = OS.load(self.root / pins.OMNIVOICE_DIR, "cuda" if cuda else "cpu", dtype=dtype,
                                   verify="big")
        if info.get("model_files_sha256") != self.synth.get("model_files_sha256"):
            raise PerfError(f"{self.system}: model files differ from the evaluation's")
        OS.quiet_upstream()
        self.config = OS.gen_config()
        self.sysdef = sysdef
        self.notes = {"dtype": dtype, "dtype_eval": pins.OMNIVOICE_CALL["dtype"], "mode": sysdef["mode"],
                      "params_llm": info.get("params_llm"), "params_audio_tokenizer": info.get("params_audio_tokenizer"),
                      "attn_implementation": info.get("attn_implementation")}

    def prompt(self) -> None:
        """synthesize(): seed_all(seed), then build_voice (the P1 clone prompt runs the tokenizer's encoder once)."""
        self.C.seed_all(self.seed_value)
        self.voice, ref_prov = self.OS.build_voice(self.model, self.sysdef, self.root)
        params = self.OS.synth_params(self.sysdef, self.seed_value, ref_prov)
        diff = sorted(k for k in set(params) | set(self.synth["params"])
                      if params.get(k) != self.synth["params"].get(k))
        if diff:
            raise PerfError(f"{self.system}: settings differ from the evaluation's: {diff}")
        if getattr(self.model, "_asr_pipe", None) is not None:
            raise PerfError(f"{self.system}: the ASR pipeline was loaded")

    def components(self) -> dict[str, Any]:
        tok = getattr(self.model, "audio_tokenizer", None)
        if tok is None:
            return {"omnivoice": self.model}
        return {"audio_tokenizer": tok, "omnivoice": self.model}       # the tokenizer first: it is a submodule

    def prepare(self, uid: str, text: str) -> Any:
        return text                                       # generate() takes the text (frontend inside the region)

    def seed(self, uid: str) -> None:
        self.C.seed_all(self.C.utterance_seed(self.seed_value, uid))

    def infer(self, uid: str, inputs: Any):
        return self.OS.generate_one(self.model, inputs, self.voice, self.config)

    def to_eval(self, wave):
        y, _peak, _clipped = self.C.to_out(wave, self.sr, 16000)
        return y

    def finish(self) -> dict[str, Any]:
        if getattr(self.model, "_asr_pipe", None) is not None:
            raise PerfError(f"{self.system}: the ASR pipeline was loaded during the run")
        return {"asr_pipe_loaded": False}


ADAPTERS = {"vits": VitsAdapter, "matcha": MatchaAdapter, "f5": F5Adapter, "omnivoice": OmniVoiceAdapter}


# --------------------------------------------------------------------------------------------- measurement

def summarise_passes(rows: list[dict[str, Any]], passes: int) -> dict[str, Any]:
    """Corpus RTF per pass, the median pass, and per-sentence medians over passes."""
    per_pass = []
    for k in range(passes):
        r = [x for x in rows if x["pass"] == k]
        t = sum(x["time_s"] for x in r)
        a = sum(x["audio_s"] for x in r)
        per_pass.append({"pass": k, "n": len(r), "time_s": round(t, 6), "audio_s": round(a, 6),
                         "rtf": t / a if a > 0 else None, "frontend_s": round(sum(x["frontend_s"] for x in r), 6)})
    rtfs = [p["rtf"] for p in per_pass if p["rtf"] is not None]
    by_id: dict[str, list[dict[str, Any]]] = {}
    for x in rows:
        by_id.setdefault(x["id"], []).append(x)
    utt_rtf = [statistics.median(x["time_s"] / x["audio_s"] for x in v if x["audio_s"] > 0) for v in by_id.values()]
    utt_time = [statistics.median(x["time_s"] for x in v) for v in by_id.values()]
    return {"per_pass": per_pass,
            "rtf": statistics.median(rtfs) if rtfs else None,     # median pass (odd number of passes)
            "rtf_min": min(rtfs) if rtfs else None, "rtf_max": max(rtfs) if rtfs else None,
            "utt_rtf": _stats(utt_rtf), "utt_time_s": _stats(utt_time),
            "audio_s_per_pass": per_pass[0]["audio_s"] if per_pass else None,
            "frontend_s_per_pass": statistics.median(p["frontend_s"] for p in per_pass) if per_pass else None}


def eval_check(adapter: Adapter, waves: dict[str, Any], eval_dir: Path) -> dict[str, Any]:
    """Pass-1 output (resampled to 16 kHz as the evaluation did) against the evaluation's wav: length equality and
    max |difference|. Numbers only."""
    import numpy as np
    import soundfile as sf

    n_len, n_close, diffs, t_res = 0, 0, [], 0.0
    mism: list[str] = []
    for uid, wave in waves.items():
        t0 = time.perf_counter()
        y = adapter.to_eval(wave)
        t_res += time.perf_counter() - t0
        ref, sr = sf.read(str(Path(eval_dir) / f"{uid}.wav"), dtype="float32", always_2d=False)
        if sr != 16000:
            raise PerfError(f"{eval_dir}/{uid}.wav is not 16 kHz")
        if len(ref) == len(y):
            n_len += 1
            d = float(np.max(np.abs(ref - y))) if len(y) else 0.0
            diffs.append(d)
            if d <= EVAL_CLOSE:
                n_close += 1
        else:
            mism.append(uid)
    return {"n": len(waves), "n_len_equal": n_len, "n_close": n_close, "close_tol": EVAL_CLOSE,
            "max_abs_diff": _stats(diffs), "len_mismatch_ids": mism[:20], "resample_s_total": round(t_res, 6)}


def _env_info(torch, device: str) -> dict[str, Any]:
    import platform

    info: dict[str, Any] = {"python": platform.python_version(), "torch": torch.__version__,
                            "cuda_build": torch.version.cuda, "threads": torch.get_num_threads(),
                            "interop_threads": torch.get_num_interop_threads(),
                            "cpu_capability": getattr(torch.backends.cpu, "get_cpu_capability", lambda: None)(),
                            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                            "cudnn_benchmark": torch.backends.cudnn.benchmark,
                            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                            "float32_matmul_precision": torch.get_float32_matmul_precision()}
    try:
        info["cpu_model"] = next(ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                                 if ln.startswith("model name"))
    except (OSError, StopIteration):
        info["cpu_model"] = platform.processor() or None
    if device == "cuda":
        prop = torch.cuda.get_device_properties(0)
        info.update({"gpu": prop.name, "gpu_mem_gib": round(prop.total_memory / 2**30, 2),
                     "capability": f"{prop.major}.{prop.minor}"})
    return info


def quality_issues(r: dict[str, Any], device: str) -> list[str]:
    """Why a finished run cannot enter the table although it measured something (priority order):
    eval_mismatch (GPU: an output differs from the evaluation's wav), cpu_share_missing / contended (foreign CPU time
    on the measured cores), unpinned (not THREADS threads on distinct cores of the GPU's NUMA node)."""
    issues = []
    ec = r.get("eval_check") or {}
    if device == "cuda" and not (ec.get("n") == r.get("n_measured") and ec.get("n_len_equal") == ec.get("n")
                                 and ec.get("n_close") == ec.get("n")):
        issues.append("eval_mismatch")
    cs = r.get("cpu_share")
    if not cs:
        issues.append("cpu_share_missing")
    elif cs.get("contended") is not False:
        issues.append("contended")
    pin = r.get("threads_pin") or {}
    if (r.get("env") or {}).get("threads") != THREADS or pin.get("pinned") is not True \
            or pin.get("distinct_cores") is not True or pin.get("source") != "gpu_numa_node":
        issues.append("unpinned")
    return issues


def run_gates(r: dict[str, Any], device: str) -> list[str]:
    """Every check a run must pass to enter the table (D-053 §5-§6); [] = valid."""
    bad = [k for k, ok in (("status", r.get("status") == "done"), ("clean", r.get("clean") is True),
                           ("smoke", r.get("smoke") is False), ("version", r.get("version") == VERSION),
                           ("device", r.get("device") == device)) if not ok]
    return bad + quality_issues(r, device)


def _archive_dir(out: Path) -> Path:
    return Path(out).parent / "_invalid"


def _archive(out: Path) -> Path:
    """Move an earlier attempt to <out dir>/_invalid/<stem>.<UTC time>.json (every attempt is kept)."""
    d = _archive_dir(out)
    d.mkdir(parents=True, exist_ok=True)
    dest = d / f"{Path(out).stem}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    n = 1
    while dest.exists():
        n += 1
        dest = d / f"{Path(out).stem}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{n}.json"
    os.replace(out, dest)
    return dest


def _archived(out: Path, status: str) -> int:
    """How many archived attempts of `out` ended with `status`."""
    n = 0
    for p in _archive_dir(out).glob(f"{Path(out).stem}.*.json"):
        try:
            if json.loads(p.read_text(encoding="utf-8")).get("status") == status:
                n += 1
        except (OSError, ValueError):
            pass
    return n


def run_system(system: str, device: str, out: Path, *, root: Path = REPO_ROOT, ids_file: Path | None = None,
               warmup_file: Path | None = None, threads: int = THREADS, smoke: bool = False,
               allow_foreign: bool = False, overwrite: bool = False, cpus: list[int] | None = None,
               adapter_factory: Callable[..., Adapter] | None = None,
               monitor_factory: Callable[..., Monitor] | None = None,
               share_factory: Callable[[list[int]], Any] | None = None) -> tuple[dict[str, Any], int]:
    """Measure one system on one device; returns (record, exit code). The record is written to `out`.

    An existing record is kept (exit 0, nothing measured) only if it passes every table gate (`run_gates`) and was
    made with the same lists and code; a valid record made otherwise is refused. Anything else is archived under
    `<out dir>/_invalid/` and measured again, except an `eval_mismatch` that was already re-measured once
    (`MAX_EVAL_MISMATCH_RERUNS`): that one stays, and is reported without numbers (D-053)."""
    t_start = time.time()
    root = Path(root)
    info = system_info(system)
    family = info["family"]
    if device not in ("cuda", "cpu"):
        raise PerfError("--device must be cuda or cpu")
    out = Path(out)
    ids_path = Path(ids_file) if ids_file else root / IDS_FILE
    warm_path = Path(warmup_file) if warmup_file else root / WARMUP_FILE
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        same = (old.get("version"), old.get("ids_sha256"), old.get("warmup_sha256"), old.get("perf54_sha256"),
                old.get("system"), old.get("device"), bool(old.get("smoke"))) == \
            (VERSION, sha256_file(ids_path), sha256_file(warm_path), sha256_file(Path(__file__)), system, device, smoke)
        if not overwrite and not smoke:
            if same and not old.get("smoke") and not run_gates(old, device):
                log(f"perf54 {system} {device}: a valid measurement with the same lists and code exists, kept")
                return old, 0                             # a resumed queue line: nothing to do
            if not old.get("smoke") and not run_gates(old, device):
                raise PerfError(f"{out} holds a valid measurement made otherwise; use another --out or --overwrite")
            if same and old.get("status") == "eval_mismatch" and \
                    _archived(out, "eval_mismatch") >= MAX_EVAL_MISMATCH_RERUNS:
                log(f"perf54 {system} {device}: the re-measurement did not match the evaluation either; kept as "
                    "eval_mismatch (D-053: reported without numbers)")
                return old, 0
        _archive(out)                                     # every earlier attempt is kept under _invalid/
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    runner = (lambda cmd: _nvsmi(cmd)) if monitor_factory is None else (lambda cmd: "")
    our_gpu = gpu_uuid_of(visible, runner) if device == "cuda" and monitor_factory is None else None
    prefer = gpu_numa_cpus(visible, runner) if monitor_factory is None else None
    pin = pin_threads(threads, prefer, cpus)
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""           # hide the GPUs before torch is imported
    mon = (monitor_factory or Monitor)(MONITOR_S[device], os.getpid(), our_gpu, pin.get("others") or [])
    mon.sample()                                          # the state before anything is loaded
    rec: dict[str, Any] = {"kind": "perf54", "tool": TOOL, "version": VERSION, "system": system, "family": family,
                           "group": info["group"], "device": device, "smoke": smoke, "started_at": utc_now(),
                           "status": "running"}

    def finish(status: str, code: int, **extra: Any) -> tuple[dict[str, Any], int]:
        mon_summary = mon.stop()
        rec.update(extra)
        rec.update({"status": status, "monitor": mon_summary, "clean": bool(mon_summary["clean"]),
                    "finished_at": utc_now(), "wall_s": round(time.time() - t_start, 2)})
        if not mon_summary["clean"] and not allow_foreign and code == 0:
            rec["status"] = "contaminated" if mon_summary["foreign"] else "monitor_failed"
            code = EXIT_CONTAMINATED
        write_json(out, rec)
        return rec, code

    if mon.contaminated() and not allow_foreign:
        return finish("contaminated", EXIT_CONTAMINATED, note="a foreign GPU process before loading")
    mon.start()

    import torch

    torch.set_num_threads(threads)
    if device == "cuda" and not torch.cuda.is_available():
        raise PerfError("CUDA is not available")
    rows_tts = {r["id"]: r for r in read_tts_eval(root)}
    category = {u: str(r["category"]) for u, r in rows_tts.items()}
    measured = read_id_file(ids_path)
    warm = read_id_file(warm_path)
    if set(measured) & set(warm) or not set(measured) | set(warm) <= set(rows_tts):
        raise PerfError("the id lists overlap or name ids outside TTS-Eval")
    if device == "cpu":
        measured = cpu_ids(measured, category)
    n_warm, passes = N_WARMUP[device], PASSES[device]
    if smoke:
        measured = measured[:SMOKE["n_cpu"] if device == "cpu" else SMOKE["n_measure"]]
        n_warm, passes = SMOKE["n_warmup"], SMOKE["passes"]
    warm = warm[:n_warm]
    eval_dir = root / info["eval_dir"]
    synth_path = eval_dir / "synth.json"
    synth = json.loads(synth_path.read_text(encoding="utf-8"))
    if synth.get("model") != SYNTH_MODEL[family] or synth.get("texts_sha256") != TTS_EVAL_SHA256:
        raise PerfError(f"{system}: {rel(synth_path)} is not a {family} TTS-Eval synthesis")
    rec.update({"ids_file": rel(ids_path), "ids_sha256": sha256_file(ids_path), "warmup_file": rel(warm_path),
                "warmup_sha256": sha256_file(warm_path), "n_measured": len(measured), "n_warmup": len(warm),
                "passes": passes, "measured_ids": measured, "eval_synth": rel(synth_path),
                "eval_synth_sha256": sha256_file(synth_path), "threads_pin": pin,
                "recipe_sha256": {f: sha256_file(root / f) for f in RECIPE_FILES[family] if (root / f).is_file()},
                "perf54_sha256": sha256_file(Path(__file__)),
                "env_vars": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "HF_HUB_OFFLINE",
                                                            "CUDA_VISIBLE_DEVICES", "UZTTS_TAG", "UZTTS_JOB")},
                "env": _env_info(torch, device)})
    adapter = (adapter_factory or ADAPTERS[family])(system, synth, device, root)
    cuda = device == "cuda"

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    t0 = time.perf_counter()
    adapter.load()
    sync()
    rec["load_s"] = round(time.perf_counter() - t0, 3)
    rec["vram_static_gib"] = round(torch.cuda.memory_allocated() / 2**30, 4) if cuda else None
    comps = adapter.components()
    params = count_params(comps)

    def one(uid: str) -> Any:
        inputs = adapter.prepare(uid, rows_tts[uid]["text_norm"])
        adapter.seed(uid)
        return adapter.infer(uid, inputs)

    prompt_ids: dict[int, int] = {}
    utt_ids: dict[int, int] = {}
    t0 = time.perf_counter()
    params["inference_prompt"] = used_params(comps, adapter.prompt, prompt_ids)     # once per run (P1 clone prompt)
    sync()
    rec["prompt_s"] = round(time.perf_counter() - t0, 3)
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()          # drop the loading cache (e.g. F5's checkpoint) BEFORE the warm-up, so that
    params["inference"] = used_params(comps, lambda: one(warm[0]), utt_ids)         # the warm-up sizes the allocator
    params["inference_with_prompt"] = sum({**prompt_ids, **utt_ids}.values())
    for uid in warm[1:]:
        one(uid)
    sync()
    rec["params"] = params
    rec["vram_pre_measure_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 4) if cuda else None
    rec["rss_pre_measure_peak_mib"] = _mib(proc_status_kib("VmHWM"))
    gc.collect()
    if cuda:
        torch.cuda.reset_peak_memory_stats()          # no empty_cache here: the timed passes start warm
    rec["rss_hwm_reset"] = reset_hwm()
    mon.start_measure()
    share = (share_factory or CpuShare)(pin["chosen"]) if pin.get("pinned") else None
    if share is not None:
        share.start()

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    waves: dict[str, Any] = {}
    import numpy as np

    for k in range(passes):
        gc.collect()
        gc.disable()
        try:
            for uid in measured:
                f0 = time.perf_counter()
                inputs = adapter.prepare(uid, rows_tts[uid]["text_norm"])
                f1 = time.perf_counter()
                adapter.seed(uid)
                sync()
                s0 = time.perf_counter()
                wave = adapter.infer(uid, inputs)
                sync()
                s1 = time.perf_counter()
                a = np.asarray(wave)
                if a.size == 0 or not np.isfinite(a).all():
                    failures.append({"pass": k, "id": uid, "reason": "empty" if a.size == 0 else "non-finite"})
                    continue
                rows.append({"pass": k, "id": uid, "time_s": s1 - s0, "frontend_s": f1 - f0,
                             "samples": int(a.shape[-1]), "audio_s": a.shape[-1] / adapter.sr})
                if k == 0:
                    waves[uid] = a
                if not allow_foreign and mon.contaminated():
                    break
        finally:
            gc.enable()
        if not allow_foreign and mon.contaminated():
            break
    sync()
    rec["cpu_share"] = share.stop() if share is not None else None
    rec["vram_peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 4) if cuda else None
    rec["vram_peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 4) if cuda else None
    rec["rss_measure_peak_mib"] = _mib(proc_status_kib("VmHWM")) if rec["rss_hwm_reset"] else None
    rec.update(adapter.finish())
    rec["timing"] = summarise_passes(rows, passes)
    rec["utterances"] = [{**r, "time_s": round(r["time_s"], 6), "frontend_s": round(r["frontend_s"], 6),
                          "audio_s": round(r["audio_s"], 6)} for r in rows]
    rec["failures"] = failures
    rec["eval_check"] = eval_check(adapter, waves, eval_dir)
    rec["adapter"] = {"family": family, "native_sr": adapter.sr, "frontend_in_region": adapter.frontend_in_region,
                      **adapter.notes}
    if failures:                                          # a broken output: the lane stops (exit 1)
        return finish("failures", 1)
    issues = quality_issues({**rec, "clean": True}, device)
    rec["issues"] = issues
    # eval_mismatch / contended / unpinned keep exit 0 (the lane goes on) but never enter the table (run_gates)
    return finish(issues[0] if issues else "done", 0)


def _mib(kib: int | None) -> float | None:
    return round(kib / 1024, 1) if kib is not None else None


def cmd_run(args) -> int:
    cpus = [int(c) for c in args.cpus.split(",")] if args.cpus else None
    try:
        rec, code = run_system(args.system, args.device, Path(args.out), root=Path(args.root), threads=args.threads,
                               smoke=args.smoke, allow_foreign=args.allow_foreign, overwrite=args.overwrite,
                               cpus=cpus)
    except PerfError as e:
        log(f"perf54 {args.system} {args.device}: ERROR {e}")
        return 1
    t = rec.get("timing") or {}
    ec = rec.get("eval_check") or {}
    cs = rec.get("cpu_share") or {}
    log(f"perf54 {args.system} {args.device}: {rec['status']}, clean {rec.get('clean')}, rtf {t.get('rtf')}, "
        f"peak {rec.get('vram_peak_alloc_gib')} GiB, params {(rec.get('params') or {}).get('total')}, eval "
        f"{ec.get('n_len_equal')}/{ec.get('n_close')}/{ec.get('n')}, cpu foreign {cs.get('foreign_share')} "
        f"(contended {cs.get('contended')}) -> {args.out}")
    return code


# --------------------------------------------------------------------------------------------- queue

def plan_lines(smoke: bool = False, systems: Iterable[str] | None = None) -> list[str]:
    root = SMOKE_ROOT if smoke else OUT_ROOT
    names = list(systems or SYSTEMS)
    ordered = [s for fam in FAMILY_ORDER for s in names if SYSTEMS[s]["family"] == fam]
    lines = []
    for device in ("cuda", "cpu"):
        for s in ordered:
            fam = SYSTEMS[s]["family"]
            extra = " --smoke --allow-foreign" if smoke else ""
            lines.append(f"{env_python(fam)} -m eval.perf54 run --system {s} --device {device} "
                         f"--out {(root / s / (device + '.json')).as_posix()}{extra}")
    return lines


SMOKE_SYSTEMS = ("m3_vits_scratch_s1", "m3_vits_scratch_eqsteps_s1", "m5_mms_ft_s1", "trackc_mms_zeroshot",
                 "m4_matcha_A_full_s1", "m4_matcha_B_full_s1", "m4_matcha_C_full_s1", "m4_matcha_B_2h_s1_init-usc",
                 "m6_f5_A_s1", "m6_f5_Asyl_s1", "trackc_omnivoice_design", "trackc_omnivoice_fzref")


def cmd_plan_queue(args) -> int:
    smoke = bool(args.smoke)
    lines = plan_lines(smoke, SMOKE_SYSTEMS if smoke else None)
    if smoke:
        head = ["# R3 perf54 SMOKE (D-053): correctness of every adapter on GPU and CPU with 2 / 1 sentences; the",
                "# timings are not used. Relaxed check allowed (D-038): results do not depend on speed.",
                "#   UZTTS_FOREIGN_GPU_OK_MIB=2000 bash tools/cluster/submit.sh perf54smoke queues/perf54_smoke "
                "--time 0-01:30:00"]
    else:
        head = ["# R3 perf54 (D-046 R3, D-053): clean-GPU RTF / VRAM / parameters of every PREREG 5.4 system, GPU then",
                "# CPU, one lane (the other GPU idle). STRICT check only (no UZTTS_FOREIGN_GPU_OK_MIB). A foreign GPU",
                "# process exits 3 (contaminated) and stops the lane.",
                "#   bash tools/cluster/submit.sh perf54 queues/perf54 --time 0-06:00:00"]
    text = "\n".join(head + lines) + "\n"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gpu0.txt").write_bytes(text.encode("utf-8"))
    if (out / "gpu1.txt").exists():
        raise PerfError(f"{out}/gpu1.txt exists: perf54 runs one lane only")
    print(f"{out}/gpu0.txt: {len(lines)} lines")
    return 0


# --------------------------------------------------------------------------------------------- table

def build_table(root: Path = REPO_ROOT, out_root: Path = OUT_ROOT, expect_ids_sha256: str | None = None,
                expect_warmup_sha256: str | None = None, expect_perf_sha256: str | None = None) -> dict[str, Any]:
    """results/metrics54/perf_table.json: one row per system and device from the valid runs (`run_gates`, the frozen
    list sha256s and, if given, the eval/perf54.py sha256 recorded in D-053), the groups (architecture: median / min /
    max over its systems) and the checks. Any other run is listed under `problems` and never enters a row; the table
    is `complete` only when all 82 rows are valid and made with one code version."""
    rows: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    code: dict[tuple[str, str], set] = {(f, k): set() for f in FAMILY_ORDER for k in ("perf54", "recipes")}
    ids_sha = expect_ids_sha256 or sha256_file(Path(root) / IDS_FILE)
    warm_sha = expect_warmup_sha256 or sha256_file(Path(root) / WARMUP_FILE)
    for name, info in SYSTEMS.items():
        row: dict[str, Any] = {"family": info["family"], "group": info["group"]}
        for device in ("cuda", "cpu"):
            path = Path(root) / out_root / name / f"{device}.json"
            r = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            if r is None:
                problems.append(f"{name}/{device}: missing")
                continue
            bad = run_gates(r, device) + [k for k, ok in (
                ("ids", r.get("ids_sha256") == ids_sha), ("warmup", r.get("warmup_sha256") == warm_sha),
                ("system", r.get("system") == name),
                ("perf54_sha", expect_perf_sha256 is None or r.get("perf54_sha256") == expect_perf_sha256)) if not ok]
            if bad:
                problems.append(f"{name}/{device}: {','.join(bad)}")
                continue
            t = r["timing"]
            ec = r["eval_check"]
            cs = r["cpu_share"]
            pin = r["threads_pin"]
            code[(info["family"], "perf54")].add(r.get("perf54_sha256"))
            code[(info["family"], "recipes")].add(json.dumps(r.get("recipe_sha256"), sort_keys=True))
            row[device] = {
                "rtf": t["rtf"], "rtf_min": t["rtf_min"], "rtf_max": t["rtf_max"],
                "utt_rtf_median": (t["utt_rtf"] or {}).get("median"),
                "utt_time_s_median": (t["utt_time_s"] or {}).get("median"),
                "audio_s_per_pass": t["audio_s_per_pass"], "frontend_s_per_pass": t["frontend_s_per_pass"],
                "n_measured": r["n_measured"], "passes": r["passes"],
                "vram_peak_alloc_gib": r.get("vram_peak_alloc_gib"),
                "vram_peak_reserved_gib": r.get("vram_peak_reserved_gib"),
                "vram_static_gib": r.get("vram_static_gib"),
                "vram_nvsmi_mib": (r.get("monitor") or {}).get("own_mib_measure_max"),
                "vram_nvsmi_mib_process_max": (r.get("monitor") or {}).get("own_mib_max"),
                "rss_measure_peak_mib": r.get("rss_measure_peak_mib"),
                "params_total": r["params"]["total"], "params_inference": r["params"]["inference"]["total"],
                "params_inference_with_prompt": r["params"].get("inference_with_prompt"),
                "params_by_component": r["params"]["by_component"], "dtype": r["params"]["dtype"],
                "eval_len_equal": f"{ec['n_len_equal']}/{ec['n']}", "eval_close": f"{ec['n_close']}/{ec['n']}",
                "threads": r["env"]["threads"], "pinned_cpus": pin.get("chosen"), "pin_source": pin.get("source"),
                "loadavg1_max": r["monitor"].get("loadavg1_max"),
                "cpu_foreign_share": cs["foreign_share"],
                "sha256": sha256_file(path)}
        rows[name] = row
    perf_code = set().union(*(v for (f, k), v in code.items() if k == "perf54"))
    if len(perf_code) > 1:
        problems.append(f"runs made with {len(perf_code)} versions of eval/perf54.py")
    for (fam, kind), v in code.items():
        if kind == "recipes" and len(v) > 1:
            problems.append(f"{fam}: runs made with {len(v)} versions of the recipe files")
    groups: dict[str, dict[str, Any]] = {}
    for g in sorted({i["group"] for i in SYSTEMS.values()}):
        members = [n for n, i in SYSTEMS.items() if i["group"] == g]
        entry: dict[str, Any] = {"systems": members}
        for device in ("cuda", "cpu"):
            for key in ("rtf", "utt_time_s_median", "vram_peak_alloc_gib", "params_total", "params_inference"):
                vals = [rows[n][device][key] for n in members if device in rows[n] and rows[n][device][key] is not None]
                if vals:
                    entry[f"{device}_{key}"] = {"n": len(vals), "median": statistics.median(vals), "min": min(vals),
                                                "max": max(vals)}
        groups[g] = entry
    return {"kind": "perf54_table", "tool": TOOL, "version": VERSION, "generated_at": utc_now(),
            "ids_sha256": ids_sha, "warmup_sha256": warm_sha, "perf54_sha256_expected": expect_perf_sha256,
            "perf54_sha256_seen": sorted(x for x in set().union(*(v for (f, k), v in code.items() if k == "perf54")) if x),
            "n_systems": len(SYSTEMS),
            "complete": not problems, "problems": problems, "rows": rows, "groups": groups,
            "notes": ["RTF = sum of times / sum of native output seconds; GPU value = median of 3 passes over the 110 "
                      "ids after 11 warm-up sentences; CPU value = 1 pass over the 11 CPU ids after 1 warm-up.",
                      "Timed region: token ids to the native-rate waveform in host memory (README 7.1.9); OmniVoice "
                      "includes its frontend and CPU post-processing (its API takes text), as in the evaluation.",
                      "A GPU run enters a row only if every measured output equals the evaluation's wav (same length, "
                      f"max |diff| <= {EVAL_CLOSE} after the evaluation's resampling): the timed path is the scored one.",
                      f"A run enters a row only if the foreign CPU time on its pinned cores (and their hyperthread "
                      f"siblings) stayed at or below {CPU_FOREIGN_MAX:.0%} of the cores' time during the timed passes.",
                      "vram_nvsmi_mib = nvidia-smi memory of the process from the end of the warm-up (CUDA context "
                      "included); the loading peak is vram_nvsmi_mib_process_max.",
                      "Within an architecture group the parameter count is fixed; RTF differs only through output "
                      "length and run-to-run noise."]}


def cmd_table(args) -> int:
    table = build_table(Path(args.root), Path(args.runs), args.ids_sha256, args.warmup_sha256, args.perf_sha256)
    write_json(Path(args.out), table)
    print(json.dumps({"out": args.out, "complete": table["complete"], "problems": table["problems"][:20]}, indent=2))
    return 0 if table["complete"] else 1


# --------------------------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m eval.perf54", description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(REPO_ROOT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ids", help="write the frozen sentence lists (login node, JSON only)")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("plan-queue")
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    p.add_argument("--device", required=True, choices=("cuda", "cpu"))
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=THREADS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--allow-foreign", action="store_true", help="smoke only: record foreign GPU processes")
    p.add_argument("--cpus", help="smoke only: comma-separated CPUs to pin (e.g. cores a foreign process leaves free)")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("table")
    p.add_argument("--runs", default=str(OUT_ROOT))
    p.add_argument("--out", default=str(TABLE_OUT))
    p.add_argument("--ids-sha256")
    p.add_argument("--warmup-sha256")
    p.add_argument("--perf-sha256", help="the eval/perf54.py sha256 recorded in D-053 (rows made otherwise are excluded)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "run" and (args.allow_foreign or args.cpus) and not args.smoke:
        ap.error("--allow-foreign and --cpus are for --smoke runs only")
    try:
        return {"ids": cmd_ids, "plan-queue": cmd_plan_queue, "run": cmd_run, "table": cmd_table}[args.cmd](args)
    except PerfError as e:
        log(f"perf54: ERROR {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
