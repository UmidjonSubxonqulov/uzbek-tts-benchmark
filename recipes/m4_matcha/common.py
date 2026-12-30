"""Shared helpers of the Track A recipes: paths, hashing, run ids, run.json sessions, checkpoint discovery.

Standard library only, so it imports on the laptop without torch. The HiFi-GAN recipe imports it too.
Logs and run.json never contain transcript text (FeruzaSpeech licence): only ids, counts and hashes.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

# Matcha-TTS source pinned for the whole benchmark: PyPI matcha-tts 0.0.7.2 == this commit (no git tag exists).
MATCHA_COMMIT = "289ef5157814b567400e26ed43b4d708d06a5cf6"
MATCHA_VERSION = "0.0.7.2"
MATCHA_TARBALL_URL = f"https://codeload.github.com/shivammehta25/Matcha-TTS/tar.gz/{MATCHA_COMMIT}"
# jik876/hifi-gan HEAD (the repository is frozen since 2020-12-02).
HIFIGAN_COMMIT = "4769534d45265d52a904b850da5a622601885777"

VARIANTS = ("A", "B", "C")
MANIFEST_DIR = "data/manifests"
SUBSET_MANIFESTS = {
    "full": "feruza_train.jsonl",
    "10h": "feruza_train_10h.jsonl",
    "2h": "feruza_train_2h.jsonl",
    "usc": "usc_pretrain.jsonl",
}
VAL_MANIFEST = "feruza_val.jsonl"
SUBSETS = tuple(SUBSET_MANIFESTS)

# Exit code used when a run stops on SIGTERM after saving its checkpoint (128 + 15, as the queue runner expects).
EXIT_TERMINATED = 143

_RUN_ID_RE = re.compile(r"^m4_matcha_(?P<variant>[ABC])_(?P<subset>full|10h|2h|usc)_s(?P<seed>\d+)(?:_init-(?P<init>[A-Za-z0-9.-]+))?$")


class RecipeError(RuntimeError):
    """A configuration or data problem that rerunning the same command cannot fix."""


# --------------------------------------------------------------------------------------------- time / logging

def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def parse_utc(stamp: str) -> _dt.datetime:
    return _dt.datetime.fromisoformat(stamp)


def log(msg: str) -> None:
    stamp = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"{stamp} {msg}", flush=True)


# --------------------------------------------------------------------------------------------- run ids

def run_id(variant: str, subset: str, seed: int, init_tag: str | None = None) -> str:
    """`m4_matcha_<variant>_<subset>_s<seed>` (CONTRACTS 4.1).

    A run initialised from another checkpoint (`--init`, e.g. RQ4b USC pretraining) appends `_init-<tag>` so it
    never collides with the from-scratch run of the same variant / subset / seed.
    """
    if variant not in VARIANTS:
        raise RecipeError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if subset not in SUBSETS:
        raise RecipeError(f"subset must be one of {SUBSETS}, got {subset!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise RecipeError(f"seed must be a non-negative int, got {seed!r}")
    rid = f"m4_matcha_{variant}_{subset}_s{seed}"
    if init_tag:
        if not re.fullmatch(r"[A-Za-z0-9.-]+", init_tag):
            raise RecipeError(f"init tag must match [A-Za-z0-9.-]+, got {init_tag!r}")
        rid += f"_init-{init_tag}"
    return rid


def parse_run_id(rid: str) -> dict[str, Any] | None:
    m = _RUN_ID_RE.match(rid)
    if not m:
        return None
    d = m.groupdict()
    return {"variant": d["variant"], "subset": d["subset"], "seed": int(d["seed"]), "init": d["init"]}


# --------------------------------------------------------------------------------------------- files / hashing

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_lines(lines: Iterable[str]) -> str:
    """sha256 of the lines joined with LF plus a final LF (the bytes of the file one line per entry)."""
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _tmp(path: Path) -> Path:
    return path.with_name(f"{path.name}.tmp{os.getpid()}")


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def drop_keys(tree: dict[str, Any], dotted: Iterable[str]) -> dict[str, Any]:
    """Deep copy of a nested dict without the given dotted keys (missing keys are ignored)."""
    out = json.loads(json.dumps(tree, default=str))
    for key in dotted:
        parts = key.split(".")
        node = out
        for p in parts[:-1]:
            node = node.get(p) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    return out


def config_hash(tree: dict[str, Any], exclude: Iterable[str] = ()) -> str:
    return sha256_text(canonical_json(drop_keys(tree, exclude)))


# --------------------------------------------------------------------------------------------- provenance

def git_commit(root: Path = REPO_ROOT) -> dict[str, Any] | None:
    """`{"commit", "dirty"}` of the repo, or None if git or the repository is not available (cluster copy)."""
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=20, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return None
    return {"commit": commit, "dirty": bool(status.strip())}


def host_info() -> dict[str, Any]:
    return {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "platform": sys.platform,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "queue_tag": os.environ.get("UZTTS_TAG"),
        "queue_lane": os.environ.get("UZTTS_LANE"),
    }


def env_lock_sha256(root: Path = REPO_ROOT) -> str | None:
    lock = Path(root) / "envs" / "matcha" / "requirements.lock"
    return sha256_file(lock) if lock.is_file() else None


# --------------------------------------------------------------------------------------------- run.json sessions

class RunJson:
    """`<run_dir>/run.json`: static run facts plus one entry per training session (job) of a resumable run.

    `gpu_hours` is the sum of session wall times (every session uses exactly one GPU).
    """

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "run.json"
        self.data: dict[str, Any] = read_json(self.path, default=None) or {}

    def exists(self) -> bool:
        return self.path.is_file()

    def save(self) -> None:
        write_json(self.path, self.data)

    def start_session(self, static: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        """Merge `static` facts (first session sets `created_at`) and append a running session."""
        if not self.data:
            self.data = {"created_at": utc_now()}
        self.data.update(static)
        sessions = self.data.setdefault("sessions", [])
        # A session that is still "running" belongs to a process that died without cleanup (KILL, node failure).
        for s in sessions:
            if s.get("status") == "running":
                s["status"] = "lost"
        entry = {"start": utc_now(), "end": None, "status": "running", **host_info(), **session}
        sessions.append(entry)
        self.data["status"] = "running"
        self.save()
        return entry

    def finish_session(self, status: str, **extra: Any) -> None:
        sessions = self.data.get("sessions") or []
        if not sessions:
            raise RecipeError("finish_session without start_session")
        cur = sessions[-1]
        cur["end"] = utc_now()
        cur["status"] = status
        cur.update(extra)
        self.data["status"] = status
        if "end_step" in extra and extra["end_step"] is not None:
            self.data["steps"] = extra["end_step"]
        self.data["gpu_hours"] = round(self.gpu_hours(), 4)
        self.save()

    def gpu_hours(self) -> float:
        total = 0.0
        for s in self.data.get("sessions") or []:
            if s.get("start") and s.get("end"):
                total += (parse_utc(s["end"]) - parse_utc(s["start"])).total_seconds() / 3600.0
        return total


def check_resume_consistency(previous: dict[str, Any], current: dict[str, Any], keys: Iterable[str]) -> list[str]:
    """Names of `keys` whose value differs between a previous run.json and the current session's facts."""
    diffs = []
    for k in keys:
        if k in previous and previous.get(k) != current.get(k):
            diffs.append(k)
    return diffs


# --------------------------------------------------------------------------------------------- budgets

def steps_for_budget(it_per_s: float, hours: float, ckpt_every: int, safety: float = 0.85,
                     fixed_s: float = 0.0) -> int:
    """`--max-steps` for a GPU-hour budget: (hours x 3600 x safety - fixed_s) x it/s, rounded DOWN to a multiple of
    the checkpoint interval (at least one interval). `it_per_s` must already include the per-epoch and
    validation costs (`effective_sec_per_step`); `fixed_s` is the one-off start-up time of a job."""
    if not (it_per_s > 0 and hours > 0 and ckpt_every > 0 and 0 < safety <= 1 and fixed_s >= 0):
        raise RecipeError("it_per_s, hours, ckpt_every must be positive, fixed_s >= 0 and 0 < safety <= 1")
    steps = int(it_per_s * max(0.0, hours * 3600.0 * safety - fixed_s))
    return max(ckpt_every, (steps // ckpt_every) * ckpt_every)


def effective_sec_per_step(sec_per_step: float, *, steps_per_epoch: float | None = None,
                           epoch_overhead_s: float = 0.0, val_s: float = 0.0,
                           val_every_steps: float | None = None) -> float:
    """Wall seconds per optimizer step of a real run: the steady-state step time, plus the per-epoch overhead spread
    over the epoch's steps, plus one validation's cost spread over the steps between validations."""
    if not sec_per_step or sec_per_step <= 0:
        raise RecipeError("sec_per_step must be positive")
    eff = float(sec_per_step)
    if steps_per_epoch:
        eff += max(0.0, float(epoch_overhead_s or 0.0)) / float(steps_per_epoch)
    if val_every_steps:
        eff += max(0.0, float(val_s or 0.0)) / float(val_every_steps)
    return eff


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


class StepTimer:
    """Wall-clock model of a training loop, for GPU-hour budgets (standard library only).

    The loop reports `fit_start()`, `epoch_start()`, `batch_start(size)`, `batch_end()`, `validation(seconds=None,
    items=None)` (after the batch it follows) and `fit_end()`. `summary()` splits the wall time into:
    - `sec_per_step`: the steady-state seconds per step inside an epoch, i.e. the mean interval between consecutive
      batch starts of one epoch. It includes compute, data-loading waits and logging. These intervals never contain
      the epoch's last batch (the only one that can be partial) and never contain a validation;
    - `epoch_overhead_s`: the mean time of a complete epoch without validation beyond steps x sec_per_step
      (dataloader worker start-up, first-batch wait, the last batch, epoch-end hooks);
    - `val_epoch_overhead_s`: the same for epochs that validated, and `val_overhead_s`, their difference: the cost of
      one validation including its dataloader start-up and any work in validation-end hooks;
    - `val_sec_per_item`: from directly timed validations (`validation(seconds, items)`), when the loop can time
      them itself;
    - `startup_s`: fit start to the first epoch (setup, sanity check, a step-0 validation).
    The first `warmup` global steps and every epoch that contains one of them are excluded; so is the last epoch,
    which may be incomplete. With `warmup` or fewer steps in total nothing is excluded (tiny test runs).
    """

    def __init__(self, warmup: int = 20, clock=None):
        import time

        self.warmup = int(warmup)
        self.clock = clock or time.perf_counter
        self.t_fit_start: float | None = None
        self.t_fit_end: float | None = None
        self.epochs: list[dict[str, Any]] = []
        self.direct_val: list[tuple[float, int | None]] = []
        self.n_steps = 0

    def fit_start(self) -> None:
        self.t_fit_start = self.clock()

    def epoch_start(self) -> None:
        self.epochs.append({"t0": self.clock(), "starts": [], "ends": [], "sizes": [], "first_step": self.n_steps,
                            "n_val": 0, "val_after": set()})

    def batch_start(self, size: int = 0) -> None:
        if not self.epochs:
            self.epoch_start()
        ep = self.epochs[-1]
        ep["starts"].append(self.clock())
        ep["sizes"].append(int(size))

    def batch_end(self) -> None:
        if self.epochs and len(self.epochs[-1]["ends"]) < len(self.epochs[-1]["starts"]):
            self.epochs[-1]["ends"].append(self.clock())
            self.n_steps += 1

    def validation(self, seconds: float | None = None, items: int | None = None) -> None:
        if seconds is not None:
            self.direct_val.append((float(seconds), items))
        if self.epochs:
            ep = self.epochs[-1]
            ep["n_val"] += 1
            if ep["starts"]:
                ep["val_after"].add(len(ep["starts"]) - 1)

    def fit_end(self) -> None:
        self.t_fit_end = self.clock()

    def summary(self) -> dict[str, Any]:
        w = self.warmup if self.n_steps > self.warmup else 0
        sizes = [s for ep in self.epochs for s in ep["sizes"]]
        full = max(sizes) if sizes else 0
        intervals: list[float] = []
        compute: list[float] = []
        for ep in self.epochs:
            starts, ends, first = ep["starts"], ep["ends"], ep["first_step"]
            for k in range(1, len(starts)):
                if first + k - 1 >= w and (k - 1) not in ep["val_after"]:
                    intervals.append(starts[k] - starts[k - 1])
            for k, (t0, t1) in enumerate(zip(starts, ends)):
                if first + k >= w and ep["sizes"][k] == full:
                    compute.append(t1 - t0)
        sec = _mean(intervals)
        plain: list[float] = []
        with_val: list[float] = []
        steps_per_epoch: list[int] = []
        if sec is not None:
            for i, ep in enumerate(self.epochs[:-1]):
                if ep["first_step"] < w or not ep["starts"]:
                    continue
                extra = self.epochs[i + 1]["t0"] - ep["t0"] - len(ep["starts"]) * sec
                (with_val if ep["n_val"] else plain).append(extra)
                steps_per_epoch.append(len(ep["starts"]))
        epoch_oh, val_epoch_oh = _mean(plain), _mean(with_val)
        timed = [(s, n) for s, n in self.direct_val if n]
        csec = _mean(compute)
        return {
            "sec_per_step": sec,
            "it_per_s": (1.0 / sec) if sec else None,
            "compute_sec_per_step": csec,
            "compute_it_per_s": (1.0 / csec) if csec else None,
            "step_intervals_timed": len(intervals),
            "train_steps_timed": len(compute),
            "warmup_steps_excluded": w,
            "steps_total": self.n_steps,
            "full_batch_size": full,
            "epochs_timed": len(plain),
            "val_epochs_timed": len(with_val),
            "steps_per_epoch_timed": _mean([float(x) for x in steps_per_epoch]),
            "epoch_overhead_s": epoch_oh,
            "val_epoch_overhead_s": val_epoch_oh,
            "val_overhead_s": (val_epoch_oh - epoch_oh) if (epoch_oh is not None and val_epoch_oh is not None)
            else None,
            "val_timed_direct": len(timed),
            "val_sec_per_item": (sum(s for s, _ in timed) / sum(n for _, n in timed)) if timed else None,
            "startup_s": (self.epochs[0]["t0"] - self.t_fit_start)
            if (self.epochs and self.t_fit_start is not None) else None,
            "fit_wall_s": (self.t_fit_end - self.t_fit_start)
            if (self.t_fit_end is not None and self.t_fit_start is not None) else None,
        }


def _ceil_div(a: int, b: int) -> int:
    return -(-int(a) // int(b))


def smoke_budget_row(smoke: dict[str, Any], *, train_items: int | None, batch_size: int | None = None,
                     val_items: int | None = None, val_every_epochs: int = 1,
                     val_every_steps: int | None = None, ckpt_every: int | None = None,
                     last_every: int | None = None) -> dict[str, Any]:
    """Wall seconds per step of a real run, from one smoke.json (`StepTimer` fields) and the target data size.

    `model: vits` and `model: f5tts_v1_base` smokes are delegated unchanged to their recipes' own row functions
    (`recipes.m3m5_vits.budget.vits_budget_row`, `recipes.m6_f5.common.budget_row`), so this function and
    `python -m recipes.m4_matcha.run budget` accept every recipe's smoke.json (integration; same numbers as each
    recipe's own `budget` subcommand). VITS needs `ckpt_every` (it validates at every checkpoint step), F5 needs
    `ckpt_every` and `last_every` (it charges the snapshot and model_last.pt save times).

    Matcha (`model: matcha`): the train DataLoader keeps the last partial batch, so an epoch has
    ceil(train_items / batch) steps, and validation runs every `val_every_epochs` epochs (official recipe: 1) on
    `val_items` items. The smoke's validation overhead is scaled by the ratio of validation batches, which is
    conservative (its fixed part, such as the two syntheses, is scaled too).
    HiFi-GAN (`model: hifigan_v1`): drop_last, so floor(train_items / batch) steps per epoch; validation every
    `val_every_steps` steps on `val_items` full utterances, from the directly timed seconds per item.
    """
    model = smoke.get("model")
    if model == "vits":                         # lazy imports: both modules import this one
        from recipes.m3m5_vits.budget import vits_budget_row

        return vits_budget_row(smoke, train_items=train_items, batch_size=batch_size, val_items=val_items,
                               val_every_steps=val_every_steps, ckpt_every=ckpt_every)
    if model == "f5tts_v1_base":
        from recipes.m6_f5.common import DEFAULT_LAST_EVERY, budget_row

        if not ckpt_every:
            raise RecipeError("an F5 budget needs ckpt_every (the snapshot save time is charged per snapshot)")
        return budget_row(smoke, ckpt_every=int(ckpt_every), last_every=int(last_every or DEFAULT_LAST_EVERY))
    if "step_intervals_timed" not in smoke or not smoke.get("sec_per_step"):
        raise RecipeError("smoke.json has no timing model (sec_per_step / step_intervals_timed): rerun smoke with "
                          "this version of the recipe")
    if not train_items or train_items <= 0:
        raise RecipeError("the number of training items of the target subset is unknown")
    sec = float(smoke["sec_per_step"])
    smoke_bs = int(smoke.get("batch_size") or smoke.get("full_batch_size") or 0)
    bs = int(batch_size or smoke_bs)
    if bs <= 0:
        raise RecipeError("batch size unknown (smoke.json has none; pass --batch-size)")
    notes: list[str] = []
    row: dict[str, Any] = {"model": model, "variant": smoke.get("variant"), "sec_per_step": sec,
                           "train_items": int(train_items), "batch_size": bs}
    if model == "matcha":
        spe = _ceil_div(train_items, bs)
        n_val_smoke = int(smoke.get("val_items") or 0)
        n_val = int(val_items or n_val_smoke)
        if not n_val_smoke or not smoke_bs:
            raise RecipeError("smoke.json lacks val_items / batch_size")
        scale = _ceil_div(n_val, bs) / _ceil_div(n_val_smoke, smoke_bs)
        if val_items is None:
            notes.append("val size unknown: assumed equal to the smoke's")
        epoch_oh, val_oh, val_epoch_oh = (smoke.get("epoch_overhead_s"), smoke.get("val_overhead_s"),
                                          smoke.get("val_epoch_overhead_s"))
        if val_epoch_oh is None:
            raise RecipeError("the smoke run timed no epoch with validation; rerun smoke with more --steps")
        if epoch_oh is None or val_oh is None:
            per_epoch = max(0.0, float(val_epoch_oh)) * scale
            notes.append("no epoch without validation was timed: the whole epoch overhead is scaled with the "
                         "validation size and charged every epoch")
        else:
            per_epoch = max(0.0, float(epoch_oh)) + max(0.0, float(val_oh)) * scale / max(1, int(val_every_epochs))
        eff = effective_sec_per_step(sec, steps_per_epoch=spe, epoch_overhead_s=per_epoch)
        row.update({"steps_per_epoch": spe, "val_items": n_val, "val_every_epochs": int(val_every_epochs),
                    "epoch_overhead_s": epoch_oh, "val_overhead_s": val_oh, "val_scale": round(scale, 4),
                    "per_epoch_overhead_s": per_epoch})
    elif model == "hifigan_v1":
        spe = max(1, int(train_items) // bs)
        per_item = smoke.get("val_sec_per_item")
        n_val = int(val_items or smoke.get("val_items_full") or 0)
        every = int(val_every_steps or 1000)
        if per_item is None or not n_val:
            raise RecipeError("smoke.json lacks val_sec_per_item / val_items_full")
        epoch_oh = smoke.get("epoch_overhead_s")
        if epoch_oh is None:
            notes.append("no complete epoch was timed: epoch overhead taken as 0")
        val_s = float(per_item) * n_val
        eff = effective_sec_per_step(sec, steps_per_epoch=spe, epoch_overhead_s=float(epoch_oh or 0.0),
                                     val_s=val_s, val_every_steps=every)
        row.update({"steps_per_epoch": spe, "val_items": n_val, "val_every_steps": every,
                    "epoch_overhead_s": epoch_oh, "val_s": val_s})
    else:
        raise RecipeError(f"unknown smoke model {model!r}")
    row.update({"startup_s": max(0.0, float(smoke.get("startup_s") or 0.0)), "sec_per_step_effective": eff,
                "notes": notes})
    return row


# --------------------------------------------------------------------------------------------- checkpoints

MATCHA_STEP_CKPT_RE = re.compile(r"^step=(\d+)\.ckpt$")


def matcha_step_checkpoints(ckpt_dir: Path) -> list[tuple[int, Path]]:
    """`step=NNNNNNNN.ckpt` files sorted by step."""
    out = []
    ckpt_dir = Path(ckpt_dir)
    if ckpt_dir.is_dir():
        for p in ckpt_dir.iterdir():
            m = MATCHA_STEP_CKPT_RE.match(p.name)
            if m and p.is_file():
                out.append((int(m.group(1)), p))
    return sorted(out)


def matcha_resume_candidates(ckpt_dir: Path) -> list[Path]:
    """Files that may hold the newest training state: on_exception.ckpt, last.ckpt and the highest step file."""
    ckpt_dir = Path(ckpt_dir)
    cands = [ckpt_dir / "on_exception.ckpt", ckpt_dir / "last.ckpt"]
    steps = matcha_step_checkpoints(ckpt_dir)
    if steps:
        cands.append(steps[-1][1])
    return [p for p in cands if p.is_file()]


def pick_resume(global_steps: dict[Path, int | None]) -> Path | None:
    """The candidate with the largest stored `global_step`; unreadable ones (None) are ignored.

    Ties keep the earliest candidate in iteration order (`matcha_resume_candidates` lists on_exception.ckpt first,
    which is written last when a run is stopped).
    """
    best: Path | None = None
    best_step = -1
    for path, step in global_steps.items():
        if step is None:
            continue
        if step > best_step:
            best, best_step = path, step
    return best


HIFIGAN_CKPT_RE = re.compile(r"^(g|do)_(\d{8})$")


def hifigan_checkpoints(ckpt_dir: Path) -> dict[int, dict[str, Path]]:
    """`{step: {"g": path, "do": path}}` for the jik876-style files `g_NNNNNNNN` / `do_NNNNNNNN`."""
    out: dict[int, dict[str, Path]] = {}
    ckpt_dir = Path(ckpt_dir)
    if ckpt_dir.is_dir():
        for p in ckpt_dir.iterdir():
            m = HIFIGAN_CKPT_RE.match(p.name)
            if m and p.is_file():
                out.setdefault(int(m.group(2)), {})[m.group(1)] = p
    return out


def hifigan_resume_point(ckpt_dir: Path) -> tuple[int, Path, Path] | None:
    """Newest step that has BOTH a generator and a discriminator/optimizer file (upstream picks them separately,
    which can mix two steps after a crash between the two writes)."""
    pairs = [(s, d["g"], d["do"]) for s, d in hifigan_checkpoints(ckpt_dir).items() if "g" in d and "do" in d]
    return max(pairs) if pairs else None
