"""Shared helpers of the data pipeline: paths, JSONL files, done-markers, sharded resumable maps, logging.

Every step of `prep.feruza` / `prep.usc` is resumable on two levels:
- a step that finished writes `state/prep/<dataset>/<step>.done.json` and is skipped next time;
- long steps process their items in shards; each finished shard is an atomic JSONL file under
  `data/processed/<dataset>/work/<step>/shard_XXXXX.jsonl` whose first line records the sha256 of the shard's
  item keys, so an interrupted step continues with the missing shards only.
Logs carry counts only, never transcript text (FeruzaSpeech licence).
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

SEED = 20261126
SR = 16000
WORKER_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


class PrepError(RuntimeError):
    """A data or configuration problem that rerunning the same step cannot fix."""


# --------------------------------------------------------------------------------------------- logging

def log(msg: str) -> None:
    stamp = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"{stamp} {msg}", flush=True)


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------------- files

def rel(path: Path, root: Path) -> str:
    """POSIX path of `path` relative to `root` (manifests store repo-relative paths)."""
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tmp(path: Path) -> Path:
    return path.with_name(f"{path.name}.tmp{os.getpid()}")


_TMP_NAME = re.compile(r"\.(?:tmp|partial)\d*(?:\.wav)?$")


def clean_tmp_files(directory: Path) -> int:
    """Delete leftovers of interrupted atomic writes (`*.tmp<pid>`, `*.tmp<pid>.wav`, `*.partial<pid>`) directly
    inside `directory`; returns how many were deleted. Call it only on folders that a single process writes."""
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    n = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file() and _TMP_NAME.search(entry.name):
                discard(Path(entry.path))
                n += 1
    return n


def discard(path: Path) -> None:
    """Delete `path` if it exists."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        discard(tmp)
        raise


@contextlib.contextmanager
def exclusive_lock(path: Path, *, waiting: str | None = None, poll_s: float = 0.2) -> Iterator[None]:
    """Hold an exclusive advisory lock on the file `path` (created if needed) for the `with` block.

    Blocks until the lock is free, logging `waiting` once if it has to wait. POSIX: `fcntl.flock`, released by the
    kernel when the holder dies (flock is already in use on the same cluster filesystem);
    Windows: `msvcrt.locking` on byte 0. A filesystem without lock support raises PrepError."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        fd = f.fileno()
        if os.name == "nt":
            import msvcrt

            announced = False
            while True:
                f.seek(0)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if waiting and not announced:
                        log(waiting)
                        announced = True
                    time.sleep(poll_s)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def no_lock(err: OSError) -> PrepError:
                return PrepError(f"cannot lock {path} ({err}); this filesystem has no flock support")

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:                  # held by another process: wait for it
                if waiting:
                    log(waiting)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                except OSError as err:
                    raise no_lock(err) from None
            except OSError as err:
                raise no_lock(err) from None
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)


def json_line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    n = 0
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json_line(row) + "\n")
                n += 1
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        discard(tmp)
        raise
    return n


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


# --------------------------------------------------------------------------------------------- done markers

@dataclass(frozen=True)
class StepState:
    """Step markers of one dataset under `state/prep/<dataset>/`.

    `<step>.done.json`: the step finished (with the settings hash `config_sha256`); `<step>.started.json`: the
    settings hash of the last start, so partial shards of an interrupted run with other settings are discarded.
    """

    root: Path
    dataset: str

    @property
    def dir(self) -> Path:
        return Path(self.root) / "state" / "prep" / self.dataset

    def marker(self, step: str) -> Path:
        return self.dir / f"{step}.done.json"

    def started_marker(self, step: str) -> Path:
        return self.dir / f"{step}.started.json"

    def is_done(self, step: str) -> bool:
        return self.marker(step).is_file()

    def info(self, step: str) -> dict[str, Any] | None:
        return read_json(self.marker(step))

    def mark_done(self, step: str, info: dict[str, Any]) -> None:
        write_json(self.marker(step), {"step": step, "dataset": self.dataset, "finished_at": utc_now(), **info})

    def mark_started(self, step: str, config_sha256: str) -> None:
        write_json(self.started_marker(step), {"step": step, "dataset": self.dataset, "started_at": utc_now(),
                                               "config_sha256": config_sha256})

    def started_config(self, step: str) -> str | None:
        info = read_json(self.started_marker(step))
        return info.get("config_sha256") if isinstance(info, dict) else None

    def clear(self, step: str) -> bool:
        """Remove the step's markers; True when it was done."""
        discard(self.started_marker(step))
        path = self.marker(step)
        if path.is_file():
            path.unlink()
            return True
        return False


# --------------------------------------------------------------------------------------------- sharded maps

def shard_keys_sha(keys: Sequence[str]) -> str:
    return sha256_text("\n".join(keys))


def _read_shard(path: Path, keys_sha: str) -> list[dict[str, Any]] | None:
    """Records of a finished shard, or None when absent / written for other items."""
    if not path.is_file():
        return None
    try:
        rows = read_jsonl(path)
    except (OSError, ValueError):
        return None
    if not rows or rows[0].get("_shard_keys_sha256") != keys_sha:
        return None
    return rows[1:]


def _write_shard(path: Path, keys_sha: str, records: list[dict[str, Any]]) -> None:
    write_jsonl(path, [{"_shard_keys_sha256": keys_sha, "n": len(records)}, *records])


def _init_worker() -> None:  # pragma: no cover - runs in child processes
    for key, value in WORKER_ENV.items():
        os.environ.setdefault(key, value)


def sharded_map(work_dir: Path, step: str, items: Sequence[dict[str, Any]], fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
                *, key: str = "key", shard_size: int = 200, workers: int = 1, progress_every: float = 30.0) -> list[dict[str, Any]]:
    """Apply `fn` (a module-level function: list of items -> list of records) shard by shard, resumably.

    Shards already on disk for the same item keys are reused. `workers > 1` runs shards in a spawn-based process
    pool (CUDA-safe, no inherited threads). Records come back in shard order.
    """
    shard_dir = Path(work_dir) / step
    shard_dir.mkdir(parents=True, exist_ok=True)
    clean_tmp_files(shard_dir)
    shards = [list(items[i:i + shard_size]) for i in range(0, len(items), shard_size)]
    results: list[list[dict[str, Any]] | None] = [None] * len(shards)
    todo: list[int] = []
    shas: list[str] = []
    for i, shard in enumerate(shards):
        sha = shard_keys_sha([str(it[key]) for it in shard])
        shas.append(sha)
        results[i] = _read_shard(shard_dir / f"shard_{i:05d}.jsonl", sha)
        if results[i] is None:
            todo.append(i)
    if len(shards) - len(todo):
        log(f"{step}: {len(shards) - len(todo)}/{len(shards)} shards already done")
    t0 = last = time.monotonic()
    done = 0

    def finish(i: int, recs: list[dict[str, Any]]) -> None:
        nonlocal done, last
        _write_shard(shard_dir / f"shard_{i:05d}.jsonl", shas[i], recs)
        results[i] = recs
        done += 1
        now = time.monotonic()
        if now - last >= progress_every or done == len(todo):
            last = now
            log(f"{step}: progress {done}/{len(todo)} shards ({now - t0:.0f} s)")

    if workers <= 1 or len(todo) <= 1:
        for i in todo:
            finish(i, fn(shards[i]))
    else:
        saved = {k: os.environ.get(k) for k in WORKER_ENV}
        os.environ.update(WORKER_ENV)            # inherited by the spawned workers before they import numpy
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                     initializer=_init_worker) as pool:
                pending = {pool.submit(fn, shards[i]): i for i in todo}
                while pending:
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        i = pending.pop(fut)
                        finish(i, fut.result())
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    out: list[dict[str, Any]] = []
    for recs in results:
        out.extend(recs or [])
    return out


def stdout_utf8() -> None:
    """Make print() safe for non-ASCII on consoles with a legacy code page."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def percentiles(values: Sequence[float], qs: Sequence[float] = (1, 5, 10, 25, 50, 75, 90, 95, 99)) -> dict[str, Any]:
    """Summary of a distribution for the stats files (finite values only)."""
    import numpy as np

    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    out: dict[str, Any] = {"n": int(arr.size), "mean": round(float(arr.mean()), 4), "min": round(float(arr.min()), 4),
                           "max": round(float(arr.max()), 4)}
    for q in qs:
        out[f"p{q:g}"] = round(float(np.percentile(arr, q)), 4)
    return out


def histogram(values: Sequence[float], edges: Sequence[float]) -> dict[str, Any]:
    """Counts per [edges[i], edges[i+1]) bin (the last bin is closed, as numpy's) plus under/over counts."""
    import numpy as np

    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    counts, _ = np.histogram(arr, bins=np.asarray(edges, dtype=np.float64))
    return {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts],
            "under": int((arr < edges[0]).sum()), "over": int((arr > edges[-1]).sum())}
