"""Shared helpers of the evaluation toolkit: paths, logging, hashing, JSON / JSONL, reference files.

Standard library only (Python 3.11), so every `eval` command can import it, including `eval.select synth` inside
envs/matcha. Logs never contain transcript text (FeruzaSpeech licence): only ids, counts, hashes and rates.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SR = 16000                                   # evaluation domain (D-004)
CLUSTER_ASR_ROOT = os.environ.get("UZTTS_ASR_ROOT", "")   # folder of the authors' ASR models; "" when not set


class EvalError(RuntimeError):
    """A configuration or data problem that rerunning the same command cannot fix."""


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    stamp = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"{stamp} {msg}", flush=True)


def stdout_utf8() -> None:
    """Make print() safe for non-ASCII text on consoles with a legacy code page (Windows)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def resolve(path: str | os.PathLike, root: Path = REPO_ROOT) -> Path:
    """An absolute path; a relative one is taken relative to the current directory (the repo root in jobs)."""
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p)


def rel(path: Path, root: Path = REPO_ROOT) -> str:
    """`path` relative to `root` with forward slashes when it is inside it, else the absolute POSIX path."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


# --------------------------------------------------------------------------------------------- hashing

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha256_obj(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


# --------------------------------------------------------------------------------------------- files

def _tmp(path: Path) -> Path:
    return path.with_name(f"{path.name}.tmp{os.getpid()}")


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
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")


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


def json_line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)


class JsonlAppender:
    """Append-only JSONL file that survives a killed writer.

    `load()` returns every complete record; a torn last line (the process died while writing it) is cut off the
    file, so later appends start on a clean line. `append(rows)` writes the rows, flushes and fsyncs, so a row that
    `append` returned for is on disk.
    """

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        good_end = 0
        with open(self.path, "rb") as f:
            data = f.read()
        pos = 0
        while pos < len(data):
            nl = data.find(b"\n", pos)
            end = len(data) if nl < 0 else nl + 1
            line = data[pos:end].strip()
            if line:
                try:
                    rows.append(json.loads(line.decode("utf-8")))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if nl < 0:                       # torn last line: drop it
                        break
                    raise EvalError(f"{self.path}: corrupt JSONL line at byte {pos}") from None
                if nl < 0:                           # a complete record without its newline
                    good_end = end
                    break
            good_end = end
            pos = end
        if good_end < len(data):
            with open(self.path, "r+b") as f:
                f.truncate(good_end)
        elif data and not data.endswith(b"\n"):
            with open(self.path, "ab") as f:
                f.write(b"\n")
        return rows

    def append(self, rows: Iterable[dict[str, Any]]) -> int:
        lines = [json_line(r) + "\n" for r in rows]
        if not lines:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write("".join(lines))
            f.flush()
            os.fsync(f.fileno())
        return len(lines)


# --------------------------------------------------------------------------------------------- references

def check_uid(uid: str) -> str:
    uid = str(uid).strip()
    if not uid or "/" in uid or "\\" in uid or uid in (".", ".."):
        raise EvalError(f"unusable utterance id {uid!r}")
    return uid


def read_refs(path: Path, field: str = "text_norm") -> list[tuple[str, str]]:
    """(id, text) pairs of a JSONL file (`id` and `field`, default `text_norm` as PREREG 3 requires, e.g. a manifest
    or the TTS-Eval set) or a TSV file (`id<TAB>text_norm`). The field is required: there is no silent fallback to
    another field (pass `field="text"` explicitly for such a file; eval.score records it). Ids must be unique and
    usable as file names."""
    path = Path(path)
    items: list[tuple[str, str]] = []
    if path.suffix == ".jsonl":
        for n, rec in enumerate(iter_jsonl(path), 1):
            text = rec.get(field)
            if rec.get("id") is None or text is None:
                raise EvalError(f"{path.name}: JSONL record {n} has no 'id' or no '{field}' (the reference field is "
                                "required; choose another one explicitly with --ref-field)")
            items.append((check_uid(rec["id"]), str(text)))
    else:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            if "\t" not in line:
                raise EvalError(f"{path.name}:{n}: expected id<TAB>text")
            uid, text = line.split("\t", 1)
            items.append((check_uid(uid), text.strip()))
    seen: set[str] = set()
    for uid, _ in items:
        if uid in seen:
            raise EvalError(f"{path.name}: duplicate id {uid!r}")
        seen.add(uid)
    return items


def read_ids(path: Path) -> list[str]:
    """One id per line (blank lines and `#` comments ignored), order kept, duplicates refused."""
    ids: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(check_uid(line))
    if len(set(ids)) != len(ids):
        raise EvalError(f"{path}: duplicate ids")
    return ids


def file_fingerprint(path: Path) -> dict[str, Any]:
    """Cheap identity of a large file (size and mtime in ns): enough to notice that a checkpoint was replaced."""
    st = Path(path).stat()
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
