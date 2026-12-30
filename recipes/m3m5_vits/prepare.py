"""`prepare`: the RQ2 training index from data/manifests/feruza_{train,val}.jsonl (standard library + soundfile).

For every manifest record it keeps `id`, the 16 kHz master `audio_16k` (VITS / MMS run at 16 kHz: D-004, D-019) and
the token ids of `text.mms_text(text_norm)`. It writes, under data/processed/vits/ (gitignored, never committed):
- `train.jsonl`, `val.jsonl`: one row per kept item, `{"id", "audio", "n_samples", "duration", "n_ids", "input_ids"}`
  (no transcript text; the ids are what the model reads);
- `prepare.json`: counts, hours, the filters, the sha256 of the manifests and of both index files, the text rule's
  provenance, and the ids of dropped / rejected items per reason (ids and counts only, never text).

Rules:
- A text with characters outside the MMS vocab (`text.check`) is REJECTED: `prepare` reports the characters (with
  counts) and the ids and refuses, unless `--max-reject-frac` allows a small fraction (then they are left out and
  listed). Missing audio or audio that is not 16 kHz mono PCM16 is rejected the same way.
- The upstream length filters are kept and logged, not refused: `min_duration_s < duration < max_duration_s`
  (strict, as `is_audio_in_length_range`) and `n_ids < max_tokens` (as the `tokens_input_length` filter). The
  defaults (0.9 s, 20.5 s, 1000) drop nothing from the 1-20 s FeruzaSpeech segments; upstream's 20.0 s / 450 would
  silently drop long segments (vits_notes #10).
The audio check reads only wav headers, so `prepare` is light. It still runs as a queue line (D-018), and `train` /
`smoke` call `ensure_prepared`, which creates the index under a lock when it is missing.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from recipes.m3m5_vits import pins
from recipes.m3m5_vits import text as TX
from recipes.m3m5_vits.plan import TrainConfig
from recipes.m4_matcha.common import RecipeError, iter_jsonl, log, read_json, sha256_file, utc_now, write_json

SAMPLE_RATE = 16000
SPLITS = ("train", "val")


# --------------------------------------------------------------------------------------------- locking

@contextlib.contextmanager
def dir_lock(path: Path, *, timeout_s: float = 3600.0, poll_s: float = 2.0, stale_s: float = 6 * 3600.0
             ) -> Iterator[None]:
    """Exclusive lock by `mkdir` (atomic on POSIX and NTFS). Waits up to `timeout_s`; a lock older than `stale_s`
    (a killed holder) is taken over. The two queue lanes may both need the same index or init folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            path.mkdir()
            break
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
            except OSError:
                continue
            if age > stale_s:
                log(f"WARNING: taking over a stale lock {path} ({age:.0f} s old)")
                with contextlib.suppress(OSError):
                    path.rmdir()
                continue
            if time.time() - t0 > timeout_s:
                raise RecipeError(f"timed out waiting for lock {path}")
            time.sleep(poll_s)
    try:
        (path / "owner").write_text(f"pid={os.getpid()} time={utc_now()}\n", encoding="utf-8")
        yield
    finally:
        with contextlib.suppress(OSError):
            (path / "owner").unlink()
        with contextlib.suppress(OSError):
            path.rmdir()


# --------------------------------------------------------------------------------------------- records

def audio_info(path: Path) -> dict[str, Any]:
    import soundfile as sf

    info = sf.info(str(path))
    return {"sr": int(info.samplerate), "channels": int(info.channels), "frames": int(info.frames),
            "subtype": str(info.subtype)}


def prepare_records(records: list[dict[str, Any]], root: Path, cfg: TrainConfig, *, check_audio: bool = True
                    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Index rows of the kept records and a report {counts, dropped/rejected ids by reason, character counts}."""
    rows: list[dict[str, Any]] = []
    dropped: dict[str, list[str]] = {"too_short": [], "too_long": [], "too_many_tokens": []}
    rejected: dict[str, list[str]] = {"oov": [], "empty_text": [], "audio_missing": [], "audio_format": [],
                                      "no_audio_16k": []}
    oov_chars: Counter = Counter()
    replaced: Counter = Counter()
    seen: set[str] = set()
    min_n = cfg.min_duration_s * SAMPLE_RATE
    max_n = cfg.max_duration_s * SAMPLE_RATE
    for rec in records:
        rid = str(rec.get("id"))
        if rid in seen:
            raise RecipeError(f"duplicate id {rid}")
        seen.add(rid)
        rel = rec.get("audio_16k")
        if not rel:
            rejected["no_audio_16k"].append(rid)
            continue
        res = TX.check(str(rec.get("text_norm") or ""))
        replaced.update(res.dropped)
        if res.bad_chars:
            rejected["oov"].append(rid)
            oov_chars.update(c for c in res.text if c in set(res.bad_chars))
            continue
        if not res.text:
            rejected["empty_text"].append(rid)
            continue
        path = Path(root) / rel
        if check_audio:
            if not path.is_file():
                rejected["audio_missing"].append(rid)
                continue
            info = audio_info(path)
            if info["sr"] != SAMPLE_RATE or info["channels"] != 1 or info["subtype"] != "PCM_16":
                rejected["audio_format"].append(rid)
                continue
            n = info["frames"]
        else:
            n = int(round(float(rec.get("duration") or 0.0) * SAMPLE_RATE))
        if not n > min_n:
            dropped["too_short"].append(rid)
            continue
        if not n < max_n:
            dropped["too_long"].append(rid)
            continue
        if not len(res.ids) < cfg.max_tokens:
            dropped["too_many_tokens"].append(rid)
            continue
        rows.append({"id": rid, "audio": Path(rel).as_posix(), "n_samples": n, "duration": round(n / SAMPLE_RATE, 4),
                     "n_ids": len(res.ids), "input_ids": res.ids})
    n_rej = sum(len(v) for v in rejected.values())
    report = {
        "items_in": len(records), "items_kept": len(rows), "items_rejected": n_rej,
        "items_dropped": sum(len(v) for v in dropped.values()),
        "hours": round(sum(r["n_samples"] for r in rows) / SAMPLE_RATE / 3600.0, 4),
        "max_n_ids": max((r["n_ids"] for r in rows), default=0),
        "max_duration_s": max((r["duration"] for r in rows), default=0.0),
        "dropped": {k: v for k, v in dropped.items() if v}, "rejected": {k: v for k, v in rejected.items() if v},
        "oov_char_counts": {f"U+{ord(c):04X} {c}": n for c, n in sorted(oov_chars.items())},
        "replaced_by_space": dict(sorted(replaced.items())),
    }
    return rows, report


def index_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")


def _write_if_changed(path: Path, data: bytes) -> bool:
    path = Path(path)
    if path.is_file() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return True


def _check_rejects(report: dict[str, Any], max_reject_frac: float, label: str) -> None:
    n_rej, n_in = report["items_rejected"], max(1, report["items_in"])
    if n_rej and n_rej / n_in > max_reject_frac:
        detail = {k: (len(v), v[:10]) for k, v in report["rejected"].items()}
        raise RecipeError(f"{label}: {n_rej} of {report['items_in']} records rejected {detail}; characters outside "
                          f"the MMS vocab: {report['oov_char_counts']}. Fix the frontend or pass "
                          f"--max-reject-frac (now {max_reject_frac})")


def prepare(root: Path, cfg: TrainConfig, *, out_dir: Path | None = None, train_manifest: str = pins.TRAIN_MANIFEST,
            val_manifest: str = pins.VAL_MANIFEST, max_reject_frac: float = 0.0, check_audio: bool = True
            ) -> dict[str, Any]:
    """Write train.jsonl / val.jsonl / prepare.json (unchanged files are not rewritten); returns prepare.json."""
    root = Path(root)
    out_dir = Path(out_dir) if out_dir else root / pins.PREP_DIR
    manifests = {"train": root / pins.MANIFEST_DIR / train_manifest, "val": root / pins.MANIFEST_DIR / val_manifest}
    for split, path in manifests.items():
        if not path.is_file():
            raise RecipeError(f"{path} not found (the prep pipeline writes it on the cluster)")
    summary: dict[str, Any] = {"text_rule": TX.rule_provenance(root),
                               "vocab_sha256": pins.MMS_HF_FILES["vocab.json"][1],
                               "filters": {"min_duration_s": cfg.min_duration_s, "max_duration_s": cfg.max_duration_s,
                                           "max_tokens": cfg.max_tokens, "sample_rate": SAMPLE_RATE,
                                           "strict": "min < duration < max, n_ids < max_tokens (as upstream)"},
                               "max_reject_frac": max_reject_frac, "check_audio": check_audio, "manifests": {}}
    reports = {}
    for split, path in manifests.items():
        records = list(iter_jsonl(path))
        rows, rep = prepare_records(records, root, cfg, check_audio=check_audio)
        _check_rejects(rep, max_reject_frac, path.name)
        if not rows:
            raise RecipeError(f"{path.name}: no item left after the filters")
        data = index_bytes(rows)
        changed = _write_if_changed(out_dir / f"{split}.jsonl", data)
        reports[split] = rep
        summary["manifests"][split] = {"path": path.relative_to(root).as_posix() if path.is_relative_to(root)
                                       else str(path), "sha256": sha256_file(path), "items": len(records)}
        summary[f"{split}_items"] = len(rows)
        summary[f"{split}_hours"] = rep["hours"]
        summary[f"{split}_index_sha256"] = hashlib.sha256(data).hexdigest()
        log(f"prepare {split}: {len(rows)} items, {rep['hours']} h, dropped {rep['items_dropped']}, rejected "
            f"{rep['items_rejected']}" + (" (rewritten)" if changed else " (unchanged)"))
    summary["reports"] = reports
    old = read_json(out_dir / "prepare.json", default=None) or {}
    if {k: v for k, v in old.items() if k != "created_at"} != summary:
        write_json(out_dir / "prepare.json", {"created_at": utc_now(), **summary})
    return read_json(out_dir / "prepare.json")


def load_prepared(root: Path, out_dir: Path | None = None) -> dict[str, Any]:
    """prepare.json after checking that both index files still have the recorded sha256."""
    out_dir = Path(out_dir) if out_dir else Path(root) / pins.PREP_DIR
    info = read_json(out_dir / "prepare.json", default=None)
    if not info:
        raise RecipeError(f"{out_dir}/prepare.json missing: run `python -m recipes.m3m5_vits.run prepare`")
    for split in SPLITS:
        p = out_dir / f"{split}.jsonl"
        if not p.is_file() or sha256_file(p) != info.get(f"{split}_index_sha256"):
            raise RecipeError(f"{p} is missing or differs from prepare.json: rerun prepare")
    return info


def ensure_prepared(root: Path, cfg: TrainConfig, *, max_reject_frac: float = 0.0) -> dict[str, Any]:
    """`load_prepared`, or `prepare` under a lock when the index is missing or stale, or its filters differ."""
    out_dir = Path(root) / pins.PREP_DIR
    want = {"min_duration_s": cfg.min_duration_s, "max_duration_s": cfg.max_duration_s, "max_tokens": cfg.max_tokens}

    def usable() -> dict[str, Any] | None:
        try:
            info = load_prepared(root)
        except RecipeError:
            return None
        got = {k: (info.get("filters") or {}).get(k) for k in want}
        return info if got == want else None

    info = usable()
    if info:
        return info
    with dir_lock(out_dir / ".prepare.lock"):
        info = usable()  # the other lane may have finished it meanwhile
        if info:
            return info
        log("prepare: index missing, stale or built with other filters; building it now")
        return prepare(root, cfg, max_reject_frac=max_reject_frac)


def read_index(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = list(iter_jsonl(path))
    return rows[:limit] if limit else rows
