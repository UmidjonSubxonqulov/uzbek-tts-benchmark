"""PREREG v1.0 5.4 secondary metrics of one system on one evaluation set: resumable, offline, numbers only.

    python -m eval.metrics54 run --set {tts_eval,feruza_test} --wavs DIR --refs JSONL --out DIR --system NAME
        [--gt-wavs DIR] [--metrics dur world ecapa utmos] [--device cuda] [--scores auto|none|DIR]
        [--lufs FLOAT] [--missing error|fail] [--synth-json auto|none|PATH] [--ids FILE] [--ref-field text_norm]
        [--workers 6] [--threads-per-worker 2] [--utmos-folds 0 1 2 3 4] [--utmos-reps 1]
        [--rate-ref experiments/metrics54/speaking_rate_feruza_train.json] [--no-verify]
    python -m eval.metrics54 rate-ref --manifest data/manifests/feruza_train.jsonl \
        --out experiments/metrics54/speaking_rate_feruza_train.json [--force]
    python -m eval.metrics54 smoke --device cuda --n 8 --workers 6 --out experiments/metrics54_smoke/smoke.json
    python -m eval.metrics54 check-env [--write envs/metrics/check_env.json]

WER, SylER and the failure rate come from eval.score (`<set>_scores/summary.json`); this module adds (decisions in
eval/README.md section 7):
- `dur` (CPU, both sets): duration and trimmed duration (prep.audio.trim_span with the AudioConfig defaults, the
  rule prep used on the ground truth) of every output, the reference counts `ref_chars ref_syls ref_words`
  (eval.metrics.ref_counts of score_norm, the eval.score denominators) and, on FeruzaSpeech test, the ground-truth
  durations. Summary: corpus duration ratio against the ground truth (D1: sum of trimmed durations over sum of
  ground-truth trimmed durations; geometric mean, median, p05 / p95, outlier share r < 0.8 or > 1.25, zero count,
  and the raw-file variant) and the rate-normalised ratio against the FeruzaSpeech train speaking rate (D2:
  expected duration ref_chars / chars_per_s of `rate-ref`; the syllable variant as a sensitivity check).
- `world` (CPU, FeruzaSpeech test only, not for the ground truth itself): MCD-DTW over c1..c24, log-F0 RMSE and
  V/UV error on the same exact DTW path (eval.metrics54_world, W1-W3).
- `ecapa` (GPU fp32, with PyTorch's default cuDNN TF32 convolutions recorded in the identity; FeruzaSpeech test only): ECAPA cosine of each output with the ground-truth recording of the
  same sentence (`cos_same`, primary), of the next id (`cos_cyclic`) and with the leave-one-out centroid of the
  normalised ground-truth embeddings (`cos_centroid_loo`) (S1). The ground-truth run gives the "same speaker,
  other sentence" baselines; its `cos_same` is 1.0 by definition (flag `self`).
- `utmos` (GPU fp16 autocast, both sets): UTMOSv2 fusion_stage3, one row per (fold, id): `mos` = mean of
  `--utmos-reps` seeded random crops (U1-U3, eval.metrics54_models). Per id the folds are averaged with equal
  weight; the summary gives mean / sd / median and per-fold means.
RTF, peak VRAM and parameter counts of the synthesisers are a later clean-GPU job (eval/README.md section 7).

Inputs and failures. Ids are the sorted ids of `--refs` (restricted by `--ids`); the system file is
`<wavs>/<id>.wav`, read with eval.audio.load_clip (16 kHz mono float32, `--lufs` as in eval.score, no padding).
Declared synthesis failures come from `<wavs>/synth.json` (eval.score.synth_failures: the VITS / Matcha list and
the F5 dict forms; `--synth-json` chooses another file or `none`). An undeclared missing wav stops the run
(`--missing error`, default) or is counted as `missing` (`--missing fail`). Outputs eval.score never gives to a
judge (missing / empty / nonfinite / unreadable / nonfinite_pcm / synth_failed) get rows with null values and
`audio_failure` set; they are counted, never measured (D3). Silent outputs (all zeros) ARE measured (trimmed
duration 0, flag `silent`). The ground-truth file is `<gt-wavs>/<id>.wav`, loaded the same way; a ground-truth
failure is an error. When `--wavs` and `--gt-wavs` are the same folder the run is the reference run
(`is_reference`): `world` is refused, `cos_same` = 1 and the ground-truth duration ratios are null.

Outputs in <out> (`<system>/eval/<set>_metrics54/`):
- `rows.jsonl`: one row per (metric, id), for UTMOS per (utmos_f<k>, id); fields in eval/README.md section 7. No
  timestamps and no text: references are only counted and hashed (refs_sha256 is eval.score's).
- `config.json`: what the rows depend on (set, references, loudness, missing rule, code and scoring-code hashes,
  audio fingerprints of the outputs and of the ground truth, per unit the settings and the `identity` recorded at
  its first load: weights, device type, effective precision, library versions). A rerun with any of these changed
  is refused (use a new --out); changed audio raises eval.score.AudioChanged. New units are merged in; UTMOS folds
  outside the recorded `settings.folds` are refused.
- `summary.json`: rebuilt from config.json + rows at the end of every run (section 7.3 of the design).
- `.metrics54.lock` while running (host, pid, start); a lock of a dead pid on the same host is taken over.

`--scores` (default `auto` = `<out>/../<set>_scores`): the eval.score folder of the same outputs must agree on
refs_sha256, lufs and the audio fingerprint, else the run is refused (L1: the metrics describe exactly the audio
that was CER-scored, under the same loudness rule, so for Track C the CER scoring and its loudness decision come
first). `--scores none` skips the check (recorded).

Resume: rows already written are kept; the done key is (metric, id); a unit with nothing pending loads no model.
Every value depends only on (audio, id, settings, identity), never on order, chunking or worker count, so an
interrupted run ends with exactly the rows of an uninterrupted one. SIGTERM in the main process exits 143 after
the appended rows are on disk; spawned workers ignore SIGTERM (tools/cluster/README.md).

Processes (D-023): one main process; `--workers W` (default 6, at most 8) persistent SPAWNED workers build the
UTMOS spectrograms (DataLoader, `--threads-per-worker` BLAS threads each, default 2) and run the WORLD analyses
(ProcessPoolExecutor, 1 thread each); no fork. `--workers 0` is a strict single-process mode. Runs are offline
(HF_HUB_OFFLINE=1, caches under models/metrics; eval.metrics54_models.apply_offline_env).
Exit codes: 0 ok, 1 EvalError, 143 SIGTERM. Module import is standard library + numpy only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eval.common import (REPO_ROOT, SR, EvalError, JsonlAppender, iter_jsonl, log, read_ids, read_json, read_refs,
                         rel, resolve, sha256_file, sha256_obj, stdout_utf8, utc_now, write_json)

METRICS54_VERSION = "1"
METRICS54_CODE_FILES = ("eval/metrics54.py", "eval/metrics54_world.py", "eval/metrics54_models.py",
                        "eval/metrics54_download.py", "eval/audio.py", "eval/common.py", "eval/score.py",
                        "eval/metrics.py", "prep/audio.py")
RATE_REF_CODE_FILES = ("eval/metrics54.py", "eval/audio.py", "eval/metrics.py", "prep/audio.py")
UNITS = ("dur", "world", "ecapa", "utmos")                 # execution order
DEFAULT_UNITS = {"tts_eval": ("dur", "utmos"), "feruza_test": ("dur", "world", "ecapa", "utmos")}
REFERENCE_UNITS = ("dur", "utmos", "ecapa")
GT_UNITS = ("world", "ecapa")
SETS = tuple(DEFAULT_UNITS)
ROWS, CONFIG, SUMMARY, LOCK = "rows.jsonl", "config.json", "summary.json", ".metrics54.lock"
CONFIG_KEYS = ("set", "refs_sha256", "ref_field", "lufs", "missing", "metrics54_version", "code_files_sha256",
               "scoring_files_sha256", "gt_wavs", "gt_audio_fingerprint", "is_reference")
MAX_WORKERS = 8
CHUNK_ROWS = 16
OUTLIER_LOW, OUTLIER_HIGH = 0.8, 1.25
DEFAULT_RATE_REF = "experiments/metrics54/speaking_rate_feruza_train.json"
DEFAULT_FOLDS = (0, 1, 2, 3, 4)
FACTORIES: dict[str, Any] = {
    "utmos": "eval.metrics54_models:load_utmos",            # (device, folds, verify) -> scorer
    "ecapa": "eval.metrics54_models:load_ecapa",            # (device, verify) -> encoder
    "world_backend": "eval.metrics54_world:default_backend",  # by name: built inside each pool worker
    "utmos_item": "eval.metrics54_models:upstream_item",     # by name: called inside each DataLoader worker
    "utmos_cfg": "eval.metrics54_models:utmos_cfg",
}
BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _resolve_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        from eval.metrics54_world import resolve_ref

        return resolve_ref(obj)
    return obj


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


# --------------------------------------------------------------------------------------------- provenance

def code_provenance(root: Path = REPO_ROOT) -> dict[str, Any]:
    """sha256 of METRICS54_CODE_FILES and the scoring-normalization provenance (eval.textnorm)."""
    from eval.textnorm import provenance

    root = Path(root)
    files = {f: (sha256_file(root / f) if (root / f).is_file() else None) for f in METRICS54_CODE_FILES}
    return {"code_files_sha256": files, "scoring_files_sha256": provenance()["files_sha256"]}


def refs_sha256(refs: Sequence[tuple[str, str]]) -> str:
    """Exactly eval.score's reference hash: sha256 of sorted (id, score_norm, score_norm_strict)."""
    from eval.textnorm import score_norm, score_norm_strict

    return sha256_obj(sorted((u, score_norm(t), score_norm_strict(t)) for u, t in refs))


def unit_settings(unit: str, folds: Sequence[int] = DEFAULT_FOLDS, reps: int = 1) -> dict[str, Any]:
    if unit == "dur":
        from prep.audio import AudioConfig

        return {"trim": {k: v for k, v in AudioConfig().to_dict().items() if k.startswith("trim_")}, "sr": SR}
    if unit == "world":
        from eval.metrics54_world import unit_settings as ws

        return ws()
    if unit == "ecapa":
        return {"pairing": ["same", "cyclic", "centroid_loo"], "normalize": False, "batch": 1}
    if unit == "utmos":
        from eval.metrics54_models import UTMOS_CONFIG, UTMOS_DATASET, UTMOS_SEED_RULE

        return {"config": UTMOS_CONFIG, "folds": sorted(int(f) for f in folds), "reps": int(reps),
                "remove_silent_section": False, "predict_dataset": UTMOS_DATASET, "seed_rule": UTMOS_SEED_RULE,
                "batch": 1}
    raise EvalError(f"unknown unit {unit!r}")


# --------------------------------------------------------------------------------------------- audio scan

@dataclass
class ClipStat:
    uid: str
    path: Path
    failure: str | None
    flags: list[str] = field(default_factory=list)
    duration_s: float | None = None
    trim: tuple[int, int] | None = None
    duration_trim_s: float | None = None


def scan_clip(path: Path, uid: str, lufs: float | None, synth_reason: str | None = None) -> ClipStat:
    """Failure status, durations and trim span of one file (the wave itself is not kept)."""
    from eval.audio import load_clip, synth_failure_clip
    from prep.audio import AudioConfig, trim_span

    clip = synth_failure_clip(uid, path, synth_reason) if synth_reason is not None else load_clip(
        path, uid, lufs=lufs, pad=False)
    if clip.failure or clip.wave is None:
        return ClipStat(uid, Path(path), clip.failure or "unreadable", list(clip.flags))
    span = trim_span(clip.wave, AudioConfig())
    trim_s = (span[1] - span[0]) / SR if span is not None else 0.0
    return ClipStat(uid, Path(path), None, list(clip.flags), round(clip.wave.shape[0] / SR, 4),
                    (int(span[0]), int(span[1])) if span is not None else None, round(trim_s, 4))


def load_wave(path: Path, uid: str, lufs: float | None) -> np.ndarray:
    from eval.audio import load_clip

    clip = load_clip(path, uid, lufs=lufs, pad=False)
    if clip.failure or clip.wave is None:
        raise EvalError(f"{uid}: {path.name} is unusable ({clip.failure}) although it was readable at the start")
    return clip.wave


# --------------------------------------------------------------------------------------------- run helpers

def _audio_changed() -> type[EvalError]:
    from eval.score import AudioChanged

    return AudioChanged


def _check_config(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    old = read_json(out / CONFIG, default=None)
    if not old:
        write_json(out / CONFIG, cfg)
        return cfg
    for key in CONFIG_KEYS:
        if old.get(key) != cfg.get(key):
            raise EvalError(f"{out} was written with another {key}; use a new --out")
    if old.get("audio_fingerprint") != cfg.get("audio_fingerprint"):
        raise _audio_changed()(f"{out}: the audio in {cfg.get('wavs')} (or its synth.json failure list) changed "
                               "since these rows were written; use a new --out")
    merged = dict(old)
    merged.setdefault("units", {})
    for unit, u in cfg["units"].items():
        prev = merged["units"].get(unit)
        if prev is None:
            merged["units"][unit] = u
            continue
        new_s, old_s = dict(u["settings"]), dict(prev.get("settings") or {})
        if unit == "utmos":
            extra = sorted(set(new_s.pop("folds", [])) - set(old_s.pop("folds", [])))
            if extra:
                raise EvalError(f"{out}: UTMOS folds {extra} are outside the recorded folds "
                                f"{prev['settings'].get('folds')}; use a new --out")
        if new_s != old_s:
            raise EvalError(f"{out}: unit {unit} was run with {prev.get('settings')}, now {u['settings']}; use a "
                            "new --out")
    if cfg.get("scores_check") is not None:
        merged["scores_check"] = cfg["scores_check"]
    write_json(out / CONFIG, merged)
    return merged


def _pid_alive(pid: Any) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":                     # os.kill(pid, 0) would send CTRL_C_EVENT on Windows
        import ctypes

        kernel32 = ctypes.windll.kernel32   # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5 or kernel32.GetLastError() == 5   # access denied: it exists
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259                              # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def out_lock(out: Path) -> Iterator[None]:
    """`<out>/.metrics54.lock` (O_CREAT | O_EXCL): one writer per --out; a dead pid on this host is taken over."""
    path = Path(out) / LOCK
    host = socket.gethostname()
    rec = {"host": host, "pid": os.getpid(), "started_at": utc_now()}
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                old = json.loads(path.read_text(encoding="utf-8") or "{}")
            except (OSError, json.JSONDecodeError):
                old = {}
            if attempt == 0 and old.get("host") == host and not _pid_alive(old.get("pid")):
                log(f"metrics54: taking over the stale lock of dead pid {old.get('pid')} ({path})")
                path.unlink(missing_ok=True)
                continue
            raise EvalError(f"{out} is being written by {old.get('host')} pid {old.get('pid')} since "
                            f"{old.get('started_at')} ({path}); one --out is written by one lane only") from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(rec))
            f.flush()
            os.fsync(f.fileno())
        break
    try:
        yield
    finally:
        try:
            cur = json.loads(path.read_text(encoding="utf-8") or "{}")
            if cur.get("pid") == rec["pid"] and cur.get("host") == host:
                path.unlink(missing_ok=True)
        except (OSError, json.JSONDecodeError):
            pass


@contextmanager
def sigterm_exit() -> Iterator[None]:
    """SIGTERM -> SystemExit(143) in the main thread (a second TERM during the cleanup is ignored)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum: int, frame: Any) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(143)

    prev = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev)


@contextmanager
def child_threads(n: int) -> Iterator[None]:
    """Temporarily set the BLAS / OpenMP thread variables so that spawned children start with `n` threads."""
    old = {k: os.environ.get(k) for k in BLAS_VARS}
    os.environ.update({k: str(int(n)) for k in BLAS_VARS})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class LanePeak:
    """Peak VmData of this lane's process tree (recipes.m6_f5.common.lane_memory), sampled at most every `every` s."""

    def __init__(self, every: float = 10.0):
        self.every = every
        self.last = 0.0
        self.peak: float | None = None

    def sample(self, force: bool = False) -> None:
        if not force and time.time() - self.last < self.every:
            return
        self.last = time.time()
        try:
            from recipes.m6_f5.common import lane_memory

            m = lane_memory()
        except Exception:  # noqa: BLE001 - memory sampling is informational
            m = {}
        if m.get("vmdata_gib") is not None:
            self.peak = max(self.peak or 0.0, float(m["vmdata_gib"]))


def _chunks(seq: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    size = max(1, int(size))
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den > 0 else float("nan")


# --------------------------------------------------------------------------------------------- statistics

def value_stats(values: Sequence[float]) -> dict[str, Any]:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return {"n": 0, "mean": None, "sd": None, "median": None}
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else None,
            "median": float(np.median(v))}


def ratio_stats(num: Sequence[float], den: Sequence[float]) -> dict[str, Any] | None:
    """Duration-ratio statistics over the valid ids: corpus sum(num)/sum(den) (primary), geometric mean over r > 0,
    median, p05 / p95 (numpy linear), outlier share (r < 0.8 or r > 1.25), n and n_zero (r_i = num_i / den_i)."""
    num_a = np.asarray(num, dtype=np.float64)
    den_a = np.asarray(den, dtype=np.float64)
    if num_a.size == 0:
        return None
    ok = den_a > 0
    r = num_a[ok] / den_a[ok]
    out: dict[str, Any] = {"n": int(num_a.size), "n_undefined": int(np.count_nonzero(~ok)),
                           "corpus": float(num_a.sum() / den_a.sum()) if den_a.sum() > 0 else None}
    if r.size == 0:
        out.update({"geomean": None, "median": None, "p05": None, "p95": None, "outlier_share": None, "n_zero": 0})
        return out
    pos = r[r > 0]
    q = np.quantile(r, [0.5, 0.05, 0.95], method="linear")
    out.update({"geomean": float(np.exp(np.mean(np.log(pos)))) if pos.size else None, "median": float(q[0]),
                "p05": float(q[1]), "p95": float(q[2]),
                "outlier_share": float(np.mean((r < OUTLIER_LOW) | (r > OUTLIER_HIGH))),
                "n_zero": int(np.count_nonzero(r == 0))})
    return out


def read_rate_ref(path: Path | None) -> dict[str, Any] | None:
    if path is None or not Path(path).is_file():
        return None
    rec = read_json(Path(path), default=None) or {}
    if not rec.get("chars_per_s") or not rec.get("syls_per_s"):
        raise EvalError(f"{path}: not an eval.metrics54 rate-ref file")
    return {"file": rel(Path(path)), "sha256": sha256_file(Path(path)), "chars_per_s": float(rec["chars_per_s"]),
            "syls_per_s": float(rec["syls_per_s"]), "words_per_s": rec.get("words_per_s")}


def duration_summary(dur_rows: Sequence[Mapping[str, Any]], *, gt_ratio: bool,
                     rate_ref: Mapping[str, Any] | None) -> dict[str, Any]:
    valid = [r for r in dur_rows if not r.get("audio_failure")]
    trim = [float(r["duration_trim_s"]) for r in valid]
    chars = [int(r["ref_chars"]) for r in valid]
    syls = [int(r["ref_syls"]) for r in valid]
    tot_trim = float(sum(trim))
    out: dict[str, Any] = {
        "n_valid": len(valid), "n_failed": len(dur_rows) - len(valid),
        "n_silent": sum(1 for r in valid if "silent" in (r.get("audio_flags") or [])),
        "total_s": round(sum(float(r["duration_s"]) for r in valid), 4), "total_trim_s": round(tot_trim, 4),
        "rate": {"chars_per_s": sum(chars) / tot_trim if tot_trim > 0 else None,
                 "syls_per_s": sum(syls) / tot_trim if tot_trim > 0 else None},
        "rate_ref": dict(rate_ref) if rate_ref else None,
        "ratio_rate_chars": None, "ratio_rate_syls": None, "ratio_gt": None, "ratio_gt_raw": None}
    if rate_ref:
        out["ratio_rate_chars"] = ratio_stats(trim, [c / rate_ref["chars_per_s"] for c in chars])
        out["ratio_rate_syls"] = ratio_stats(trim, [s / rate_ref["syls_per_s"] for s in syls])
    else:
        out["rate_ref_note"] = "no rate-ref file: rate-normalised ratios not computed (eval.metrics54 rate-ref)"
    if gt_ratio and valid and all(r.get("gt_duration_trim_s") is not None for r in valid):
        out["ratio_gt"] = ratio_stats(trim, [float(r["gt_duration_trim_s"]) for r in valid])
        out["ratio_gt_raw"] = ratio_stats([float(r["duration_s"]) for r in valid],
                                          [float(r["gt_duration_s"]) for r in valid])
    return out


def utmos_summary(rows_by: Mapping[tuple[str, str], Mapping[str, Any]], ids: Sequence[str],
                  folds: Sequence[int], reps: int) -> dict[str, Any]:
    complete = all((f"utmos_f{f}", u) in rows_by for f in folds for u in ids)
    per_id: dict[str, float] = {}
    per_fold: dict[int, list[float]] = {int(f): [] for f in folds}
    n_failed = 0
    for u in ids:
        rs = [rows_by.get((f"utmos_f{f}", u)) for f in folds]
        if any(r is not None and r.get("audio_failure") for r in rs):
            n_failed += 1
            continue
        if any(r is None or r.get("mos") is None for r in rs):
            continue
        vals = [float(r["mos"]) for r in rs]   # type: ignore[index]
        per_id[u] = sum(vals) / len(vals)
        for f, v in zip(folds, vals):
            per_fold[int(f)].append(v)
    st = value_stats(list(per_id.values()))
    return {"folds": [int(f) for f in folds], "reps": int(reps), "complete": complete, "n_valid": len(per_id),
            "n_failed": n_failed, "mean": st["mean"], "sd": st["sd"], "median": st["median"],
            "per_fold_mean": {str(f): (float(np.mean(v)) if v else None) for f, v in per_fold.items()}}


def world_summary(rows: Sequence[Mapping[str, Any]], n_ids: int) -> dict[str, Any]:
    from eval.metrics54_world import CENTS, MCD_CONST

    flags = Counter(f for r in rows for f in r.get("flags") or [])
    measured = [r for r in rows if r.get("n_path")]
    n_path = sum(int(r["n_path"]) for r in measured)
    n_both = sum(int(r["n_both_voiced"]) for r in measured)
    pooled_rmse = math.sqrt(sum(float(r["sum_sq_dlogf0"]) for r in measured) / n_both) if n_both else None
    out: dict[str, Any] = {
        "complete": len(rows) == n_ids, "n_valid": sum(1 for r in rows if r.get("mcd_db") is not None),
        "n_failed": sum(1 for r in rows if r.get("audio_failure")),
        "n_errors": sum(v for k, v in flags.items() if k.startswith("world_error=")),
        "n_no_voiced_overlap": flags.get("no_voiced_overlap", 0), "n_too_long": flags.get("too_long_for_dtw", 0),
        "flags": dict(flags)}
    pooled = {"mcd_db": MCD_CONST * sum(float(r["sum_dist"]) for r in measured) / n_path if n_path else None,
              "logf0_rmse": pooled_rmse, "logf0_rmse_cents": CENTS * pooled_rmse if pooled_rmse is not None else None,
              "vuv_error": sum(int(r["n_vuv_mismatch"]) for r in measured) / n_path if n_path else None}
    for key in ("mcd_db", "logf0_rmse", "logf0_rmse_cents", "vuv_error"):
        st = value_stats([r.get(key) for r in rows])
        out[key] = {"mean": st["mean"], "sd": st["sd"], "median": st["median"], "n": st["n"], "pooled": pooled[key]}
    return out


def ecapa_summary(rows: Sequence[Mapping[str, Any]], n_ids: int) -> dict[str, Any]:
    out: dict[str, Any] = {"complete": len(rows) == n_ids,
                           "n_valid": sum(1 for r in rows if r.get("cos_same") is not None),
                           "n_failed": sum(1 for r in rows if r.get("audio_failure"))}
    for key in ("cos_same", "cos_cyclic", "cos_centroid_loo"):
        st = value_stats([r.get(key) for r in rows])
        out[key] = {"mean": st["mean"], "sd": st["sd"], "median": st["median"], "n": st["n"]}
    return out


def summarize(cfg: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], ids: Sequence[str],
              rate_ref: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The summary.json body (without sessions / units_info), from config.json and the rows alone."""
    idset = set(ids)
    by = {(r["metric"], r["id"]): r for r in rows if r["id"] in idset}
    first: dict[str, Mapping[str, Any]] = {}
    for unit_metric in ("dur",) + tuple(sorted({m for m, _ in by})):
        for u in ids:
            r = by.get((unit_metric, u))
            if r is not None:
                first.setdefault(u, r)
    audio = {"n": len(first),
             "failures": dict(Counter(r["audio_failure"] for r in first.values() if r.get("audio_failure"))),
             "flags": dict(Counter(f for r in first.values() for f in r.get("audio_flags") or []))}
    units = cfg.get("units") or {}
    out: dict[str, Any] = {"n_ids": len(idset), "audio": audio, "duration": None, "utmos": None, "world": None,
                           "ecapa": None}
    if "dur" in units:
        dur_rows = [by[("dur", u)] for u in ids if ("dur", u) in by]
        out["duration"] = duration_summary(dur_rows, gt_ratio=cfg.get("set") == "feruza_test"
                                           and not cfg.get("is_reference") and cfg.get("gt_wavs") is not None,
                                           rate_ref=rate_ref)
        out["duration"]["complete"] = len(dur_rows) == len(idset)
    if "utmos" in units:
        s = units["utmos"]["settings"]
        out["utmos"] = utmos_summary(by, ids, s["folds"], s["reps"])
    if "world" in units:
        out["world"] = world_summary([by[("world", u)] for u in ids if ("world", u) in by], len(idset))
    if "ecapa" in units:
        out["ecapa"] = ecapa_summary([by[("ecapa", u)] for u in ids if ("ecapa", u) in by], len(idset))
    return out


# --------------------------------------------------------------------------------------------- the run

@dataclass
class _Ctx:
    out: Path
    cfg: dict[str, Any]
    ids: list[str]
    paths: dict[str, Path]
    gt_paths: dict[str, Path] | None
    failed: dict[str, str]
    lufs: float | None
    is_reference: bool
    store: JsonlAppender
    done: set[tuple[str, str]]
    factories: dict[str, Any]
    device: str | None
    workers: int
    threads: int
    verify: bool
    ref_counts: dict[str, dict[str, int]]
    lane: LanePeak
    stats: dict[str, ClipStat] = field(default_factory=dict)
    gt_stats: dict[str, ClipStat] = field(default_factory=dict)
    units_info: dict[str, Any] = field(default_factory=dict)
    sessions: list[dict[str, Any]] = field(default_factory=list)

    def scan(self) -> None:
        """Failure status / durations of every output and ground-truth file (once, only when a unit has work)."""
        if self.stats:
            return
        t0 = time.time()
        for u in self.ids:
            self.stats[u] = scan_clip(self.paths[u], u, self.lufs, self.failed.get(u))
        if self.gt_paths is not None:
            for u in self.ids:
                st = scan_clip(self.gt_paths[u], u, self.lufs)
                if st.failure:
                    raise EvalError(f"ground truth {self.gt_paths[u].name} is unusable ({st.failure})")
                self.gt_stats[u] = st
        n_bad = sum(1 for s in self.stats.values() if s.failure)
        log(f"metrics54: scanned {len(self.ids)} outputs ({n_bad} audio failures) in {time.time() - t0:.1f} s")

    def set_identity(self, unit: str, ident: Mapping[str, Any]) -> None:
        u = self.cfg["units"][unit]
        ident = _jsonable(dict(ident))
        if u.get("identity") is None:
            u["identity"] = ident                      # recorded before any row of this unit is written
            write_json(self.out / CONFIG, self.cfg)
        elif u["identity"] != ident:
            raise EvalError(f"{self.out}: unit {unit} now runs as {ident}, the earlier rows were written by "
                            f"{u['identity']}; use a new --out (or the same device / weights / libraries)")

    def base_row(self, metric: str, uid: str) -> dict[str, Any]:
        st = self.stats[uid]
        return {"id": uid, "metric": metric, "audio_failure": st.failure, "audio_flags": list(st.flags)}

    def append(self, rows: Sequence[dict[str, Any]]) -> int:
        n = self.store.append(rows)
        for r in rows:
            self.done.add((r["metric"], r["id"]))
        return n


def _cuda_peaks_reset() -> bool:
    """Reset the CUDA peak counters if torch is already imported and CUDA works; True when they were reset."""
    if "torch" not in sys.modules:
        return False
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        return True
    return False


def _cuda_used() -> bool:
    """True when torch is imported and CUDA works (peaks then count from the process start or the last reset)."""
    if "torch" not in sys.modules:
        return False
    import torch

    return bool(torch.cuda.is_available())


def _session(ctx: _Ctx, unit: str, n_rows: int, load_s: float, wall_s: float, items: int,
             cuda: bool) -> dict[str, Any]:
    ctx.lane.sample(force=True)
    sess: dict[str, Any] = {"unit": unit, "end": utc_now(), "rows_written": n_rows, "load_s": round(load_s, 2),
                            "wall_s": round(wall_s, 2), "items_per_s": round(items / wall_s, 3) if wall_s > 0 else None,
                            "peak_vram_allocated_gib": None, "peak_vram_reserved_gib": None,
                            "lane_peak_vmdata_gib": ctx.lane.peak, "workers": ctx.workers}
    if cuda:
        import torch

        sess["peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        sess["peak_vram_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    ctx.sessions.append(sess)
    return sess


def _unit_dur(ctx: _Ctx) -> None:
    pending = [u for u in ctx.ids if ("dur", u) not in ctx.done]
    if not pending:
        log(f"metrics54 dur: all {len(ctx.ids)} ids done")
        return
    t0 = time.time()
    ctx.scan()
    ctx.set_identity("dur", {"code": sha256_obj(ctx.cfg["code_files_sha256"]), "device_type": "cpu"})
    with_gt = ctx.cfg["set"] == "feruza_test"
    n = 0
    for chunk in _chunks(pending, 100):
        rows = []
        for u in chunk:
            st = ctx.stats[u]
            ok = st.failure is None
            row = {**ctx.base_row("dur", u), "duration_s": st.duration_s if ok else None,
                   "duration_trim_s": st.duration_trim_s if ok else None,
                   "trim_span": list(st.trim) if ok and st.trim is not None else None, **ctx.ref_counts[u]}
            if with_gt:
                g = ctx.gt_stats.get(u)
                row["gt_duration_s"] = g.duration_s if g else None
                row["gt_duration_trim_s"] = g.duration_trim_s if g else None
            rows.append(row)
        n += ctx.append(rows)
    ctx.units_info["dur"] = {"rule": "prep.audio.trim_span(AudioConfig())"}
    _session(ctx, "dur", n, 0.0, time.time() - t0, n, False)
    log(f"metrics54 dur: {n} rows written")


def _unit_world(ctx: _Ctx) -> None:
    from eval.metrics54_world import backend_from_ref, null_values, pair_task, world_worker_init

    pending = [u for u in ctx.ids if ("world", u) not in ctx.done]
    if not pending:
        log(f"metrics54 world: all {len(ctx.ids)} ids done")
        return
    assert ctx.gt_paths is not None
    ctx.scan()
    ref = ctx.factories["world_backend"]
    if not isinstance(ref, str):
        raise EvalError("the world_backend factory must be a 'module:function' name (built inside each worker)")
    t_load = time.time()
    backend = backend_from_ref(ref)
    ctx.set_identity("world", {"device_type": "cpu", **backend.versions()})
    load_s = time.time() - t_load
    settings = dict(ctx.cfg["units"]["world"]["settings"])
    max_cells = int(settings.get("max_dtw_cells"))
    t0 = time.time()
    n = items = 0
    W = ctx.workers
    pool = None
    # children are spawned on demand while the pool runs: keep the 1-thread environment for its whole lifetime
    # (the main process has initialised its own BLAS long before, so this does not change it)
    threads_env = child_threads(1)
    threads_env.__enter__()
    try:
        if W > 0:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            pool = ProcessPoolExecutor(max_workers=W, mp_context=mp.get_context("spawn"),
                                       initializer=world_worker_init)
        log(f"metrics54 world: {len(pending)} of {len(ctx.ids)} ids to do (workers {W})")
        for chunk in _chunks(pending, 4 * max(1, W)):
            valid = [u for u in chunk if ctx.stats[u].failure is None]
            tasks = [(u, str(ctx.paths[u]), str(ctx.gt_paths[u]), ctx.lufs, settings, ref, max_cells) for u in valid]
            results = list(pool.map(pair_task, tasks)) if pool is not None else [pair_task(t) for t in tasks]
            vals = dict(zip(valid, results))
            rows = [{**ctx.base_row("world", u), **(vals[u] if u in vals else null_values())} for u in chunk]
            n += ctx.append(rows)
            items += len(valid)
            ctx.lane.sample()
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        threads_env.__exit__(None, None, None)
    ctx.units_info["world"] = {"backend": ref, "versions": backend.versions(), "load_s": round(load_s, 2)}
    _session(ctx, "world", n, load_s, time.time() - t0, items, False)
    log(f"metrics54 world: {n} rows written")


def _unit_ecapa(ctx: _Ctx) -> None:
    pending = [u for u in ctx.ids if ("ecapa", u) not in ctx.done]
    if not pending:
        log(f"metrics54 ecapa: all {len(ctx.ids)} ids done")
        return
    assert ctx.gt_paths is not None
    ctx.scan()
    cuda = _cuda_peaks_reset()
    t_load = time.time()
    enc = _resolve_obj(ctx.factories["ecapa"])(device=ctx.device, verify=ctx.verify)
    try:
        ctx.set_identity("ecapa", enc.identity())
        cuda = cuda or _cuda_used()
        load_s = time.time() - t_load
        t0 = time.time()
        n_items = 0
        G: dict[str, np.ndarray] = {}
        for u in ctx.ids:
            G[u] = np.asarray(enc.embed(load_wave(ctx.gt_paths[u], u, ctx.lufs)), dtype=np.float64)
            n_items += 1
        ids = ctx.ids
        nid = len(ids)
        nxt = {u: ids[(k + 1) % nid] for k, u in enumerate(ids)}
        ghat = {u: G[u] / np.linalg.norm(G[u]) for u in ids}
        ghat_sum = np.sum([ghat[u] for u in ids], axis=0)
        n = 0
        for chunk in _chunks(pending, CHUNK_ROWS):
            rows = []
            for u in chunk:
                row = ctx.base_row("ecapa", u)
                if ctx.stats[u].failure:
                    row.update({"cos_same": None, "cos_cyclic": None, "cos_centroid_loo": None, "emb_norm": None,
                                "flags": []})
                    rows.append(row)
                    continue
                if ctx.is_reference:
                    e, cos_same, flags = G[u], 1.0, ["self"]
                else:
                    e = np.asarray(enc.embed(load_wave(ctx.paths[u], u, ctx.lufs)), dtype=np.float64)
                    n_items += 1
                    cos_same, flags = _cos(e, G[u]), []
                row.update({"cos_same": cos_same, "cos_cyclic": _cos(e, G[nxt[u]]) if nid > 1 else None,
                            "cos_centroid_loo": _cos(e, (ghat_sum - ghat[u]) / (nid - 1)) if nid > 1 else None,
                            "emb_norm": float(np.linalg.norm(e)), "flags": flags})
                rows.append(row)
            n += ctx.append(rows)
            ctx.lane.sample()
        ctx.units_info["ecapa"] = {**enc.info(), "load_s": round(load_s, 2)}
        _session(ctx, "ecapa", n, load_s, time.time() - t0, n_items, cuda)
        log(f"metrics54 ecapa: {n} rows written ({n_items} embeddings)")
    finally:
        enc.close()


def _unit_utmos(ctx: _Ctx, folds_run: Sequence[int]) -> None:
    from eval.metrics54_models import UtmosItems, make_worker_init, utmos_seed

    settings = ctx.cfg["units"]["utmos"]["settings"]
    folds_all, reps = [int(f) for f in settings["folds"]], int(settings["reps"])
    folds_run = [f for f in folds_all if f in set(int(x) for x in folds_run)]
    pending = [(f, u) for f in folds_run for u in ctx.ids if (f"utmos_f{f}", u) not in ctx.done]
    if not pending:
        log(f"metrics54 utmos: all {len(ctx.ids)} ids x folds {folds_run} done")
        return
    ctx.scan()
    failed_rows = [{**ctx.base_row(f"utmos_f{f}", u), "fold": f, "mos": None, "reps": None, "seeds": None}
                   for f, u in pending if ctx.stats[u].failure]
    valid = [(f, u) for f, u in pending if not ctx.stats[u].failure]
    have_identity = ctx.cfg["units"]["utmos"].get("identity") is not None
    if not valid and have_identity:
        ctx.append(failed_rows)
        log(f"metrics54 utmos: {len(failed_rows)} audio-failure rows written (no model needed)")
        return
    import torch

    cuda = _cuda_peaks_reset()
    t_load = time.time()
    scorer = _resolve_obj(ctx.factories["utmos"])(device=ctx.device, folds=folds_all, verify=ctx.verify)
    cuda = cuda or _cuda_used()
    n = 0
    buf: list[dict[str, Any]] = []
    it = None
    try:
        ctx.set_identity("utmos", scorer.identity())
        load_s = time.time() - t_load
        n += ctx.append(failed_rows)
        items = [(f, r, u, str(ctx.paths[u]), utmos_seed(f, r, u)) for f, u in valid for r in range(reps)]
        ds = UtmosItems(items, ctx.lufs, builder=ctx.factories["utmos_item"], cfg_builder=ctx.factories["utmos_cfg"])
        W = ctx.workers
        loader = torch.utils.data.DataLoader(
            ds, batch_size=None, shuffle=False, num_workers=W, multiprocessing_context="spawn" if W else None,
            persistent_workers=W > 0, prefetch_factor=2 if W else None,
            worker_init_fn=make_worker_init(ctx.threads) if W else None, pin_memory=False)
        log(f"metrics54 utmos: {len(valid)} (fold, id) pairs x {reps} reps = {len(items)} items (workers {W}, "
            f"{ctx.threads} threads each)")
        t0 = time.time()
        with child_threads(ctx.threads):
            it = iter(loader)
        acc: dict[tuple[int, str], dict[int, float]] = {}
        for x1, x2, d, k in it:
            f, r, u, _p, _s = items[int(k)]
            if scorer_fold(scorer) != f:
                scorer.load_fold(f)
            acc.setdefault((f, u), {})[r] = float(scorer.forward(x1, x2, d))
            if len(acc[(f, u)]) == reps:
                vals = [acc[(f, u)][i] for i in range(reps)]
                del acc[(f, u)]
                buf.append({**ctx.base_row(f"utmos_f{f}", u), "fold": f, "mos": sum(vals) / reps, "reps": vals,
                            "seeds": [utmos_seed(f, i, u) for i in range(reps)]})
                if len(buf) >= CHUNK_ROWS:
                    n += ctx.append(buf)
                    buf = []
                    ctx.lane.sample()
        if buf:
            n += ctx.append(buf)
            buf = []
        wall = time.time() - t0
        ctx.units_info["utmos"] = {**scorer.info(), "load_s": round(load_s, 2)}
        _session(ctx, "utmos", n, load_s, wall, len(items), cuda)
        log(f"metrics54 utmos: {n} rows written, {len(items) / wall if wall > 0 else 0:.2f} items/s")
    finally:
        if buf:                                      # completed rows are valid on their own: keep them
            ctx.append(buf)
        shutdown = getattr(it, "_shutdown_workers", None)
        if shutdown is not None:
            shutdown()
        scorer.close()


def scorer_fold(scorer: Any) -> int | None:
    return getattr(scorer, "current_fold", None)


def run(*, set_name: str, wavs: Path, refs: Sequence[tuple[str, str]], out: Path, system: str | None,
        gt_wavs: Path | None = None, units: Sequence[str] | None = None, device: str | None = None,
        scores: str | Path | None = "auto", lufs: float | None = None, missing: str = "error",
        synth_json: str | Path | None = "auto", workers: int = 6, threads_per_worker: int = 2,
        folds: Sequence[int] = DEFAULT_FOLDS, reps: int = 1, verify: bool = True,
        rate_ref: Path | None = None, refs_label: str | None = None, ref_field: str = "text_norm",
        factories: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Measure `wavs/<id>.wav` for every reference id with the requested units; see the module docstring."""
    from eval.metrics import ref_counts
    from eval.score import SYNTH_JSON, audio_fingerprint, synth_failures
    from eval.textnorm import score_norm, score_norm_strict

    if set_name not in SETS:
        raise EvalError(f"--set must be one of {SETS}")
    if missing not in ("error", "fail"):
        raise EvalError("--missing must be 'error' or 'fail'")
    workers, threads_per_worker, reps = int(workers), int(threads_per_worker), int(reps)
    if not 0 <= workers <= MAX_WORKERS:
        raise EvalError(f"--workers must be between 0 and {MAX_WORKERS} (D-023)")
    if threads_per_worker < 1 or reps < 1:
        raise EvalError("--threads-per-worker and --utmos-reps must be >= 1")
    folds = sorted({int(f) for f in folds})
    if not folds or any(f not in DEFAULT_FOLDS for f in folds):
        raise EvalError(f"--utmos-folds must be a non-empty subset of {list(DEFAULT_FOLDS)}")
    wavs, out = Path(wavs), Path(out)
    if gt_wavs is not None:
        gt_wavs = Path(gt_wavs)
        if set_name != "feruza_test":
            raise EvalError("--gt-wavs is only for --set feruza_test (TTS-Eval has no recordings)")
    is_reference = gt_wavs is not None and wavs.resolve() == gt_wavs.resolve()
    if units is None:
        units = REFERENCE_UNITS if is_reference else DEFAULT_UNITS[set_name]
    unknown = sorted(set(units) - set(UNITS))
    units = [u for u in UNITS if u in set(units)]
    if unknown or not units:
        raise EvalError(f"--metrics must be a non-empty subset of {UNITS}")
    for u in units:
        if u in GT_UNITS and set_name != "feruza_test":
            raise EvalError(f"unit {u} needs recordings: only with --set feruza_test")
        if u in GT_UNITS and gt_wavs is None:
            raise EvalError(f"unit {u} needs --gt-wavs")
    if is_reference and "world" in units:
        raise EvalError("the ground-truth run compares the recordings with themselves: unit world is refused")
    fac = {**FACTORIES, **dict(factories or {})}
    for key in ("world_backend", "utmos_item", "utmos_cfg"):
        if not isinstance(fac[key], str):
            raise EvalError(f"factory {key} must be a 'module:function' name (it runs in spawned workers)")

    ref_norm = {uid: score_norm(text) for uid, text in refs}
    ref_strict = {uid: score_norm_strict(text) for uid, text in refs}
    empty = [uid for uid in ref_norm if not ref_norm[uid] or not ref_strict[uid]]
    if empty:
        raise EvalError(f"{len(empty)} references are empty after score_norm (first: {empty[0]})")
    ids = sorted(ref_norm)
    rcounts = {u: ref_counts(ref_norm[u]) for u in ids}
    refs_hash = sha256_obj(sorted((u, ref_norm[u], ref_strict[u]) for u in ids))
    paths = {u: wavs / f"{u}.wav" for u in ids}
    if synth_json == "auto":
        sj: Path | None = wavs / SYNTH_JSON
    elif synth_json in (None, "none"):
        sj = None
    else:
        sj = Path(synth_json)
        if not sj.is_file():
            raise EvalError(f"--synth-json {sj} does not exist")
    declared = synth_failures(sj)
    absent = [u for u in ids if not paths[u].is_file()]
    failed = {u: declared[u] for u in absent if u in declared}
    undeclared = [u for u in absent if u not in failed]
    if undeclared and missing == "error":
        raise EvalError(f"{len(undeclared)} of {len(ids)} wavs are missing in {wavs} (first: {undeclared[0]}.wav) "
                        "and not declared failed in a synth.json; finish the synthesis, or pass --missing fail to "
                        "count them as failures")
    listed_with_wav = sum(1 for u in ids if u in declared and u not in failed)
    gt_paths = {u: gt_wavs / f"{u}.wav" for u in ids} if gt_wavs is not None else None
    if gt_paths is not None:
        gone = [u for u in ids if not gt_paths[u].is_file()]
        if gone:
            raise EvalError(f"{len(gone)} ground-truth wavs are missing in {gt_wavs} (first: {gone[0]}.wav)")
    fingerprint = audio_fingerprint(paths, failed)
    scores_check = None
    if scores not in (None, "none"):
        sdir = out.parent / f"{set_name}_scores" if scores == "auto" else Path(scores)
        scfg = read_json(sdir / "config.json", default=None)
        if not scfg:
            raise EvalError(f"--scores {scores}: {sdir} has no eval.score config.json; score these outputs with "
                            "eval.score first (L1), or pass --scores none")
        for key, mine in (("refs_sha256", refs_hash), ("lufs", lufs), ("audio_fingerprint", fingerprint)):
            if scfg.get(key) != mine:
                raise EvalError(f"{sdir}: eval.score ran with another {key} than this run; the metrics must describe "
                                "the CER-scored audio under the same loudness rule (use the same --lufs / --refs, "
                                "or score again)")
        scores_check = {"dir": rel(sdir), "ok": True, "compared": ["audio_fingerprint", "lufs", "refs_sha256"]}
    prov = code_provenance(REPO_ROOT)
    cfg: dict[str, Any] = {
        "created_at": utc_now(), "system": system, "set": set_name, "wavs": rel(wavs),
        "gt_wavs": rel(gt_wavs) if gt_wavs is not None else None, "is_reference": bool(is_reference),
        "refs": refs_label, "ref_field": ref_field, "refs_sha256": refs_hash, "n_ids": len(ids), "lufs": lufs,
        "missing": missing, "synth_json": rel(sj) if sj is not None and sj.is_file() else None,
        "audio_fingerprint": fingerprint,
        "gt_audio_fingerprint": audio_fingerprint(gt_paths, {}) if gt_paths is not None else None,
        "metrics54_version": METRICS54_VERSION, **prov, "scores_check": scores_check,
        "units": {u: {"settings": unit_settings(u, folds, reps), "identity": None} for u in units}}
    out.mkdir(parents=True, exist_ok=True)
    with out_lock(out), sigterm_exit():
        cfg = _check_config(out, cfg)
        store = JsonlAppender(out / ROWS)
        rows = store.load()
        prev = read_json(out / SUMMARY, default={}) or {}
        ctx = _Ctx(out=out, cfg=cfg, ids=ids, paths=paths, gt_paths=gt_paths, failed=failed, lufs=lufs,
                   is_reference=is_reference, store=store, done={(r["metric"], r["id"]) for r in rows},
                   factories=fac, device=device, workers=workers, threads=threads_per_worker, verify=verify,
                   ref_counts=rcounts, lane=LanePeak(), units_info=dict(prev.get("units_info") or {}),
                   sessions=list(prev.get("sessions") or []))
        for u in units:
            if u == "dur":
                _unit_dur(ctx)
            elif u == "world":
                _unit_world(ctx)
            elif u == "ecapa":
                _unit_ecapa(ctx)
            else:
                _unit_utmos(ctx, folds)
        rows = store.load()
        cfg = read_json(out / CONFIG)
        rr = read_rate_ref(rate_ref)
        summary = {"updated_at": utc_now(), "system": system, "set": set_name,
                   **summarize(cfg, rows, ids, rr),
                   "units_info": {u: {**(ctx.units_info.get(u) or {"rebuilt_from": CONFIG}),
                                      "identity": (cfg["units"].get(u) or {}).get("identity")}
                                  for u in cfg["units"]},
                   "sessions": ctx.sessions, "config": cfg}
        summary["audio"]["synth_declared_failures"] = len(failed)
        summary["audio"]["synth_listed_but_wav_present"] = listed_with_wav
        write_json(out / SUMMARY, summary)
    return summary


# --------------------------------------------------------------------------------------------- rate-ref

def rate_ref(manifest: Path, out: Path, *, force: bool = False, ref_field: str = "text_norm",
             root: Path = REPO_ROOT) -> dict[str, Any]:
    """Speaking rate of the FeruzaSpeech train split (D2): sums of reference counts and trimmed durations of
    `audio_16k` (prep.audio.trim_span, AudioConfig defaults). Numbers only. An existing file for the same manifest
    and code is kept; one for another manifest or other code is refused unless `force`."""
    from eval.audio import load_clip
    from eval.metrics import ref_counts
    from eval.textnorm import provenance, score_norm
    from prep.audio import AudioConfig, trim_span

    manifest, out, root = Path(manifest), Path(out), Path(root)
    man_sha = sha256_file(manifest)
    code = {f: (sha256_file(root / f) if (root / f).is_file() else None) for f in RATE_REF_CODE_FILES}
    code_sha = {**code, **{f"scoring:{k}": v for k, v in provenance()["files_sha256"].items()}}
    old = read_json(out, default=None)
    if old:
        same = old.get("manifest_sha256") == man_sha and old.get("code_files_sha256") == code_sha
        if same and not force:
            log(f"metrics54 rate-ref: {out} is up to date")
            return old
        if not same and not force:
            raise EvalError(f"{out} was computed from another manifest or other code; pass --force to replace it")
    cfg = AudioConfig()
    n = chars = syls = words = 0
    raw = trimmed = man_dur = 0.0
    t0 = time.time()
    for k, rec in enumerate(iter_jsonl(manifest), 1):
        uid, text = rec.get("id"), rec.get(ref_field)
        if uid is None or text is None or not rec.get("audio_16k"):
            raise EvalError(f"{manifest.name}: record {k} has no id, {ref_field} or audio_16k")
        p = Path(rec["audio_16k"])
        p = p if p.is_absolute() else root / p
        clip = load_clip(p, str(uid), pad=False)
        if clip.failure or clip.wave is None:
            raise EvalError(f"{manifest.name}: record {k} audio is unusable ({clip.failure})")
        rc = ref_counts(score_norm(str(text)))
        span = trim_span(clip.wave, cfg)
        n += 1
        chars += rc["ref_chars"]
        syls += rc["ref_syls"]
        words += rc["ref_words"]
        raw += clip.wave.shape[0] / SR
        trimmed += (span[1] - span[0]) / SR if span is not None else 0.0
        man_dur += float(rec.get("duration") or 0.0)
        if k % 2000 == 0:
            log(f"metrics54 rate-ref: {k} records ({time.time() - t0:.0f} s)")
    if n == 0 or trimmed <= 0:
        raise EvalError(f"{manifest}: no usable records")
    result = {"created_at": utc_now(), "manifest": rel(manifest), "manifest_sha256": man_sha, "ref_field": ref_field,
              "n": n, "chars": chars, "syls": syls, "words": words, "duration_raw_s": round(raw, 3),
              "duration_trim_s": round(trimmed, 3), "manifest_duration_s": round(man_dur, 3),
              "manifest_vs_trim": round(man_dur / trimmed - 1.0, 6), "chars_per_s": chars / trimmed,
              "syls_per_s": syls / trimmed, "words_per_s": words / trimmed,
              "trim": {k: v for k, v in cfg.to_dict().items() if k.startswith("trim_") or k == "sample_rate"},
              "code_files_sha256": code_sha}
    write_json(out, result)
    log(f"metrics54 rate-ref: {n} records, {trimmed / 3600:.2f} h trimmed, {result['chars_per_s']:.3f} chars/s, "
        f"{result['syls_per_s']:.3f} syllables/s -> {out}")
    return result


# --------------------------------------------------------------------------------------------- smoke

def _synthetic() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    t = np.arange(SR) / SR
    return {"tone_220hz_1s": (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
            "white_noise_1s": (0.05 * rng.standard_normal(SR)).astype(np.float32),
            "silence_2s": np.zeros(2 * SR, dtype=np.float32),
            "tone_220hz_0.3s": (0.1 * np.sin(2 * np.pi * 220 * t[: int(0.3 * SR)])).astype(np.float32)}


class _MemThread:
    """lane_memory sampled every `every` s by a daemon thread (smoke only)."""

    def __init__(self, every: float = 2.0):
        self.lane = LanePeak(every=0.0)
        self.every = every
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.lane.sample(force=True)
            self._stop.wait(self.every)

    def __enter__(self) -> "_MemThread":
        self._t.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._t.join(timeout=5)


def smoke(*, device: str | None, n: int, workers: int, threads_per_worker: int, out: Path, manifest: Path,
          gt_wavs: Path, verify: bool = True, factories: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """GPU smoke of every unit on n ground-truth clips and synthetic signals; numbers only (see eval/README.md 7)."""
    import torch

    from eval.metrics54_models import UtmosItems, apply_offline_env, make_worker_init, utmos_seed
    from eval.metrics54_world import (MAX_DTW_CELLS, WorldSettings, backend_from_ref, compare, compare_waves,
                                      resolve_ref, world_features)

    fac = {**FACTORIES, **dict(factories or {})}
    apply_offline_env(REPO_ROOT)
    ids = sorted(str(r["id"]) for r in iter_jsonl(Path(manifest)))[: int(n)]
    if len(ids) < 2:
        raise EvalError(f"{manifest}: need at least 2 ids for the smoke")
    waves = [load_wave(Path(gt_wavs) / f"{u}.wav", u, None) for u in ids]
    syn = _synthetic()
    report: dict[str, Any] = {"started_at": utc_now(), "n_clips": len(ids), "workers": int(workers),
                              "threads_per_worker": int(threads_per_worker), "ids_sha256": sha256_obj(ids),
                              "audio_s": round(sum(len(w) for w in waves) / SR, 2), "checks": {}}
    checks = report["checks"]
    with _MemThread() as mem:
        # durations
        from prep.audio import AudioConfig, trim_span

        spans = [trim_span(w, AudioConfig()) for w in waves]
        raw = [len(w) / SR for w in waves]
        trim = [((sp[1] - sp[0]) / SR if sp else 0.0) for sp in spans]
        report["durations"] = {"raw_s": round(sum(raw), 4), "trim_s": round(sum(trim), 4),
                               "trim_over_raw": sum(trim) / sum(raw), "max_abs_diff_s": max(abs(a - b)
                                                                                            for a, b in zip(raw, trim))}
        # WORLD
        s = WorldSettings()
        backend = backend_from_ref(fac["world_backend"])
        wr: dict[str, Any] = {"versions": backend.versions()}
        x = waves[0]
        wr["mcd_self_db"] = compare_waves(x, x, s, backend)["mcd_db"]
        wr["mcd_half_gain_db"] = compare_waves((0.5 * x).astype(np.float32), x, s, backend)["mcd_db"]
        rng = np.random.default_rng(0)
        noise = rng.standard_normal(len(x)).astype(np.float32)
        noise *= np.sqrt(np.mean(x.astype(np.float64) ** 2) / np.mean(noise.astype(np.float64) ** 2) / 10 ** 3)
        wr["mcd_noise_30db_db"] = compare_waves((x + noise).astype(np.float32), x, s, backend)["mcd_db"]
        t0 = time.time()
        f0s = [world_features(w, s, backend)[0] for w in waves]
        feat_s = time.time() - t0
        voiced = np.concatenate([f[f > 0] for f in f0s]) if f0s else np.zeros(0)
        wr["gt_median_f0_hz"] = float(np.median(voiced)) if voiced.size else None
        wr["gt_voiced_share"] = float(sum(int((f > 0).sum()) for f in f0s) / max(1, sum(len(f) for f in f0s)))
        wr["analysis_s_per_audio_s"] = feat_s / report["audio_s"] if report["audio_s"] else None
        k_long = int(np.argmax([len(w) for w in waves]))
        f0_l, mc_l = world_features(waves[k_long], s, backend)
        idx = np.floor(np.arange(int(1.5 * len(f0_l))) / 1.5).astype(np.int64)
        t0 = time.time()
        res = compare(f0_l[idx], mc_l[idx], f0_l, mc_l, s, MAX_DTW_CELLS)
        wr["dtw_stretch_1p5"] = {"frames": [int(len(idx)), int(len(f0_l))], "wall_s": round(time.time() - t0, 3),
                                 "mcd_db": res["mcd_db"]}
        report["world"] = wr
        checks["world_self_zero"] = wr["mcd_self_db"] is not None and abs(wr["mcd_self_db"]) < 1e-9
        checks["world_gain_invariant"] = wr["mcd_half_gain_db"] is not None and wr["mcd_half_gain_db"] < 0.05
        # ECAPA
        cuda = _cuda_peaks_reset()
        t0 = time.time()
        enc = _resolve_obj(fac["ecapa"])(device=device, verify=verify)
        er: dict[str, Any] = {"identity": enc.identity(), "load_s": round(time.time() - t0, 2)}
        t0 = time.time()
        E = np.stack([np.asarray(enc.embed(w), dtype=np.float64) for w in waves])
        er["s_per_clip"] = round((time.time() - t0) / len(waves), 4)
        En = E / np.linalg.norm(E, axis=1, keepdims=True)
        C = En @ En.T
        er["gt_offdiag_cos_mean"] = float((C.sum() - np.trace(C)) / (len(ids) * (len(ids) - 1)))
        for key in ("tone_220hz_1s", "white_noise_1s"):
            e = np.asarray(enc.embed(syn[key]), dtype=np.float64)
            er[f"cos_gt_vs_{key}_mean"] = float(np.mean([_cos(e, g) for g in E]))
        er["repeat_identical"] = bool(np.array_equal(np.asarray(enc.embed(waves[0])), E[0]))
        if cuda:
            er["peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        er["info"] = enc.info()
        enc.close()
        report["ecapa"] = er
        checks["ecapa_repeat_identical"] = er["repeat_identical"]
        # UTMOS
        cuda = _cuda_peaks_reset()
        t0 = time.time()
        scorer = _resolve_obj(fac["utmos"])(device=device, folds=DEFAULT_FOLDS, verify=verify)
        ur: dict[str, Any] = {"identity": scorer.identity(), "build_s": round(time.time() - t0, 2)}
        try:
            scorer.load_fold(0)
            cfg = resolve_ref(fac["utmos_cfg"])()
            build = resolve_ref(fac["utmos_item"])
            diffs, ours, rss_diff, up_rss_diff, rss_share = [], [], [], [], []
            for u, w in zip(ids, waves):
                seed = utmos_seed(0, 0, u)
                v = float(scorer.forward(*build(cfg, w, seed)))
                ours.append(v)
                up_false = scorer.upstream_predict(w, seed, False)
                diffs.append(abs(v - up_false))
                # what the heuristic changes when it is really applied to the item (U2) ...
                rss_diff.append(float(scorer.forward(*build(cfg, w, seed, remove_silent_section=True))) - v)
                # ... and what upstream predict(remove_silent_section=True) changes (expected 0 at cc2700db)
                up_rss_diff.append(scorer.upstream_predict(w, seed, True) - up_false)
                rss_share.append(scorer.silent_removed_share(w))
            again = float(scorer.forward(*build(cfg, waves[0], utmos_seed(0, 0, ids[0]))))
            ur["fidelity_max_abs_diff"] = max(diffs)
            ur["repeat_identical"] = again == ours[0]
            ur["fold0_mean"] = float(np.mean(ours))
            ur["remove_silent_section_true_minus_false"] = {"mean": float(np.mean(rss_diff)),
                                                            "max_abs": float(np.max(np.abs(rss_diff)))}
            ur["upstream_predict_flag_true_minus_false"] = {"mean": float(np.mean(up_rss_diff)),
                                                            "max_abs": float(np.max(np.abs(up_rss_diff)))}
            ur["remove_silent_section_share_removed_mean"] = float(np.mean(rss_share))
            ur["synthetic_fold0"] = {k: float(scorer.forward(*build(cfg, w, utmos_seed(0, 0, k))))
                                     for k, w in syn.items()}
            for label, W, folds_ in (("workers0_fold0", 0, (0,)),
                                     (f"workers{int(workers)}_all_folds", int(workers), DEFAULT_FOLDS)):
                items = [(f, 0, u, str(Path(gt_wavs) / f"{u}.wav"), utmos_seed(f, 0, u)) for f in folds_ for u in ids]
                ds = UtmosItems(items, None, builder=fac["utmos_item"], cfg_builder=fac["utmos_cfg"])
                loader = torch.utils.data.DataLoader(
                    ds, batch_size=None, shuffle=False, num_workers=W, multiprocessing_context="spawn" if W else None,
                    persistent_workers=W > 0, prefetch_factor=2 if W else None,
                    worker_init_fn=make_worker_init(threads_per_worker) if W else None, pin_memory=False)
                per_fold: dict[int, list[float]] = {}
                t0 = time.time()
                with child_threads(threads_per_worker):
                    it = iter(loader)
                try:
                    for x1, x2, d, k in it:
                        f = items[int(k)][0]
                        if scorer_fold(scorer) != f:
                            scorer.load_fold(f)
                        per_fold.setdefault(f, []).append(float(scorer.forward(x1, x2, d)))
                finally:
                    shutdown = getattr(it, "_shutdown_workers", None)
                    if shutdown is not None:
                        shutdown()
                wall = time.time() - t0
                ur[label] = {"items": len(items), "wall_s": round(wall, 2),
                             "items_per_s": round(len(items) / wall, 3) if wall > 0 else None,
                             "per_fold_mean": {str(f): float(np.mean(v)) for f, v in per_fold.items()}}
                # fold 0 of both loops has exactly the items of the fidelity loop (same ids, seeds rep 0): the
                # values must not depend on the worker count (items built in spawned workers with their own
                # BLAS thread count vs. in the main process)
                f0_vals = per_fold.get(0) or []
                ur[label]["identical_to_fidelity_loop"] = f0_vals == ours
                ur[label]["fold0_max_abs_diff_vs_fidelity_loop"] = (
                    float(np.max(np.abs(np.asarray(f0_vals) - np.asarray(ours)))) if len(f0_vals) == len(ours)
                    else None)
            if cuda:
                ur["peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
                ur["peak_vram_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
            ur["info"] = scorer.info()
        finally:
            scorer.close()
        report["utmos"] = ur
        checks["utmos_fidelity"] = ur["fidelity_max_abs_diff"] <= 1e-4
        checks["utmos_repeat_identical"] = bool(ur["repeat_identical"])
        checks["utmos_workers0_identical"] = bool(ur["workers0_fold0"].get("identical_to_fidelity_loop"))
        w_diff = ur[f"workers{int(workers)}_all_folds"].get("fold0_max_abs_diff_vs_fidelity_loop")
        checks["utmos_workers_match"] = w_diff is not None and w_diff <= 1e-4
        mem.lane.sample(force=True)
        report["lane_peak_vmdata_gib"] = mem.lane.peak
    report["finished_at"] = utc_now()
    report["ok"] = all(bool(v) for v in checks.values())
    write_json(Path(out), report)
    log(f"metrics54 smoke: {'ok' if report['ok'] else 'FAILED'} {checks} -> {out}")
    return report


# --------------------------------------------------------------------------------------------- check-env

def check_env(write: Path | None = None) -> dict[str, Any]:
    """Imports and tiny calls of envs/metrics (no weights); `ok` is False if anything failed."""
    import importlib
    import sysconfig

    from eval.metrics54_download import CODE_PINS

    rep: dict[str, Any] = {"checked_at": utc_now(), "python": sys.version.split()[0],
                           "python_h": Path(sysconfig.get_paths()["include"], "Python.h").is_file()}

    def step(name: str, fn: Callable[[], Any]) -> None:
        try:
            rep[name] = fn()
        except Exception as e:  # noqa: BLE001 - report only
            rep[name] = f"FAILED {type(e).__name__}: {e}"

    for mod in ("torch", "torchvision", "torchaudio", "transformers", "timm", "librosa", "numba", "speechbrain",
                "hyperpyyaml", "pyworld", "pysptk", "numpy", "scipy", "soundfile", "soxr", "pyloudnorm"):
        step(f"import {mod}", lambda m=mod: getattr(importlib.import_module(m), "__version__", "ok"))

    def cuda() -> Any:
        import torch

        return {"available": torch.cuda.is_available(), "build": torch.version.cuda}

    step("cuda", cuda)

    def commit() -> Any:
        from eval.metrics54_models import utmosv2_commit

        got = utmosv2_commit()
        if got != CODE_PINS["utmosv2_commit"]:
            raise EvalError(f"utmosv2 commit {got} != {CODE_PINS['utmosv2_commit']}")
        return got

    step("utmosv2 commit", commit)

    def nms() -> Any:
        import torch
        import torchvision

        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.9]])
        return [int(i) for i in torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8]), 0.5)]

    step("torchvision.ops.nms", nms)

    def effnet() -> Any:
        import timm

        m = timm.create_model("tf_efficientnetv2_s.in21k_ft_in1k", pretrained=False)
        return int(sum(p.numel() for p in m.parameters()))

    step("timm tf_efficientnetv2_s parameters", effnet)

    def mel() -> Any:
        import librosa

        t = np.arange(SR) / SR
        spec = librosa.feature.melspectrogram(y=(0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr=SR,
                                              n_fft=4096, hop_length=32, win_length=4096, n_mels=512)
        if tuple(spec.shape) != (512, 501):
            raise EvalError(f"melspectrogram shape {spec.shape}")
        return list(spec.shape)

    step("librosa melspectrogram", mel)

    def ucfg() -> Any:
        from eval.metrics54_models import utmos_cfg

        c = utmos_cfg()
        return {"dataset": c.dataset.name, "model": c.model.name, "remove_silent_section":
                c.dataset.remove_silent_section, "phase": c.phase}

    step("utmos_cfg", ucfg)

    def harvest() -> Any:
        import pyworld

        t = np.arange(SR) / SR
        x = ((2 * ((200 * t) % 1.0) - 1) * 0.3 * 32768).astype(np.float64)
        f0, _ = pyworld.harvest(x, SR, f0_floor=71.0, f0_ceil=800.0, frame_period=5.0)
        med = float(np.median(f0[f0 > 0]))
        if abs(med / 200.0 - 1) > 0.02:
            raise EvalError(f"harvest median {med:.1f} Hz")
        return med

    step("pyworld.harvest 200 Hz sawtooth", harvest)

    def fft() -> Any:
        import pyworld

        v = int(pyworld.get_cheaptrick_fft_size(SR, 71.0))
        if v != 1024:
            raise EvalError(f"get_cheaptrick_fft_size {v}")
        return v

    step("pyworld.get_cheaptrick_fft_size", fft)

    def flat() -> Any:
        import pysptk

        mc = pysptk.sp2mc(np.ones((2, 513)), order=24, alpha=0.42)
        m = float(np.max(np.abs(mc[:, 1:])))
        if m >= 1e-8:
            raise EvalError(f"sp2mc of a flat spectrum: max |c1..c24| {m}")
        return m

    step("pysptk.sp2mc flat", flat)

    def sb() -> Any:
        from speechbrain.inference.classifiers import EncoderClassifier  # noqa: F401

        return "ok"

    step("speechbrain EncoderClassifier", sb)
    for mod in ("eval.metrics54", "eval.metrics54_world", "eval.metrics54_models", "eval.metrics54_download",
                "eval.metrics54_table", "eval.score", "eval.audio", "prep.audio"):
        step(f"import {mod}", lambda m=mod: (importlib.import_module(m), "ok")[1])
    failed = [k for k, v in rep.items() if isinstance(v, str) and v.startswith("FAILED")]
    rep["failed"] = failed
    rep["ok"] = not failed
    if write is not None:
        write_json(Path(write), rep)
    return rep


# --------------------------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m eval.metrics54", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="PREREG 5.4 metrics of one system on one set (one queue line)")
    p.add_argument("--set", dest="set_name", required=True, choices=SETS)
    p.add_argument("--wavs", required=True, help="directory with <id>.wav (16 kHz system output)")
    p.add_argument("--refs", required=True, help="JSONL with id and text_norm (or TSV id<TAB>text_norm)")
    p.add_argument("--out", required=True)
    p.add_argument("--system", required=True, help="system name (D-039 section 7 naming)")
    p.add_argument("--gt-wavs", default=None, help="ground-truth recordings <id>.wav (feruza_test: world, ecapa)")
    p.add_argument("--metrics", nargs="+", choices=UNITS, default=None,
                   help="units (default: tts_eval dur utmos; feruza_test dur world ecapa utmos; ground truth dur "
                        "utmos ecapa)")
    p.add_argument("--device", default=None, help="cuda in queue lines (a GPU lane without CUDA is an error)")
    p.add_argument("--scores", default="auto", help="auto (<out>/../<set>_scores), none, or an eval.score folder")
    p.add_argument("--lufs", type=float, default=None, help="must equal the eval.score folder's lufs (L1)")
    p.add_argument("--missing", choices=("error", "fail"), default="error")
    p.add_argument("--synth-json", default="auto")
    p.add_argument("--ids", default=None, help="only these ids (one per line)")
    p.add_argument("--ref-field", default="text_norm")
    p.add_argument("--workers", type=int, default=6, help="spawned workers (0 = single process; at most 8)")
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--utmos-folds", type=int, nargs="+", default=list(DEFAULT_FOLDS))
    p.add_argument("--utmos-reps", type=int, default=1)
    p.add_argument("--rate-ref", default=DEFAULT_RATE_REF)
    p.add_argument("--no-verify", action="store_true", help="do not re-hash the weights at load")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("rate-ref", help="speaking rate of the FeruzaSpeech train split (CPU queue line)")
    p.add_argument("--manifest", default="data/manifests/feruza_train.jsonl")
    p.add_argument("--out", default=DEFAULT_RATE_REF)
    p.add_argument("--ref-field", default="text_norm")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_rate_ref)
    p = sub.add_parser("smoke", help="GPU smoke of every unit (numbers only)")
    p.add_argument("--device", default=None)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads-per-worker", type=int, default=2)
    p.add_argument("--manifest", default="data/manifests/feruza_test.jsonl")
    p.add_argument("--gt-wavs", default="data/processed/feruza/wav16k")
    p.add_argument("--out", default="experiments/metrics54_smoke/smoke.json")
    p.add_argument("--no-verify", action="store_true")
    p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("check-env", help="imports and tiny calls of envs/metrics (no weights)")
    p.add_argument("--write", default=None)
    p.set_defaults(fn=cmd_check_env)
    return ap


def cmd_run(args: argparse.Namespace) -> int:
    refs_path = resolve(args.refs)
    refs = read_refs(refs_path, field=args.ref_field)
    if args.ids:
        want = read_ids(resolve(args.ids))
        have = dict(refs)
        gone = [i for i in want if i not in have]
        if gone:
            raise EvalError(f"{len(gone)} --ids are not in {refs_path.name} (first: {gone[0]})")
        refs = [(i, have[i]) for i in want]
    synth_json = args.synth_json if args.synth_json in ("auto", "none") else resolve(args.synth_json)
    scores = args.scores if args.scores in ("auto", "none") else resolve(args.scores)
    s = run(set_name=args.set_name, wavs=resolve(args.wavs), refs=refs, out=resolve(args.out), system=args.system,
            gt_wavs=resolve(args.gt_wavs) if args.gt_wavs else None, units=args.metrics, device=args.device,
            scores=scores, lufs=args.lufs, missing=args.missing, synth_json=synth_json, workers=args.workers,
            threads_per_worker=args.threads_per_worker, folds=args.utmos_folds, reps=args.utmos_reps,
            verify=not args.no_verify, rate_ref=resolve(args.rate_ref) if args.rate_ref else None,
            refs_label=f"{rel(refs_path)} sha256 {sha256_file(refs_path)[:16]}", ref_field=args.ref_field,
            factories=FACTORIES)
    u = s.get("utmos") or {}
    dd = s.get("duration") or {}
    log(f"done {args.system} {args.set_name}: utmos {u.get('mean')}, duration ratio (rate) "
        f"{(dd.get('ratio_rate_chars') or {}).get('corpus')}, (gt) {(dd.get('ratio_gt') or {}).get('corpus')}")
    return 0


def cmd_rate_ref(args: argparse.Namespace) -> int:
    rate_ref(resolve(args.manifest), resolve(args.out), force=args.force, ref_field=args.ref_field)
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    rep = smoke(device=args.device, n=args.n, workers=args.workers, threads_per_worker=args.threads_per_worker,
                out=resolve(args.out), manifest=resolve(args.manifest), gt_wavs=resolve(args.gt_wavs),
                verify=not args.no_verify, factories=FACTORIES)
    return 0 if rep["ok"] else 1


def cmd_check_env(args: argparse.Namespace) -> int:
    rep = check_env(Path(args.write) if args.write else None)
    print(json.dumps(rep, indent=2, default=str))
    return 0 if rep["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    stdout_utf8()
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except EvalError as e:
        log(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
