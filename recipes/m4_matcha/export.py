"""Filelists and mel statistics for the Matcha runs (CONTRACTS 4.1 "Filelists"; research notes A.5, A.8).

Layout (git-ignored, because the token strings are derived from FeruzaSpeech transcripts):

    data/processed/matcha/filelists/<variant>/<subset>.txt    `<abs path wav22k>|<space-joined tokens>`
    data/processed/matcha/filelists/<variant>/val.txt         from feruza_val.jsonl
    data/processed/matcha/filelists/<variant>/export.json     counts, hours, sha256s, skipped ids (no text)
    data/processed/matcha/stats/<subset>.json                 mel_mean / mel_std of the subset's train audio

Rules:
- A filelist is a deterministic function of (manifest, frontend). Export never silently replaces an existing
  filelist with different content (another run may be training on it); `--force` does. `ensure_exported`
  (called by `train`) writes missing files and refuses stale ones. `peek_exported` (`train --dry-run` /
  `--print-overrides`) only reads: it never writes a file or computes statistics.
- Export, and therefore statistics, run inside Slurm jobs (D-018), as a queue line or through a `train` line.
- Statistics reproduce `matcha/utils/generate_data_statistics.py:compute_data_statistics` over the TRAIN filelist
  of the subset: mean = sum(mel) / (frames * 80), std = sqrt(sum(mel^2) / (frames * 80) - mean^2), on the
  unnormalized log-mel of the raw waveform (soundfile float32 == torchaudio.load scaling, int16 / 32768).
  Accumulation is float64 per file (upstream sums float32 batches; the difference is in the 6th digit).
"""

from __future__ import annotations

import math
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from recipes.m4_matcha import tokens as T
from recipes.m4_matcha.common import (MANIFEST_DIR, SUBSET_MANIFESTS, SUBSETS, VAL_MANIFEST, VARIANTS, RecipeError,
                                      atomic_write_text, iter_jsonl, log, read_json, sha256_file, sha256_lines,
                                      utc_now, write_json)

EXPORT_DIR = Path("data") / "processed" / "matcha"
SAMPLE_RATE = 22050
N_MELS = 80
SMOKE_SEED = 20261126  # the split seed (CONTRACTS 3.2 step 8); the smoke sample is fixed across variants and models


# --------------------------------------------------------------------------------------------- paths

def manifest_path(root: Path, subset: str) -> Path:
    if subset == "val":
        return Path(root) / MANIFEST_DIR / VAL_MANIFEST
    if subset not in SUBSET_MANIFESTS:
        raise RecipeError(f"subset must be one of {SUBSETS}, got {subset!r}")
    return Path(root) / MANIFEST_DIR / SUBSET_MANIFESTS[subset]


def filelist_dir(root: Path, variant: str) -> Path:
    if variant not in VARIANTS:
        raise RecipeError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return Path(root) / EXPORT_DIR / "filelists" / variant


def filelist_path(root: Path, variant: str, subset: str) -> Path:
    return filelist_dir(root, variant) / f"{subset}.txt"


def stats_path(root: Path, subset: str) -> Path:
    return Path(root) / EXPORT_DIR / "stats" / f"{subset}.json"


# --------------------------------------------------------------------------------------------- filelists

def build_filelist(manifest: Path, variant: str, root: Path, *, check_audio: bool = True
                   ) -> tuple[list[str], dict[str, Any]]:
    """Filelist lines for one manifest plus an info dict (counts, hours, skipped ids with the error type)."""
    manifest = Path(manifest)
    if not manifest.is_file():
        raise RecipeError(f"manifest not found: {manifest}")
    root = Path(root).resolve()
    lines, info = build_filelist_from_records(iter_jsonl(manifest), variant, root, label=manifest.name,
                                              check_audio=check_audio)
    rel_manifest = manifest.resolve()
    info = {
        "manifest": rel_manifest.relative_to(root).as_posix() if rel_manifest.is_relative_to(root) else str(manifest),
        "manifest_sha256": sha256_file(manifest),
        **info,
    }
    return lines, info


def build_filelist_from_records(records, variant: str, root: Path, *, label: str = "records",
                                check_audio: bool = True) -> tuple[list[str], dict[str, Any]]:
    """Core of `build_filelist` for an iterable of manifest records."""
    lines: list[str] = []
    skipped: list[dict[str, str]] = []
    seconds = 0.0
    max_dur = 0.0
    n_rows = 0
    for rec in records:
        n_rows += 1
        rid = str(rec.get("id"))
        audio = rec.get("audio_22k")
        if not audio:
            raise RecipeError(f"{label}: record {rid} has no audio_22k")
        wav = (Path(root) / audio).resolve()
        if check_audio and not wav.is_file():
            skipped.append({"id": rid, "reason": "missing_audio"})
            continue
        try:
            tok = T.token_string(str(rec.get("text_norm") or ""), variant)
        except KeyError as e:  # OOV token: the token itself (one symbol, not transcript text) is recorded
            skipped.append({"id": rid, "reason": "oov", "token": str(e)[:16]})
            continue
        except (RecipeError, ValueError) as e:
            skipped.append({"id": rid, "reason": type(e).__name__})
            continue
        lines.append(f"{wav.as_posix()}|{tok}")
        dur = float(rec.get("duration") or 0.0)
        seconds += dur
        max_dur = max(max_dur, dur)
    info = {
        "n_rows": n_rows,
        "n_items": len(lines),
        "hours": round(seconds / 3600.0, 4),
        "max_duration_s": round(max_dur, 3),
        "skipped": skipped,
        "filelist_sha256": sha256_lines(lines),
        "audio_list_sha256": sha256_lines(line.split("|", 1)[0] for line in lines),
        "vocab_sha256": T.vocab_sha256(variant),
        "n_vocab": len(T.get_vocab(variant)),
    }
    return lines, info


def _check_skips(info: dict[str, Any], max_skip_frac: float, label: str) -> None:
    n_skip = len(info["skipped"])
    if n_skip and n_skip > max_skip_frac * max(1, info["n_rows"]):
        reasons: dict[str, int] = {}
        for s in info["skipped"]:
            reasons[s["reason"]] = reasons.get(s["reason"], 0) + 1
        raise RecipeError(f"{label}: {n_skip} of {info['n_rows']} items cannot be exported {reasons} "
                          f"(allowed fraction {max_skip_frac}); see ids with --report")


def write_filelist(path: Path, lines: list[str], *, force: bool) -> str:
    """Write unless an identical file exists. Returns "written" / "unchanged"; raises on a stale file."""
    path = Path(path)
    new_sha = sha256_lines(lines)
    if path.is_file():
        old_sha = sha256_file(path)
        if old_sha == new_sha:
            return "unchanged"
        if not force:
            raise RecipeError(f"{path} exists with different content (manifest or frontend changed). Runs may be "
                              "using it; re-export deliberately with `export --force` (and start new runs).")
    atomic_write_text(path, "".join(line + "\n" for line in lines))
    return "written"


def export_variant(root: Path, variant: str, subsets: list[str], *, force: bool = False,
                   max_skip_frac: float = 0.0, check_audio: bool = True) -> dict[str, Any]:
    """Filelists of `subsets` plus `val` for one variant; updates `export.json`."""
    root = Path(root).resolve()
    report_path = filelist_dir(root, variant) / "export.json"
    report = read_json(report_path, default={}) or {}
    report.setdefault("variant", variant)
    report.setdefault("subsets", {})
    for subset in list(subsets) + ["val"]:
        lines, info = build_filelist(manifest_path(root, subset), variant, root, check_audio=check_audio)
        _check_skips(info, max_skip_frac, f"{variant}/{subset}")
        status = write_filelist(filelist_path(root, variant, subset), lines, force=force)
        info["filelist"] = filelist_path(root, variant, subset).relative_to(root).as_posix()
        info["status"] = status
        info["exported_at"] = utc_now()
        report["subsets"][subset] = info
        log(f"export {variant}/{subset}: {info['n_items']} items, {info['hours']} h, "
            f"{len(info['skipped'])} skipped, {status}")
    write_json(report_path, report)
    return report


# --------------------------------------------------------------------------------------------- statistics

def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def file_mel_sums(path: str) -> tuple[float, float, int]:
    """(sum, sum of squares, frames) of the benchmark log-mel of one 22050 Hz mono wav."""
    import numpy as np
    import soundfile as sf
    import torch

    from recipes.m4_matcha.matcha_mel import benchmark_mel

    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if sr != SAMPLE_RATE:
        raise RecipeError(f"{path}: sample rate {sr}, expected {SAMPLE_RATE}")
    if audio.ndim != 1:
        raise RecipeError(f"{path}: expected mono audio")
    mel = benchmark_mel(torch.from_numpy(np.ascontiguousarray(audio))[None]).double()
    return float(mel.sum()), float((mel * mel).sum()), int(mel.shape[-1])


def combine_mel_sums(parts: list[tuple[float, float, int]], n_mels: int = N_MELS) -> dict[str, Any]:
    total = sum(p[0] for p in parts)
    total_sq = sum(p[1] for p in parts)
    frames = sum(p[2] for p in parts)
    if frames == 0:
        raise RecipeError("no mel frames")
    n = frames * n_mels
    mean = total / n
    var = total_sq / n - mean * mean
    return {"mel_mean": mean, "mel_std": math.sqrt(max(var, 0.0)), "n_frames": frames, "n_files": len(parts)}


def compute_mel_stats(wav_paths: list[str], workers: int = 8) -> dict[str, Any]:
    if workers and workers > 1 and len(wav_paths) > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=_init_worker) as ex:
            parts = list(ex.map(file_mel_sums, wav_paths, chunksize=32))
    else:
        parts = [file_mel_sums(p) for p in wav_paths]
    return combine_mel_sums(parts)


def read_filelist(path: Path) -> list[list[str]]:
    """Same parsing as `matcha.data.text_mel_datamodule.parse_filelist`."""
    with open(path, encoding="utf-8") as f:
        return [line.strip().split("|") for line in f]


def ensure_stats(root: Path, subset: str, train_filelist: Path, *, workers: int = 8, force: bool = False
                 ) -> dict[str, Any]:
    """Statistics of the subset's train audio; recomputed when missing or when the audio list changed."""
    path = stats_path(root, subset)
    wavs = [row[0] for row in read_filelist(train_filelist)]
    audio_sha = sha256_lines(wavs)
    cur = read_json(path, default=None)
    if cur and cur.get("audio_list_sha256") == audio_sha and not force:
        return cur
    if cur and not force:
        raise RecipeError(f"{path} was computed on a different audio list; recompute with `export --force`")
    log(f"stats {subset}: computing mel statistics over {len(wavs)} files ({workers} workers)")
    stats = compute_mel_stats(wavs, workers=workers)
    stats.update({
        "subset": subset,
        "audio_list_sha256": audio_sha,
        "filelist": Path(train_filelist).resolve().relative_to(Path(root).resolve()).as_posix()
        if Path(train_filelist).resolve().is_relative_to(Path(root).resolve()) else str(train_filelist),
        "method": "matcha/utils/generate_data_statistics.py compute_data_statistics, float64 per-file sums",
        "computed_at": utc_now(),
    })
    write_json(path, stats)
    log(f"stats {subset}: mel_mean {stats['mel_mean']:.6f} mel_std {stats['mel_std']:.6f}")
    return stats


def export(root: Path, variants: list[str], subsets: list[str], *, workers: int = 8, force: bool = False,
           max_skip_frac: float = 0.0, check_audio: bool = True) -> dict[str, Any]:
    """`run.py export`: filelists for every (variant, subset) and the statistics of every subset."""
    out: dict[str, Any] = {"variants": {}, "stats": {}}
    for v in variants:
        out["variants"][v] = export_variant(root, v, subsets, force=force, max_skip_frac=max_skip_frac,
                                            check_audio=check_audio)
    for s in subsets:
        # The audio list is identical for all variants unless a variant skipped items; use the first variant.
        out["stats"][s] = ensure_stats(root, s, filelist_path(root, variants[0], s), workers=workers, force=force)
    return out


def smoke_records(root: Path, minutes: float, seed: int = SMOKE_SEED) -> list[dict[str, Any]]:
    """The smoke subset (spec 9.2.1, "30 daqiqalik qism-to'plam"): a fixed random sample of feruza_train_2h.jsonl
    with at least `minutes` of audio. The manifest is written sorted by id (prep/feruza.py), so its prefix would be
    the lowest ids only; the records are therefore sorted by id, shuffled with `random.Random(seed)` and the
    shortest prefix of that order with >= `minutes` is taken. Falls back to feruza_train.jsonl."""
    for subset in ("2h", "full"):
        path = manifest_path(root, subset)
        if path.is_file():
            recs = sorted(iter_jsonl(path), key=lambda r: str(r.get("id")))
            random.Random(seed).shuffle(recs)
            out, total = [], 0.0
            for rec in recs:
                out.append(rec)
                total += float(rec.get("duration") or 0.0)
                if total >= minutes * 60.0:
                    break
            return out
    raise RecipeError("neither feruza_train_2h.jsonl nor feruza_train.jsonl exists")


def _rel(path: Path, root: Path) -> str:
    path = Path(path).resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def peek_exported(root: Path, variant: str, subset: str, *, max_skip_frac: float = 0.0) -> dict[str, Any]:
    """Read-only counterpart of `ensure_exported` for `train --dry-run` / `--print-overrides`.

    Nothing is written and no statistics are computed (D-018: heavy work only inside Slurm jobs). The filelists
    are rebuilt in memory (tokenisation only) and compared with the files on disk. Raises RecipeError when the
    filelists or the statistics are missing or stale; `export` (or the `train` line itself) creates them inside
    a job.
    """
    root = Path(root).resolve()
    st_path = stats_path(root, subset)
    wanted = [filelist_path(root, variant, subset), filelist_path(root, variant, "val"), st_path]
    missing = [_rel(p, root) for p in wanted if not p.is_file()]
    if missing:
        raise RecipeError(f"{variant}/{subset} is not exported yet (missing {', '.join(missing)}). Export inside "
                          f"a Slurm job: a queue line `... -m recipes.m4_matcha.run export --variants {variant} "
                          f"--subsets {subset}` (a `train` line also exports what is missing); then check again")
    infos = {}
    for s in (subset, "val"):
        lines, info = build_filelist(manifest_path(root, s), variant, root)
        _check_skips(info, max_skip_frac, f"{variant}/{s}")
        fl = filelist_path(root, variant, s)
        if sha256_file(fl) != info["filelist_sha256"]:
            raise RecipeError(f"{fl} differs from what the current manifest and frontend produce; `train` would "
                              "refuse it. Re-export deliberately (`export --force`, inside a job) and use a new --out")
        info["filelist"] = _rel(fl, root)
        info["status"] = "unchanged"
        infos[s] = info
    stats = read_json(st_path, default=None) or {}
    if stats.get("audio_list_sha256") != infos[subset]["audio_list_sha256"]:
        raise RecipeError(f"{st_path} was computed on a different audio list; `train` would refuse it "
                          "(recompute with `export --force` inside a job)")
    return {
        "train_filelist": filelist_path(root, variant, subset),
        "val_filelist": filelist_path(root, variant, "val"),
        "train": infos[subset],
        "val": infos["val"],
        "stats": stats,
    }


def ensure_exported(root: Path, variant: str, subset: str, *, workers: int = 8, max_skip_frac: float = 0.0
                    ) -> dict[str, Any]:
    """Used by `train`: filelists of (variant, subset) and val exist and are current; statistics exist.

    Missing files are created. A filelist whose content differs from what the current manifest and frontend
    produce raises (never changed under a running experiment).
    """
    root = Path(root).resolve()
    report_path = filelist_dir(root, variant) / "export.json"
    report = read_json(report_path, default={}) or {"variant": variant, "subsets": {}}
    infos = {}
    for s in (subset, "val"):
        lines, info = build_filelist(manifest_path(root, s), variant, root)
        _check_skips(info, max_skip_frac, f"{variant}/{s}")
        status = write_filelist(filelist_path(root, variant, s), lines, force=False)
        info["filelist"] = filelist_path(root, variant, s).relative_to(root).as_posix()
        info["status"] = status
        if status == "written" or s not in report.get("subsets", {}):
            info["exported_at"] = utc_now()
            report.setdefault("subsets", {})[s] = info
        infos[s] = info
    write_json(report_path, report)
    stats = ensure_stats(root, subset, filelist_path(root, variant, subset), workers=workers)
    return {
        "train_filelist": filelist_path(root, variant, subset),
        "val_filelist": filelist_path(root, variant, "val"),
        "train": infos[subset],
        "val": infos["val"],
        "stats": stats,
    }
