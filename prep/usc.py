"""USC supplement for RQ4b pre-training (CONTRACTS 3.5, DECISIONS D-016; lower priority than FeruzaSpeech).

    python -m prep.usc --root <repo> --asr-root $ASR_ROOT --steps all
                       [--device cuda] [--workers 24] [--redo STEP,...]

Source (read-only): the ASR project's `data/manifests/usc_train.norm.jsonl`; audio `audio_filepath` relative to the
ASR root (16 kHz FLAC). Steps (done-markers in state/prep/usc/, work files in data/processed/usc/work/):
  copy      rows with duration >= 1 s: FLAC copied to data/processed/usc/raw16k/<id>.flac; the copy must be 16 kHz
            mono and the sha256 of its decoded int16 PCM samples must equal the ASR manifest's audio_sha256 (the
            ASR project hashes the samples, not the FLAC bytes); more than --max-copy-problems (default 1 %)
            failed rows stop the step
  audio     the FeruzaSpeech chain (trim, -23 LUFS + peak guard, WADA-SNR, clipping) -> data/processed/usc/wav16k/
  asr       (GPU) greedy CER of the LARGE char model (models/asr/large_char_s1, from `prep.feruza --steps copy_asr`)
            against the ASR project's own text_norm. That model was trained on USC train, so this CER is optimistic:
            it removes items above the CER threshold, it is not an independent quality estimate.
  filter    duration 1-15 s, clipping, SNR, CER (thresholds as FeruzaSpeech unless overridden); a text_norm the
            frontend tokenizer cannot encode in A, B and C is rejected as text_oov (4 of 100171 rows: a bare c in
            an English brand name or another non-Uzbek token, which the Matcha export would refuse); texts identical or
            near-identical (char 4-gram Jaccard >= 0.8) to a kept FeruzaSpeech dev/test item (val, test, test_rest,
            dev_rest) are dropped. This needs the FeruzaSpeech filter step: the step waits for it up to
            --wait-feruza-filter seconds and then stops, unless --skip-feruza-check (the stats record which);
            data/manifests/usc_pretrain.jsonl, usc_rejected.jsonl, usc_stats.json
  resample  22050 Hz copies of the kept items (data/processed/usc/wav22k/)
text_norm = the ASR text_norm with ʻ (U+02BB) and ʼ (U+02BC) replaced by ASCII ' (USC text has no punctuation).
"""

from __future__ import annotations

import argparse
import functools
import os
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from prep import audio as A
from prep.common import (SEED, SR, PrepError, StepState, clean_tmp_files, histogram, iter_jsonl, json_line, log,
                         percentiles, read_json, read_jsonl, rel, sha256_file, sha256_text, sharded_map, stdout_utf8,
                         utc_now, write_json, write_jsonl)
from prep.filters import FilterConfig, near_duplicate_matches, segment_reasons
from prep.textunits import token_problem

DATASET = "usc"
STEPS = ("copy", "audio", "asr", "filter", "resample")
DEPS: dict[str, tuple[str, ...]] = {"copy": (), "audio": ("copy",), "asr": ("audio",), "filter": ("asr",),
                                    "resample": ("filter",)}
LICENSE = "CC-BY-4.0"
ASR_MANIFEST = Path("data/manifests/usc_train.norm.jsonl")
CLUSTER_ASR_ROOT = Path(os.environ["UZTTS_ASR_ROOT"]) if os.environ.get("UZTTS_ASR_ROOT") else None
USC_FILTERS = FilterConfig(min_duration=1.0, max_duration=15.0)
MANIFEST_KEYS = ("id", "audio", "audio_16k", "audio_22k", "audio_24k", "duration", "text_raw", "text_latin_official",
                 "text_lat", "text_norm", "text_flags", "speaker", "split", "source", "license", "orig_audio",
                 "orig_span", "resegmented", "asr_cer", "snr_db", "lufs_in", "gain_db", "clip_frac", "flags")


@dataclass
class UscConfig:
    root: Path
    asr_root: Path | None = CLUSTER_ASR_ROOT  # None (UZTTS_ASR_ROOT not set): the steps that read the source stop
    model_dir: Path | None = None
    device: str = "cuda"
    precision: str = "auto"
    workers: int = 8
    batch_seconds: float = 600.0
    seed: int = SEED
    audio: A.AudioConfig = field(default_factory=A.AudioConfig)
    filters: FilterConfig = USC_FILTERS
    shard_rows: int = 500
    min_raw_duration: float = 1.0
    max_copy_problem_frac: float = 0.01      # `copy` stops when more candidate rows than this fail their checks
    feruza_check: str = "require"            # require | skip: USC-vs-FeruzaSpeech eval text check in `filter`
    wait_feruza_s: float = 0.0               # how long `filter` waits for the FeruzaSpeech filter step

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.asr_root = None if self.asr_root is None else Path(self.asr_root)
        if self.model_dir is None:
            self.model_dir = self.root / "models" / "asr" / "large_char_s1"
        self.model_dir = Path(self.model_dir)
        if self.feruza_check not in ("require", "skip"):
            raise ValueError("feruza_check must be 'require' or 'skip'")


class UscContext:
    def __init__(self, cfg: UscConfig, *, model_factory: Callable[[UscConfig], Any] | None = None) -> None:
        self.cfg = cfg
        self.state = StepState(cfg.root, DATASET)
        self.base = cfg.root / "data" / "processed" / DATASET
        self.work = self.base / "work"
        self.manifests = cfg.root / "data" / "manifests"
        self._model_factory = model_factory
        self._model: Any = None

    def path(self, kind: str, item_id: str) -> Path:
        ext = "flac" if kind == "raw16k" else "wav"
        return self.base / kind / f"{item_id}.{ext}"

    def rel(self, path: Path) -> str:
        return rel(path, self.cfg.root)

    def model(self) -> Any:
        if self._model is None:
            if self._model_factory is not None:
                self._model = self._model_factory(self.cfg)
            else:
                from prep.asr import load_model

                self._model = load_model(self.cfg.model_dir, self.cfg.device, precision=self.cfg.precision)
        return self._model


def to_ascii_apostrophe(text: str) -> str:
    return text.replace("ʻ", "'").replace("ʼ", "'")


def load_source(ctx: UscContext) -> list[dict[str, Any]]:
    if ctx.cfg.asr_root is None:
        raise PrepError("the USC source needs the ASR root: pass --asr-root or set UZTTS_ASR_ROOT")
    path = ctx.cfg.asr_root / ASR_MANIFEST
    if not path.is_file():
        raise PrepError(f"USC manifest not found: {path}")
    rows = read_jsonl(path)
    rows.sort(key=lambda r: r["id"])
    return rows


# --------------------------------------------------------------------------------------------- steps

def pcm_problem(path: Path, expect_sha256: str | None) -> str | None:
    """None when `path` is 16 kHz mono and its decoded int16 PCM hashes to `expect_sha256` (any PCM when that is
    empty); otherwise the reason: `bad_format:<detail>` or `sha256_mismatch`.

    The ASR manifest's `audio_sha256` is the sha256 of the decoded samples (`A.pcm16_sha256`), not of the FLAC bytes.
    """
    try:
        sha = A.pcm16_sha256(path, expect_sr=SR)
    except A.AudioFormatError as err:
        return f"bad_format:{err}"
    if expect_sha256 and sha != expect_sha256:
        return "sha256_mismatch"
    return None


def _copy_shard(items: list[dict[str, Any]], asr_root: str, out_dir: str) -> list[dict[str, Any]]:
    out = []
    for it in items:
        src = Path(asr_root) / it["audio_filepath"]
        dst = Path(out_dir) / f"{it['key']}.flac"
        expect = it.get("audio_sha256")
        rec: dict[str, Any] = {"key": it["key"]}
        if not src.is_file():
            rec["reason"] = "missing_audio"
            out.append(rec)
            continue
        if not (dst.is_file() and expect and pcm_problem(dst, expect) is None):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".partial")
            shutil.copyfile(src, tmp)
            problem = pcm_problem(tmp, expect)
            if problem is not None:
                tmp.unlink(missing_ok=True)
                rec["reason"] = problem
                out.append(rec)
                continue
            tmp.replace(dst)
        rec["copied"] = True
        out.append(rec)
    return out


def step_copy(ctx: UscContext) -> dict[str, Any]:
    rows = load_source(ctx)
    items = [{"key": r["id"], "audio_filepath": r["audio_filepath"], "audio_sha256": r.get("audio_sha256")}
             for r in rows if float(r.get("duration") or 0) >= ctx.cfg.min_raw_duration]
    clean_tmp_files(ctx.base / "raw16k")
    recs = sharded_map(ctx.work, "copy", items, functools.partial(_copy_shard, asr_root=str(ctx.cfg.asr_root),
                                                                  out_dir=str(ctx.base / "raw16k")),
                       shard_size=ctx.cfg.shard_rows, workers=ctx.cfg.workers)
    write_jsonl(ctx.work / "copy.jsonl", recs)
    problems = Counter(r["reason"].split(":")[0] for r in recs if r.get("reason"))
    n_copied = sum(1 for r in recs if r.get("copied"))
    log(f"usc copy: source rows {len(rows)}, >= {ctx.cfg.min_raw_duration:g} s {len(items)}, copied "
        f"{n_copied}, problems {dict(problems)}")
    n_bad = sum(problems.values())
    if items and n_bad > ctx.cfg.max_copy_problem_frac * len(items):
        # A systematic failure (e.g. a checksum convention mismatch) must not end as an empty or tiny USC set.
        raise PrepError(f"usc copy: {n_bad}/{len(items)} rows failed ({dict(problems)}), more than "
                        f"--max-copy-problems {ctx.cfg.max_copy_problem_frac:g}; see {ctx.rel(ctx.work / 'copy.jsonl')}")
    return {"source_rows": len(rows), "source_manifest_sha256": sha256_file(ctx.cfg.asr_root / ASR_MANIFEST),
            "candidates": len(items), "copied": n_copied, "problems": dict(problems),
            "source_hours": round(sum(float(r.get("duration") or 0) for r in rows) / 3600, 3)}


def _usc_audio_shard(items: list[dict[str, Any]], raw_dir: str, out_dir: str, cfg: A.AudioConfig) -> list[dict[str, Any]]:
    out = []
    for it in items:
        rec: dict[str, Any] = {"key": it["key"]}
        try:
            x = A.read_audio(Path(raw_dir) / f"{it['key']}.flac", expect_sr=cfg.sample_rate)
        except A.AudioFormatError as err:
            rec["reason"] = f"bad_format:{err}"
            out.append(rec)
            continue
        y, info = A.process_segment(x, cfg)
        rec.update(info)
        if info["reason"] is None:
            clipped = A.write_wav(Path(out_dir) / f"{it['key']}.wav", y, cfg.sample_rate)
            rec["written"] = True
            if clipped:
                rec["flags"] = sorted(set(rec["flags"]) | {"pcm_clipped"})
        out.append(rec)
    return out


def step_audio(ctx: UscContext) -> dict[str, Any]:
    copied = [r for r in iter_jsonl(ctx.work / "copy.jsonl") if r.get("copied")]
    items = [{"key": r["key"]} for r in copied]
    clean_tmp_files(ctx.base / "wav16k")
    fn = functools.partial(_usc_audio_shard, raw_dir=str(ctx.base / "raw16k"), out_dir=str(ctx.base / "wav16k"),
                           cfg=ctx.cfg.audio)
    recs = sharded_map(ctx.work, "audio", items, fn, shard_size=ctx.cfg.shard_rows, workers=ctx.cfg.workers)
    write_jsonl(ctx.work / "audio.jsonl", recs)
    problems = Counter(r["reason"].split(":")[0] for r in recs if r.get("reason"))
    log(f"usc audio: rows {len(recs)}, written {sum(1 for r in recs if r.get('written'))}, problems {dict(problems)}")
    return {"rows": len(recs), "written": sum(1 for r in recs if r.get("written")), "problems": dict(problems)}


def _usc_asr_shard(items: list[dict[str, Any]], ctx: UscContext) -> list[dict[str, Any]]:
    from prep.asr import cer, run_batches

    model = ctx.model()
    by = {it["key"]: it for it in items}
    out: dict[str, dict[str, Any]] = {}
    for k, lp in run_batches(model, [it["key"] for it in items], lambda k: A.read_audio(ctx.path("wav16k", k)),
                             [it["duration"] for it in items], ctx.cfg.batch_seconds):
        if lp is None:
            out[k] = {"key": k, "asr_cer": None, "error": "out_of_memory"}
            continue
        hyp = model.greedy_text(lp)
        out[k] = {"key": k, "asr_hyp": hyp, "asr_cer": round(cer(by[k]["ref"], hyp), 4)}
    return [out[it["key"]] for it in items]


def step_asr(ctx: UscContext) -> dict[str, Any]:
    if ctx._model_factory is None and not (ctx.cfg.model_dir / "best_model.pt").is_file():
        raise PrepError(f"ASR model not copied yet ({ctx.cfg.model_dir}); run prep.feruza --steps copy_asr first")
    src = {r["id"]: r for r in load_source(ctx)}
    recs_a = [r for r in iter_jsonl(ctx.work / "audio.jsonl") if r.get("written")]
    lo, hi = ctx.cfg.filters.min_duration, ctx.cfg.filters.max_duration
    items = [{"key": r["key"], "duration": r["duration"], "ref": src[r["key"]]["text_norm"]} for r in recs_a
             if lo <= r["duration"] <= hi]          # out-of-range items are rejected anyway: skip their GPU pass
    items.sort(key=lambda it: (-it["duration"], it["key"]))
    recs = sharded_map(ctx.work, "asr", items, functools.partial(_usc_asr_shard, ctx=ctx), shard_size=2000, workers=1)
    write_jsonl(ctx.work / "asr.jsonl", recs)
    cers = [r["asr_cer"] for r in recs if r.get("asr_cer") is not None]
    log(f"usc asr: segments {len(recs)}, median CER {np.median(cers) if cers else 0:.4f}")
    return {"segments": len(recs), "cer": percentiles(cers)}


FERUZA_CANDIDATES = Path("data/processed/feruza/work/candidates.jsonl")


def _feruza_eval_texts(root: Path) -> list[tuple[str, str]] | None:
    """Kept FeruzaSpeech dev/test texts (val, test and their rests), or None before the FeruzaSpeech filter step."""
    if not StepState(root, "feruza").is_done("filter"):
        return None
    path = root / FERUZA_CANDIDATES
    return [(c["id"], c["text_norm"]) for c in iter_jsonl(path) if c["kept"] and c["official_split"] in ("dev", "test")]


def wait_for_feruza(ctx: UscContext, poll_s: float = 30.0) -> list[tuple[str, str]] | None:
    """FeruzaSpeech eval texts for the leakage check; waits up to `wait_feruza_s` for its filter step.

    None only with `feruza_check="skip"`; otherwise a missing FeruzaSpeech filter step is a PrepError."""
    deadline = time.monotonic() + max(0.0, ctx.cfg.wait_feruza_s)
    announced = False
    while True:
        texts = _feruza_eval_texts(ctx.cfg.root)
        if texts is not None or ctx.cfg.feruza_check == "skip":
            return texts
        if time.monotonic() >= deadline:
            raise PrepError("usc filter needs the FeruzaSpeech filter step (state/prep/feruza/filter.done.json) for "
                            "the USC-vs-FeruzaSpeech eval text check; run it first, pass --wait-feruza-filter "
                            "SECONDS, or --skip-feruza-check")
        if not announced:
            log(f"usc filter: waiting up to {ctx.cfg.wait_feruza_s:.0f} s for the FeruzaSpeech filter step")
            announced = True
        time.sleep(min(poll_s, max(0.1, deadline - time.monotonic())))


def step_filter(ctx: UscContext) -> dict[str, Any]:
    feruza = wait_for_feruza(ctx)
    src = {r["id"]: r for r in load_source(ctx)}
    audio = {r["key"]: r for r in iter_jsonl(ctx.work / "audio.jsonl")}
    asr = {r["key"]: r for r in iter_jsonl(ctx.work / "asr.jsonl")}
    copied = {r["key"]: r for r in iter_jsonl(ctx.work / "copy.jsonl")}
    recs: list[dict[str, Any]] = []
    for i, s in sorted(src.items()):
        a = audio.get(i, {})
        rec: dict[str, Any] = {
            "id": i, "audio_16k": ctx.rel(ctx.path("wav16k", i)), "audio_22k": ctx.rel(ctx.path("wav22k", i)),
            "audio_24k": None, "text_raw": s.get("text_raw"), "text_latin_official": s.get("text_raw"),
            "text_lat": s.get("text_raw"), "text_norm": to_ascii_apostrophe(s.get("text_norm") or ""), "text_flags": [],
            "speaker": s.get("speaker_id"), "split": "train", "source": "USC", "license": LICENSE,
            "orig_audio": ctx.rel(ctx.path("raw16k", i)), "resegmented": False, "flags": sorted(a.get("flags", []))}
        rec["audio"] = rec["audio_22k"]
        reasons: list[str] = []
        if i not in copied:
            reasons.append("duration_short")              # below min_raw_duration before the trim
            rec["duration"] = round(float(s.get("duration") or 0), 4)
        elif copied[i].get("reason"):
            reasons.append(copied[i]["reason"].split(":")[0])
        elif a.get("reason"):
            reasons.append(a["reason"].split(":")[0])
        else:
            rec.update({"duration": round(a["n_samples"] / SR, 4), "orig_span": [round(a["trim"][0] / SR, 4),
                                                                                 round(a["trim"][1] / SR, 4)],
                        "snr_db": None if a.get("snr_db") is None else round(a["snr_db"], 2),
                        "lufs_in": None if a.get("lufs_in") is None else round(a["lufs_in"], 2),
                        "gain_db": round(a.get("gain_db", 0.0), 2), "clip_frac": round(a.get("clip_frac", 0.0), 6),
                        "asr_cer": asr.get(i, {}).get("asr_cer")})
            reasons = segment_reasons(rec, ctx.cfg.filters)
            if "asr_missing" in reasons and not (ctx.cfg.filters.min_duration <= rec["duration"]
                                                 <= ctx.cfg.filters.max_duration):
                reasons.remove("asr_missing")
            if rec["text_norm"].strip():
                problem = token_problem(rec["text_norm"])     # e.g. a bare c / w the frontend tokenizer lacks
                if problem:
                    reasons.append(problem)
        rec["reasons"] = reasons
        recs.append(rec)
    leak_check = "skipped (--skip-feruza-check, FeruzaSpeech filter step not done)" if feruza is None else "done"
    feruza_sha = sha256_file(ctx.cfg.root / FERUZA_CANDIDATES) if feruza is not None else None
    leaks: dict[str, tuple[str, float]] = {}
    if feruza is not None:
        kept_q = [(r["id"], r["text_norm"]) for r in recs if not r["reasons"]]
        leaks = near_duplicate_matches(kept_q, feruza, ctx.cfg.filters.near_dup_jaccard, ctx.cfg.filters.near_dup_n)
        by = {r["id"]: r for r in recs}
        for q, (match, sim) in leaks.items():
            by[q]["reasons"].append("feruza_eval_duplicate")
            by[q]["duplicate_of"], by[q]["duplicate_sim"] = match, sim
    else:
        log("WARNING: usc filter: --skip-feruza-check and the FeruzaSpeech filter step is not done; "
            "USC-vs-FeruzaSpeech eval text check skipped")
    kept = [{k: r.get(k) for k in MANIFEST_KEYS} for r in recs if not r["reasons"]]
    rejected = [{**{k: r.get(k) for k in MANIFEST_KEYS}, "audio": None, "audio_22k": None, "reasons": r["reasons"],
                 **({"duplicate_of": r["duplicate_of"]} if "duplicate_of" in r else {})}
                for r in recs if r["reasons"]]
    write_jsonl(ctx.manifests / "usc_pretrain.jsonl", kept)
    write_jsonl(ctx.manifests / "usc_rejected.jsonl", rejected)
    reasons = Counter(x for r in recs for x in r["reasons"])
    durs = [r["duration"] for r in kept]
    stats = {"dataset": "USC (ASR manifest usc_train.norm.jsonl)", "created_at": utc_now(), "seed": ctx.cfg.seed,
             "thresholds": ctx.cfg.filters.to_dict(), "audio": ctx.cfg.audio.to_dict(),
             "source_rows": len(recs), "kept": len(kept), "hours": round(sum(durs) / 3600, 4),
             "speakers": len({r["speaker"] for r in kept}), "reasons": dict(sorted(reasons.items())),
             "duration": percentiles(durs), "duration_hist": histogram(durs, list(range(0, 16))),
             "snr_db": percentiles([r.get("snr_db") for r in recs if r.get("snr_db") is not None]),
             "asr_cer": percentiles([r.get("asr_cer") for r in recs if r.get("asr_cer") is not None]),
             "lufs_in": percentiles([r.get("lufs_in") for r in recs if r.get("lufs_in") is not None]),
             "feruza_eval_text_check": leak_check, "feruza_eval_matches": len(leaks),
             "feruza_candidates_sha256": feruza_sha,
             "note": "ASR CER from the LARGE char model, which was trained on USC train (optimistic)."}
    write_json(ctx.manifests / "usc_stats.json", stats)
    log(f"usc filter: rows {len(recs)}, kept {len(kept)} ({stats['hours']:.2f} h, {stats['speakers']} speakers), "
        f"reasons {dict(reasons)}")
    return {"kept": len(kept), "hours": stats["hours"], "reasons": dict(reasons), "feruza_check": leak_check,
            "feruza_candidates_sha256": feruza_sha}


def _usc_resample_shard(items: list[dict[str, Any]], root: str) -> list[dict[str, Any]]:
    out = []
    for it in items:
        x = A.read_audio(Path(root) / it["src"])
        y = A.resample(x, SR, 22050)
        out.append({"key": it["key"], "clipped": A.write_wav(Path(root) / it["dst"], y, 22050), "n": int(len(y))})
    return out


def step_resample(ctx: UscContext) -> dict[str, Any]:
    items = [{"key": r["id"], "src": r["audio_16k"], "dst": r["audio_22k"]}
             for r in iter_jsonl(ctx.manifests / "usc_pretrain.jsonl")]
    clean_tmp_files(ctx.base / "wav22k")
    out = sharded_map(ctx.work, "resample", items, functools.partial(_usc_resample_shard, root=str(ctx.cfg.root)),
                      shard_size=ctx.cfg.shard_rows, workers=ctx.cfg.workers)
    info = {"files": len(out), "rate": 22050, "quality": "VHQ", "clipped_samples": int(sum(r["clipped"] for r in out))}
    stats_path = ctx.manifests / "usc_stats.json"
    stats = read_json(stats_path, {}) or {}
    stats["resample"] = info
    write_json(stats_path, stats)
    log(f"usc resample: {len(out)} files")
    return info


STEP_FUNCS: dict[str, Callable[[UscContext], dict[str, Any]]] = {
    "copy": step_copy, "audio": step_audio, "asr": step_asr, "filter": step_filter, "resample": step_resample}


def _step_config(ctx: UscContext, step: str) -> dict[str, Any]:
    c = ctx.cfg
    return {"copy": {"asr_root": str(c.asr_root), "min_raw": c.min_raw_duration, "verify": "pcm16_sha256"},
            "audio": {"audio": c.audio.to_dict()},
            "asr": {"lo": c.filters.min_duration, "hi": c.filters.max_duration, "precision": c.precision},
            "filter": {"filters": c.filters.to_dict(), "feruza_check": c.feruza_check,
                       "text_check": "frontend.tokenize A,B,C"}, "resample": {}}[step]


def _clear_work(ctx: UscContext, step: str) -> None:
    if (ctx.work / step).is_dir():
        shutil.rmtree(ctx.work / step)


def run(ctx: UscContext, steps: Sequence[str], redo: Sequence[str] = ()) -> dict[str, Any]:
    unknown = [s for s in list(steps) + list(redo) if s not in STEPS]
    if unknown:
        raise PrepError(f"unknown step(s): {', '.join(unknown)}; known: {', '.join(STEPS)}")
    for s in redo:
        for t in STEPS[STEPS.index(s):]:
            if ctx.state.clear(t):
                log(f"usc redo: cleared done-marker of {t}")
            _clear_work(ctx, t)
    results: dict[str, Any] = {}
    for step in [s for s in STEPS if s in steps]:
        cfg_sha = sha256_text(json_line(_step_config(ctx, step)))
        if ctx.state.is_done(step):
            info = ctx.state.info(step) or {}
            if info.get("config_sha256") != cfg_sha:
                raise PrepError(f"usc step {step} is done with other settings; rerun it with --redo {step}")
            log(f"usc {step}: already done, skipped")
            results[step] = info
            continue
        missing = [d for d in DEPS[step] if not ctx.state.is_done(d)]
        if missing:
            raise PrepError(f"usc step {step} needs {', '.join(missing)} first")
        started = ctx.state.started_config(step)
        if started is not None and started != cfg_sha:
            log(f"usc {step}: an interrupted run with other settings left partial results; they are discarded")
            _clear_work(ctx, step)
        ctx.state.mark_started(step, cfg_sha)
        log(f"usc {step}: start")
        info = STEP_FUNCS[step](ctx)
        ctx.state.mark_done(step, {"config_sha256": cfg_sha, **info})
        results[step] = info
    return results


def main(argv: Sequence[str] | None = None) -> int:
    stdout_utf8()
    p = argparse.ArgumentParser(prog="python -m prep.usc", description=__doc__.split("\n\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--asr-root", type=Path, default=CLUSTER_ASR_ROOT, help="ASR root (default: $UZTTS_ASR_ROOT)")
    p.add_argument("--steps", default="all")
    p.add_argument("--redo", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch-seconds", type=float, default=600.0)
    p.add_argument("--min-snr", type=float, default=USC_FILTERS.min_snr_db)
    p.add_argument("--max-cer", type=float, default=USC_FILTERS.max_asr_cer)
    p.add_argument("--max-clip", type=float, default=USC_FILTERS.max_clip_frac)
    p.add_argument("--model-dir", type=Path, default=None, help="copied ASR model (default models/asr/large_char_s1)")
    p.add_argument("--max-copy-problems", type=float, default=UscConfig.max_copy_problem_frac, metavar="FRAC",
                   help="copy step: stop when more than this fraction of rows is missing, unreadable or fails the "
                        "PCM sha256 check")
    p.add_argument("--wait-feruza-filter", type=float, default=0.0, metavar="SECONDS",
                   help="filter step: wait this long for the FeruzaSpeech filter step (needed for the leakage check)")
    p.add_argument("--skip-feruza-check", action="store_true",
                   help="filter step: run without the USC-vs-FeruzaSpeech eval text check if FeruzaSpeech is not done")
    args = p.parse_args(argv)
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    cfg = UscConfig(root=root, asr_root=args.asr_root, model_dir=args.model_dir, device=args.device,
                    precision=args.precision, workers=args.workers, batch_seconds=args.batch_seconds,
                    filters=replace(USC_FILTERS, min_snr_db=args.min_snr, max_asr_cer=args.max_cer,
                                    max_clip_frac=args.max_clip),
                    max_copy_problem_frac=args.max_copy_problems,
                    feruza_check="skip" if args.skip_feruza_check else "require",
                    wait_feruza_s=args.wait_feruza_filter)
    steps = list(STEPS) if args.steps.strip() == "all" else [s.strip() for s in args.steps.split(",") if s.strip()]
    redo = [s.strip() for s in args.redo.split(",") if s.strip()]
    try:
        run(UscContext(cfg), steps, redo)
    except PrepError as err:
        log(f"ERROR: {err}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
