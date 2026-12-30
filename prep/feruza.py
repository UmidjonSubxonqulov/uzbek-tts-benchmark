"""FeruzaSpeech data pipeline (CONTRACTS 3; spec section 6).

    python -m prep.feruza --root <repo> --steps all|inventory,text,audio,copy_asr,align,asr,filter,split,resample
                          [--device cuda] [--workers 32] [--redo STEP,...] [options]

Steps (each resumable; done-markers in state/prep/feruza/, intermediate JSONL in data/processed/feruza/work/):
  inventory  every TSV row's audio exists and is read (rate, channels, frames); sha256 of every raw file ->
             data/raw/feruzaspeech.sha256 (sha256sum format, paths relative to the dataset root, C byte order)
  text       sentence/clause units of text_cyrillic; cyr2lat + normalize per unit and per row (frontend)
  audio      clipping, trim, -23 LUFS + peak guard, WADA-SNR; rows <= 20 s after the trim are final segments
             (data/processed/feruza/wav16k/fz_<split>_<stem>_0.wav); longer rows go to `align`
  copy_asr   ASR LARGE char model -> models/asr/large_char_s1/ (sha256 checked against best.json), its tokenizer
             and the XLS-R config.json from the ASR project's HF cache (loading needs no network)
  align      (GPU) CTC forced alignment of long rows, cut planning, pieces processed like `audio`
  asr        (GPU) greedy CTC CER of every final segment against text_norm in the ASR alphabet
  filter     duration / clipping / SNR / CER filters, duplicates and train-vs-eval near-duplicates;
             data/manifests/feruza_rejected.jsonl and feruza_review.jsonl
  split      test / val / train / nested subsets (seed 20261126); manifests, feruza_ids.txt, feruza_stats.json
  resample   soxr VHQ 22050 / 24000 Hz copies of every manifest item
`all` runs them in this order. A step needs the done-markers of the steps it reads; `--redo` reruns the named
steps and invalidates everything downstream. Logs carry counts only (no transcript text).
"""

from __future__ import annotations

import argparse
import csv
import functools
import os
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from prep import audio as A
from prep import splits as S
from prep.align import (CUT_MODES, AlignError, CutConfig, align_spans, alignment_score, frame_levels, plan_cuts,
                        word_frame_spans, word_times)
from prep.common import (SEED, SR, PrepError, StepState, atomic_write_text, clean_tmp_files, exclusive_lock,
                         histogram, iter_jsonl, json_line, log, percentiles, read_json, read_jsonl, rel, sha256_file,
                         sha256_text, sharded_map, stdout_utf8, utc_now, write_json, write_jsonl)
from prep.filters import FilterConfig, exact_duplicates, near_duplicate_matches, segment_reasons
from prep.textunits import CLAUSE_MARKS, TextFns, frontend_text_fns, piece_texts, process_row_text

DATASET = "feruza"
OFFICIAL_SPLITS = ("train", "dev", "test")
STEPS = ("inventory", "text", "audio", "copy_asr", "align", "asr", "filter", "split", "resample")
DEPS: dict[str, tuple[str, ...]] = {
    "inventory": (), "text": ("inventory",), "audio": ("inventory",), "copy_asr": (),
    "align": ("text", "audio", "copy_asr"), "asr": ("text", "audio", "align", "copy_asr"),
    "filter": ("text", "audio", "align", "asr"), "split": ("filter",), "resample": ("split",),
}
MANIFEST_NAMES = ("train", "val", "test", "test_rest", "dev_rest", "train_2h", "train_10h")
LICENSE = "FeruzaSpeech-ToU-academic-noncommercial"
ASR_ROOT_ENV = os.environ.get("UZTTS_ASR_ROOT", "")            # folder of the authors' ASR models ("" when not set)
CLUSTER_ASR_RUN = Path(ASR_ROOT_ENV, "experiments", "large_char_s1") if ASR_ROOT_ENV else None   # default of --asr-src
FRONTEND_TEXT_FILES = ("frontend/translit.py", "frontend/normalize.py")
RESAMPLE_RATES = (22050, 24000)
N_LISTEN = 30


# --------------------------------------------------------------------------------------------- config

@dataclass
class Config:
    root: Path
    feruza_dir: Path | None = None
    asr_src: Path | None = CLUSTER_ASR_RUN   # None (UZTTS_ASR_ROOT not set): copy_asr needs an explicit folder
    asr_hf_home: Path | None = None          # None: the run's recorded HF_HOME, then <ASR root>/.cache/huggingface
    model_dir: Path | None = None            # default: <root>/models/asr/large_char_s1
    device: str = "cuda"
    precision: str = "auto"
    workers: int = 8
    batch_seconds: float = 600.0
    seed: int = SEED
    n_test: int = 200
    val_frac: float = 0.02
    subsets: dict[str, float] = field(default_factory=lambda: dict(S.SUBSETS))   # name -> hours
    audio: A.AudioConfig = field(default_factory=A.AudioConfig)
    cuts: CutConfig = field(default_factory=CutConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    shard_rows: int = 200
    shard_segments: int = 1000
    tsv_duration_tol: float = 0.05
    allow_bad_audio: bool = False            # True: rows with missing or non-16 kHz-mono audio are rejected, not fatal
    clause_dashes: bool = False              # True: clauses also split at dashes (not in CONTRACTS 3.2 step 2)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        if self.feruza_dir is None:
            self.feruza_dir = self.root / "data" / "raw" / "feruzaspeech"
        if self.model_dir is None:
            self.model_dir = self.root / "models" / "asr" / "large_char_s1"
        self.asr_src = None if self.asr_src is None else Path(self.asr_src)
        if self.asr_hf_home is not None:
            self.asr_hf_home = Path(self.asr_hf_home)


@dataclass
class Layout:
    root: Path

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed" / DATASET

    @property
    def work(self) -> Path:
        return self.processed / "work"

    def wav_dir(self, sr: int) -> Path:
        return self.processed / {16000: "wav16k", 22050: "wav22k", 24000: "wav24k"}[sr]

    def wav(self, item_id: str, sr: int = SR) -> Path:
        return self.wav_dir(sr) / f"{item_id}.wav"

    @property
    def manifests(self) -> Path:
        return self.root / "data" / "manifests"

    @property
    def sha256_list(self) -> Path:
        return self.root / "data" / "raw" / "feruzaspeech.sha256"


class Context:
    """Configuration, paths, step state and the (lazily loaded, injectable) text functions and ASR model."""

    def __init__(self, cfg: Config, *, text_fns: TextFns | None = None,
                 model_factory: Callable[[Config], Any] | None = None) -> None:
        self.cfg = cfg
        self.layout = Layout(cfg.root)
        self.state = StepState(cfg.root, DATASET)
        self.text_fns = text_fns
        self._model_factory = model_factory
        self._model: Any = None

    def model(self) -> Any:
        if self._model is None:
            if self._model_factory is not None:
                self._model = self._model_factory(self.cfg)
            else:
                from prep.asr import load_model

                self._model = load_model(self.cfg.model_dir, self.cfg.device, precision=self.cfg.precision)
        return self._model

    def rel(self, path: Path) -> str:
        return rel(path, self.cfg.root)


def step_config(ctx: Context, step: str) -> dict[str, Any]:
    """The settings a step's output depends on (hashed into its done-marker)."""
    c = ctx.cfg
    return {
        "inventory": {"feruza_dir": str(c.feruza_dir)},
        "text": {"text_fns": ctx.text_fns.name if ctx.text_fns else "frontend", "frontend_sha256":
                 None if ctx.text_fns else frontend_sha256(c.root), "clause_marks": CLAUSE_MARKS,
                 "clause_dashes": c.clause_dashes},
        "audio": {"audio": c.audio.to_dict(), "max_piece": c.cuts.max_piece},
        "copy_asr": {"asr_src": str(c.asr_src)},
        "align": {"cuts": c.cuts.to_dict(), "audio": c.audio.to_dict()},
        "asr": {"precision": c.precision},
        "filter": {"filters": c.filters.to_dict(), "seed": c.seed},
        "split": {"seed": c.seed, "n_test": c.n_test, "val_frac": c.val_frac, "subsets": c.subsets},
        "resample": {"rates": list(RESAMPLE_RATES)},
    }[step]


# --------------------------------------------------------------------------------------------- helpers

def frontend_sha256(root: Path) -> dict[str, str | None]:
    """sha256 of the frontend files the text step runs (a changed frontend makes the text step stale)."""
    return {f: (sha256_file(Path(root) / f) if (Path(root) / f).is_file() else None) for f in FRONTEND_TEXT_FILES}


def item_id(split: str, stem: str, k: int) -> str:
    return f"fz_{split}_{stem}_{k}"


def read_tsv(path: Path) -> list[dict[str, str]]:
    """FeruzaSpeech TSV rows (QUOTE_NONE, empty strings kept)."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = [dict(r) for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
    need = {"audio", "text_latin", "text_cyrillic", "duration", "words_count"}
    if rows and not need <= set(rows[0]):
        raise PrepError(f"{path.name}: columns {sorted(map(str, rows[0]))} lack {sorted(need - set(rows[0]))}")
    bad = [i for i, r in enumerate(rows) if None in r]
    if bad:
        raise PrepError(f"{path.name}: {len(bad)} rows have more fields than the header (first data row {bad[0] + 1})")
    return [{k: ("" if v is None else v) for k, v in r.items()} for r in rows]


def raw_files(base: Path) -> list[str]:
    """Every file under the dataset root (relative POSIX paths, C byte order), without the HF `.cache/` folder."""
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = Path(dirpath).relative_to(base)
        dirnames[:] = sorted(d for d in dirnames if not (rel_dir == Path(".") and d == ".cache"))
        for name in filenames:
            out.append((rel_dir / name).as_posix() if rel_dir != Path(".") else name)
    return sorted(out, key=lambda p: p.encode("utf-8"))


def _hash_shard(items: list[dict[str, Any]], base: str) -> list[dict[str, Any]]:
    out = []
    for it in items:
        path = Path(base) / it["key"]
        rec: dict[str, Any] = {"key": it["key"], "sha256": sha256_file(path), "size": path.stat().st_size}
        if it["key"].lower().endswith(".wav"):
            try:
                import soundfile as sf

                info = sf.info(str(path))
                rec.update({"sr": int(info.samplerate), "channels": int(info.channels), "frames": int(info.frames),
                            "subtype": str(info.subtype)})
            except Exception as err:  # noqa: BLE001
                rec["error"] = type(err).__name__
        out.append(rec)
    return out


def _require(ctx: Context, step: str) -> None:
    missing = [d for d in DEPS[step] if not ctx.state.is_done(d)]
    if missing:
        raise PrepError(f"step {step} needs {', '.join(missing)} first (run --steps {','.join(missing)})")


def _work(ctx: Context, name: str) -> Path:
    return ctx.layout.work / name


# --------------------------------------------------------------------------------------------- inventory

def step_inventory(ctx: Context) -> dict[str, Any]:
    base = Path(ctx.cfg.feruza_dir)
    if not base.is_dir():
        raise PrepError(f"FeruzaSpeech folder not found: {base}")
    rows: list[dict[str, Any]] = []
    tsv_sha: dict[str, str] = {}
    for split in OFFICIAL_SPLITS:
        path = base / f"{split}.tsv"
        if not path.is_file():
            raise PrepError(f"{path} missing")
        tsv_sha[split] = sha256_file(path)
        for i, r in enumerate(read_tsv(path)):
            audio = r["audio"].strip()
            stem = PurePosixPath(audio).stem
            first = PurePosixPath(audio).parts[0] if PurePosixPath(audio).parts else ""
            rows.append({"key": f"{split}/{stem}", "split": split, "stem": stem, "tsv_index": i, "audio": audio,
                         "audio_split_dir_ok": first == split, "text_latin": r["text_latin"],
                         "text_cyrillic": r["text_cyrillic"], "duration_tsv": _float(r["duration"]),
                         "words_count": r["words_count"]})
    dup = [k for k, n in Counter(r["key"] for r in rows).items() if n > 1]
    if dup:
        raise PrepError(f"{len(dup)} duplicate <split>/<stem> keys (first: {dup[0]}); ids would collide")
    files = raw_files(base)
    hashed = sharded_map(ctx.layout.work, "inventory_hash", [{"key": f} for f in files],
                         functools.partial(_hash_shard, base=str(base)), shard_size=200, workers=ctx.cfg.workers)
    by_path = {h["key"]: h for h in hashed}
    lines = [f"{by_path[f]['sha256']}  {f}" for f in files]
    atomic_write_text(ctx.layout.sha256_list, "\n".join(lines) + "\n")
    missing = bad = mismatch = 0
    for r in rows:
        h = by_path.get(r["audio"])
        r["exists"] = h is not None
        if h is None:
            missing += 1
            continue
        r.update({"sha256": h["sha256"], "sr": h.get("sr"), "channels": h.get("channels"), "frames": h.get("frames"),
                  "subtype": h.get("subtype"), "read_error": h.get("error")})
        r["duration_file"] = (h["frames"] / h["sr"]) if h.get("frames") is not None and h.get("sr") else None
        if h.get("sr") != SR or h.get("channels") != 1:
            bad += 1
        if r["duration_file"] is not None and r["duration_tsv"] is not None \
                and abs(r["duration_file"] - r["duration_tsv"]) > ctx.cfg.tsv_duration_tol:
            mismatch += 1
            r["duration_mismatch"] = True
    rows.sort(key=lambda r: r["key"])
    write_jsonl(_work(ctx, "inventory.jsonl"), rows)
    counts = {s: sum(1 for r in rows if r["split"] == s) for s in OFFICIAL_SPLITS}
    hours = {s: round(sum((r.get("duration_file") or 0.0) for r in rows if r["split"] == s) / 3600, 3)
             for s in OFFICIAL_SPLITS}
    log(f"inventory: rows {counts}, hours {hours}, files hashed {len(files)}, missing audio {missing}, "
        f"not 16 kHz mono {bad}, TSV duration mismatches {mismatch}")
    if missing or bad:
        log(f"WARNING: {missing} TSV rows have no audio file under {base}; {bad} files are unreadable or not "
            "16 kHz mono")
        if not ctx.cfg.allow_bad_audio:
            raise PrepError(f"{missing} TSV rows have no audio (download incomplete?) and {bad} audio files are "
                            "unreadable or not 16 kHz mono (CONTRACTS 3.1); fix the download, or pass "
                            "--allow-bad-audio to reject those rows")
    return {"rows": counts, "hours": hours, "files": len(files), "missing_audio": missing, "bad_format": bad,
            "duration_mismatch": mismatch, "tsv_sha256": tsv_sha,
            "sha256_list": ctx.rel(ctx.layout.sha256_list), "sha256_list_sha256": sha256_file(ctx.layout.sha256_list),
            "audio_dir_not_split": sum(1 for r in rows if not r["audio_split_dir_ok"])}


def _float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def load_inventory(ctx: Context) -> list[dict[str, Any]]:
    return read_jsonl(_work(ctx, "inventory.jsonl"))


# --------------------------------------------------------------------------------------------- text

def _text_shard(items: list[dict[str, Any]], fns: TextFns | None = None,
                clause_dashes: bool = False) -> list[dict[str, Any]]:
    fns = fns or frontend_text_fns()
    out = []
    for it in items:
        try:
            rec = process_row_text(it["text_cyrillic"], it["text_latin"], fns, clause_dashes=clause_dashes)
            rec["key"] = it["key"]
        except Exception as err:  # noqa: BLE001 - a frontend bug must not stop 11k rows; counted and rejected
            rec = {"key": it["key"], "error": f"{type(err).__name__}: {str(err)[:200]}"}
        out.append(rec)
    return out


def step_text(ctx: Context) -> dict[str, Any]:
    inv = load_inventory(ctx)
    items = [{"key": r["key"], "text_cyrillic": r["text_cyrillic"], "text_latin": r["text_latin"]} for r in inv]
    if ctx.text_fns is not None:
        fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] = functools.partial(
            _text_shard, fns=ctx.text_fns, clause_dashes=ctx.cfg.clause_dashes)
        workers = 1
    else:
        try:
            frontend_text_fns()           # fail fast here if the frontend cannot be imported
        except ImportError as err:
            raise PrepError(f"frontend not importable ({err}); frontend/translit.py and frontend/normalize.py "
                            "are needed for the text step") from None
        fn = functools.partial(_text_shard, clause_dashes=ctx.cfg.clause_dashes)
        workers = ctx.cfg.workers
    recs = sharded_map(ctx.layout.work, "text", items, fn, shard_size=ctx.cfg.shard_rows, workers=workers)
    write_jsonl(_work(ctx, "text.jsonl"), recs)
    errors = sum(1 for r in recs if "error" in r)
    flags: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    for r in recs:
        flags.update(r.get("text_flags", []))
        dropped.update(r.get("asr_dropped", {}))
    sents = [r.get("n_sentences", 0) for r in recs if "error" not in r]
    lat_mismatch = sum(1 for r in recs if "error" not in r and r.get("latin_sentences") is None)
    log(f"text: rows {len(recs)}, errors {errors}, sentences {sum(sents)}, official-Latin sentence-count "
        f"mismatches {lat_mismatch}, rows with flags {sum(1 for r in recs if r.get('text_flags'))}, "
        f"ASR-dropped chars {sum(dropped.values())}")
    return {"rows": len(recs), "errors": errors, "sentences": int(sum(sents)), "latin_sentence_mismatch": lat_mismatch,
            "text_flags": dict(sorted(flags.items())), "asr_dropped_chars": dict(dropped.most_common())}


def load_texts(ctx: Context) -> dict[str, dict[str, Any]]:
    return {r["key"]: r for r in iter_jsonl(_work(ctx, "text.jsonl"))}


# --------------------------------------------------------------------------------------------- audio

def _audio_shard(items: list[dict[str, Any]], base: str, out_dir: str, cfg: A.AudioConfig,
                 max_piece: float) -> list[dict[str, Any]]:
    out = []
    for it in items:
        rec: dict[str, Any] = {"key": it["key"], "id0": it["id0"]}
        try:
            x = A.read_audio(Path(base) / it["audio"], expect_sr=cfg.sample_rate)
        except A.AudioFormatError as err:
            rec["reason"] = f"bad_format:{err}"
            out.append(rec)
            continue
        y, info = A.process_segment(x, cfg)
        rec.update(info)
        rec["n_samples_in"] = int(len(x))
        rec["long"] = bool(info["reason"] is None and info["duration"] > max_piece)
        rec["written"] = False
        if info["reason"] is None and not rec["long"]:
            clipped = A.write_wav(Path(out_dir) / f"{it['id0']}.wav", y, cfg.sample_rate)
            rec["written"] = True
            if clipped:
                rec["flags"] = sorted(set(rec["flags"]) | {"pcm_clipped"})
        out.append(rec)
    return out


def step_audio(ctx: Context) -> dict[str, Any]:
    inv = [r for r in load_inventory(ctx) if r.get("exists")]
    items = [{"key": r["key"], "audio": r["audio"], "id0": item_id(r["split"], r["stem"], 0)} for r in inv]
    clean_tmp_files(ctx.layout.wav_dir(SR))
    fn = functools.partial(_audio_shard, base=str(ctx.cfg.feruza_dir), out_dir=str(ctx.layout.wav_dir(SR)),
                           cfg=ctx.cfg.audio, max_piece=ctx.cfg.cuts.max_piece)
    recs = sharded_map(ctx.layout.work, "audio", items, fn, shard_size=ctx.cfg.shard_rows, workers=ctx.cfg.workers)
    write_jsonl(_work(ctx, "audio.jsonl"), recs)
    reasons = Counter(r["reason"].split(":")[0] for r in recs if r.get("reason"))
    long_rows = [r for r in recs if r.get("long")]
    log(f"audio: rows {len(recs)}, written {sum(1 for r in recs if r.get('written'))}, long (> "
        f"{ctx.cfg.cuts.max_piece:g} s after trim) {len(long_rows)} ({sum(r['duration'] for r in long_rows) / 3600:.2f} h)"
        f", problems {dict(reasons)}")
    return {"rows": len(recs), "written": sum(1 for r in recs if r.get("written")), "long_rows": len(long_rows),
            "long_hours": round(sum(r["duration"] for r in long_rows) / 3600, 3), "problems": dict(reasons),
            "peak_limited": sum(1 for r in recs if "peak_limited" in r.get("flags", []))}


def load_audio_recs(ctx: Context) -> dict[str, dict[str, Any]]:
    return {r["key"]: r for r in iter_jsonl(_work(ctx, "audio.jsonl"))}


# --------------------------------------------------------------------------------------------- copy_asr

def _copy_verified(src: Path, dst: Path, expect_sha: str | None = None) -> str:
    """Copy src -> dst (atomic, skipped when dst already has the expected bytes); returns the sha256 of dst."""
    if dst.is_file():
        sha = sha256_file(dst)
        if (expect_sha is None and sha == sha256_file(src)) or sha == expect_sha:
            return sha
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.partial{os.getpid()}")
    shutil.copyfile(src, tmp)                       # follows symlinks (HF snapshots link into blobs/)
    sha = sha256_file(tmp)
    if expect_sha is not None and sha != expect_sha:
        tmp.unlink(missing_ok=True)
        raise PrepError(f"{src.name}: sha256 {sha[:12]} != expected {expect_sha[:12]}")
    os.replace(tmp, dst)
    return sha


def hf_home_candidates(run_manifest: dict[str, Any], asr_root: Path, hf_home: Path | None = None) -> list[Path]:
    """Where the ASR project's HF cache can be: `hf_home` when given; else the HF_HOME the training run recorded
    (run_manifest.json repro.env.HF_HOME), then `<ASR root>/.cache/huggingface` (ASR src/settings.py default)."""
    if hf_home is not None:
        return [Path(hf_home)]
    out: list[Path] = []
    env = (run_manifest.get("repro") or {}).get("env") or {}
    if isinstance(env, dict) and env.get("HF_HOME"):
        out.append(Path(str(env["HF_HOME"])))
    default = Path(asr_root) / ".cache" / "huggingface"
    if default not in out:
        out.append(default)
    return out


def encoder_config_source(run_manifest: dict[str, Any], hf_homes: Sequence[Path]) -> Path:
    """config.json of the pinned XLS-R revision in the ASR project's HF cache (first candidate that has it)."""
    cfg = (run_manifest.get("model") or {}).get("settings") or (run_manifest.get("config") or {}).get("model") or {}
    encoder = cfg.get("encoder", "facebook/wav2vec2-xls-r-300m")
    rev = cfg.get("encoder_revision")
    if not rev:
        raise PrepError("run_manifest.json has no encoder_revision")
    repo_dir = "models--" + encoder.replace("/", "--")
    tried = [Path(h) / "hub" / repo_dir / "snapshots" / rev / "config.json" for h in hf_homes]
    for path in tried:
        if path.is_file():
            return path
    raise PrepError(f"encoder config not found in the ASR HF cache; tried {', '.join(map(str, tried))} "
                    "(pass --asr-hf-home)")


def step_copy_asr(ctx: Context) -> dict[str, Any]:
    """Copy and verify the ASR model under an exclusive lock.

    Both queue lanes run this step (prep/README.md section 2). Without the lock, one lane could hash `tokenizer/`
    (every file in it counts) while the other lane has a `*.partial<pid>` temporary file there, and fail. With it,
    the second lane waits, then finds every file verified. While the lock is held no other process writes into the
    model folder, so leftovers of an interrupted copy (which would also spoil the tokenizer hash) are deleted
    first."""
    dst = Path(ctx.cfg.model_dir)
    with exclusive_lock(ctx.state.dir / "copy_asr.lock",
                        waiting="copy_asr: another process is copying the ASR model; waiting for it"):
        if dst.is_dir():
            for d in [dst, *sorted(p for p in dst.rglob("*") if p.is_dir())]:
                if clean_tmp_files(d):
                    log(f"copy_asr: removed leftover temporary files in {d}")
        return _copy_asr_files(ctx)


def _copy_asr_files(ctx: Context) -> dict[str, Any]:
    from third_party.asr_ctc.units import dir_sha256

    if ctx.cfg.asr_src is None:
        raise PrepError("copy_asr needs the ASR run folder: pass --asr-src or set UZTTS_ASR_ROOT")
    src = Path(ctx.cfg.asr_src)
    dst = Path(ctx.cfg.model_dir)
    for name in ("best.json", "run_manifest.json", "best_model.pt"):
        if not (src / name).is_file():
            raise PrepError(f"ASR run file missing: {src / name}")
    best = read_json(src / "best.json")
    manifest = read_json(src / "run_manifest.json")
    copied: dict[str, str] = {}
    for name in ("best.json", "run_manifest.json", "run.yaml", "done.json"):
        if (src / name).is_file():
            copied[name] = _copy_verified(src / name, dst / name)
    log(f"copy_asr: copying best_model.pt ({best.get('size', 0) / 2**20:.0f} MiB)")
    copied["best_model.pt"] = _copy_verified(src / "best_model.pt", dst / "best_model.pt", str(best["sha256"]))
    # Tokenizer: the run's own copy (what load_run reads); the folder run_manifest.json names (ASR-root relative)
    # is the fallback and is cross-checked. Both must hash to the run_manifest's tokenizer sha256.
    asr_root = src.parent.parent
    tok_sha_expected = manifest["tokenizer"]["sha256"]
    tok_dir_rel = manifest["tokenizer"].get("dir")
    tok_named = asr_root / tok_dir_rel if tok_dir_rel else None
    tok_src = src / "tokenizer"
    if not tok_src.is_dir() and tok_named is not None and tok_named.is_dir():
        tok_src = tok_named
    if not tok_src.is_dir() or dir_sha256(tok_src) != tok_sha_expected:
        raise PrepError(f"ASR tokenizer folder {tok_src} missing or not matching run_manifest.json tokenizer sha256")
    for f in sorted(p for p in tok_src.rglob("*") if p.is_file()):
        copied[f"tokenizer/{f.relative_to(tok_src).as_posix()}"] = _copy_verified(f, dst / "tokenizer" /
                                                                                  f.relative_to(tok_src))
    if dir_sha256(dst / "tokenizer") != tok_sha_expected:
        raise PrepError("copied tokenizer/ does not match run_manifest.json tokenizer sha256 (stale extra files?)")
    source_tok_same = None
    if tok_named is not None and tok_named.is_dir():
        source_tok_same = dir_sha256(tok_named) == tok_sha_expected
    enc_src = encoder_config_source(manifest, hf_home_candidates(manifest, asr_root, ctx.cfg.asr_hf_home))
    copied["encoder/config.json"] = _copy_verified(enc_src, dst / "encoder" / "config.json")
    info = {"source": str(src), "tokenizer_source": str(tok_src), "encoder_config_source": str(enc_src),
            "files_sha256": copied, "best_model_sha256_ok": copied["best_model.pt"] == best["sha256"],
            "tokenizer_sha256": tok_sha_expected, "run_manifest_tokenizer_dir_matches": source_tok_same,
            "copied_at": utc_now()}
    write_json(dst / "COPY.json", info)
    log(f"copy_asr: {len(copied)} files verified in {dst}")
    return info


# --------------------------------------------------------------------------------------------- align

def _units_of(text_rec: dict[str, Any]) -> list[tuple[int, int, int]]:
    return [(si, ci, int(c["n_words"])) for si, s in enumerate(text_rec["sentences"])
            for ci, c in enumerate(s["clauses"])]


def _alignment_text(text_rec: dict[str, Any]) -> str:
    return " ".join(c["asr"] for s in text_rec["sentences"] for c in s["clauses"] if c["asr"])


def _align_gpu_shard(items: list[dict[str, Any]], ctx: Context) -> list[dict[str, Any]]:
    from prep.asr import run_batches

    todo = [it for it in items if it["needs_gpu"]]
    out: dict[str, dict[str, Any]] = {it["key"]: {"key": it["key"], "status": it["status"]} for it in items}
    if todo:
        model = ctx.model()
        by_key = {it["key"]: it for it in todo}

        def load(key: str) -> np.ndarray:
            it = by_key[key]
            return A.read_audio(Path(ctx.cfg.feruza_dir) / it["audio"], start=it["trim"][0], stop=it["trim"][1])

        for key, lp in run_batches(model, [it["key"] for it in todo], load, [it["duration"] for it in todo],
                                   ctx.cfg.batch_seconds):
            rec = out[key]
            if lp is None:
                rec.update({"status": "align_failed", "error": "out_of_memory"})
                continue
            targets = model.tokenizer.encode(by_key[key]["asr_text"])
            try:
                spans = align_spans(lp, targets)
            except AlignError as err:
                rec.update({"status": "align_failed", "error": str(err)[:200]})
                continue
            words = word_frame_spans(spans, targets)
            rec.update({"status": "aligned", "frames": int(lp.shape[0]),
                        "words": [[round(a, 4), round(b, 4)] for a, b in word_times(words)],
                        "score": round(alignment_score(lp, spans, targets), 4)})
    return [out[it["key"]] for it in items]


def _cut_shard(items: list[dict[str, Any]], base: str, out_dir: str, acfg: A.AudioConfig,
               ccfg: CutConfig) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in items:
        text_rec, arec, ali = it["text"], it["audio"], it["align"]
        key, split, stem = it["key"], it["split"], it["stem"]
        units = _units_of(text_rec)
        x = None
        if ali["status"] == "single_unit":
            pieces = [{"k": 0, "status": "too_long", "start": 0.0, "end": arec["duration"], "units": [[u[0], u[1]]
                       for u in units], "notes": ["no_cut_candidate"]}]
        elif ali["status"] != "aligned":
            out.append({"key": key, "row_status": ali["status"], "error": ali.get("error"), "pieces": []})
            continue
        else:
            words = [tuple(w) for w in ali["words"]]
            x = A.read_audio(Path(base) / it["audio_path"], start=arec["trim"][0], stop=arec["trim"][1])
            plan = plan_cuts(arec["duration"], units, words, ccfg, frame_levels(x, acfg.sample_rate))
            pieces = [{"k": k, "status": p.status, "start": p.start, "end": p.end,
                       "units": [[units[u][0], units[u][1]] for u in range(p.first_unit, p.last_unit + 1)],
                       "left": p.left, "right": p.right, "merged": p.merged, "notes": list(p.notes)}
                      for k, p in enumerate(plan)]
        resegmented = len(pieces) > 1
        for pc in pieces:
            pc["id"] = item_id(split, stem, pc["k"])
            pc["resegmented"] = resegmented
            texts = piece_texts(text_rec, [tuple(u) for u in pc["units"]], it["text_latin"])
            pc.update(texts)
            if pc["status"] != "ok":
                continue
            if x is None:
                x = A.read_audio(Path(base) / it["audio_path"], start=arec["trim"][0], stop=arec["trim"][1])
            s0 = int(round(pc["start"] * acfg.sample_rate))
            s1 = min(len(x), int(round(pc["end"] * acfg.sample_rate)))
            y, info = A.process_segment(x[s0:s1], acfg)
            pc["audio_info"] = info
            if info["reason"] is not None:
                pc["status"] = info["reason"]
                continue
            off = arec["trim"][0] + s0
            pc["orig_span"] = [round((off + info["trim"][0]) / acfg.sample_rate, 4),
                               round((off + info["trim"][1]) / acfg.sample_rate, 4)]
            clipped = A.write_wav(Path(out_dir) / f"{pc['id']}.wav", y, acfg.sample_rate)
            if clipped:
                info["flags"] = sorted(set(info["flags"]) | {"pcm_clipped"})
            pc["written"] = True
        out.append({"key": key, "row_status": "planned", "pieces": pieces})
    return out


def step_align(ctx: Context) -> dict[str, Any]:
    inv = {r["key"]: r for r in load_inventory(ctx)}
    texts = load_texts(ctx)
    audio = load_audio_recs(ctx)
    long_keys = sorted(k for k, r in audio.items() if r.get("long"))
    gpu_items: list[dict[str, Any]] = []
    for k in long_keys:
        t = texts.get(k, {})
        arec = audio[k]
        status = "pending"
        if "error" in t:
            status = "text_error"
        elif sum(n for _, _, n in _units_of(t)) == 0:
            status = "no_text"
        elif len(_units_of(t)) == 1:
            status = "single_unit"
        gpu_items.append({"key": k, "audio": inv[k]["audio"], "trim": arec["trim"], "duration": arec["duration"],
                          "status": status, "needs_gpu": status == "pending",
                          "asr_text": _alignment_text(t) if status == "pending" else ""})
    # Longest first inside each shard is handled by the batcher; shards follow duration order for even batches.
    gpu_items.sort(key=lambda it: (-it["duration"], it["key"]))
    ali = sharded_map(ctx.layout.work, "align", gpu_items, functools.partial(_align_gpu_shard, ctx=ctx),
                      shard_size=max(1, ctx.cfg.shard_rows), workers=1)
    write_jsonl(_work(ctx, "align.jsonl"), ali)
    ali_by = {a["key"]: a for a in ali}
    cut_items = [{"key": k, "split": inv[k]["split"], "stem": inv[k]["stem"], "text": texts.get(k, {}),
                  "audio": audio[k], "align": ali_by[k], "audio_path": inv[k]["audio"],
                  "text_latin": inv[k]["text_latin"]} for k in long_keys]
    clean_tmp_files(ctx.layout.wav_dir(SR))
    fn = functools.partial(_cut_shard, base=str(ctx.cfg.feruza_dir), out_dir=str(ctx.layout.wav_dir(SR)),
                           acfg=ctx.cfg.audio, ccfg=ctx.cfg.cuts)
    cuts = sharded_map(ctx.layout.work, "cut", cut_items, fn, shard_size=50, workers=ctx.cfg.workers)
    write_jsonl(_work(ctx, "cut.jsonl"), cuts)
    status = Counter(a["status"] for a in ali)
    pieces = [p for c in cuts for p in c["pieces"]]
    pst = Counter(p["status"] for p in pieces)
    ok = [p for p in pieces if p["status"] == "ok"]
    ok_h = sum(p["audio_info"]["duration"] for p in ok) / 3600
    resegmented_rows = sum(1 for c in cuts if len(c["pieces"]) > 1)
    clause = sum(1 for p in ok if "clause_fallback" in p.get("notes", []))
    not_silent = sum(1 for p in ok if "cut_not_silent" in p.get("notes", []))
    scores = [a["score"] for a in ali if a.get("score") is not None]
    log(f"align: long rows {len(long_keys)}, alignment {dict(status)}, resegmented rows {resegmented_rows}, "
        f"pieces {dict(pst)}, kept pieces {len(ok)} ({ok_h:.2f} h), clause-fallback pieces {clause}, "
        f"pieces with a cut_not_silent edge {not_silent} (cut at {ctx.cfg.cuts.cut_at})")
    return {"long_rows": len(long_keys), "alignment": dict(status), "resegmented_rows": resegmented_rows,
            "pieces": dict(pst), "ok_pieces": len(ok), "ok_hours": round(ok_h, 3), "clause_fallback_pieces": clause,
            "cut_at": ctx.cfg.cuts.cut_at, "cut_not_silent_pieces": not_silent,
            "alignment_score": percentiles(scores)}


# --------------------------------------------------------------------------------------------- segments

def build_segments(ctx: Context) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(final segments with audio written, rejected-before-ASR records), both in the manifest schema + internals."""
    inv = load_inventory(ctx)
    texts = load_texts(ctx)
    audio = load_audio_recs(ctx)
    cuts = {c["key"]: c for c in iter_jsonl(_work(ctx, "cut.jsonl"))} if _work(ctx, "cut.jsonl").is_file() else {}
    segs: list[dict[str, Any]] = []
    early: list[dict[str, Any]] = []
    for r in inv:
        key, split, stem = r["key"], r["split"], r["stem"]
        t = texts.get(key, {})
        a = audio.get(key)
        base = {"official_split": split, "key": key, "orig_audio": r["audio"], "speaker": "feruza",
                "source": "FeruzaSpeech", "license": LICENSE}
        row_flags = ["duration_mismatch_tsv"] if r.get("duration_mismatch") else []
        if not r.get("exists"):
            early.append({**base, "id": item_id(split, stem, 0), "reasons": ["missing_audio"]})
            continue
        if a is None or a.get("reason"):
            reason = (a or {}).get("reason") or "audio_missing_record"
            early.append({**base, "id": item_id(split, stem, 0), "reasons": [reason.split(":")[0]],
                          "detail": reason})
            continue
        if "error" in t:
            early.append({**base, "id": item_id(split, stem, 0), "reasons": ["text_error"], "detail": t["error"]})
            continue
        if not a.get("long"):
            seg = {**base, "id": item_id(split, stem, 0), "resegmented": False,
                   "orig_span": [round(a["trim"][0] / SR, 4), round(a["trim"][1] / SR, 4)],
                   "text_raw": t["text_raw"], "text_latin_official": (r["text_latin"].strip() or None),
                   "text_lat": t["text_lat"], "text_norm": t["text_norm"], "text_flags": t["text_flags"],
                   "asr_ref": t["asr_text"], "asr_dropped": t.get("asr_dropped", {}),
                   **_audio_fields(a), "flags": sorted(set(a.get("flags", [])) | set(row_flags))}
            segs.append(seg)
            continue
        c = cuts.get(key)
        if c is None or c["row_status"] != "planned":
            status = (c or {}).get("row_status", "align_missing")
            early.append({**base, "id": item_id(split, stem, 0), "reasons": [status],
                          "text_raw": t.get("text_raw"), "text_norm": t.get("text_norm"),
                          "duration": round(a["duration"], 4)})
            continue
        for p in c["pieces"]:
            flags = set(row_flags)
            if p.get("left") == "clause" or p.get("right") == "clause":
                flags.add("clause_cut")
            if p.get("merged"):
                flags.add("merged_short")
            if "cut_not_silent" in p.get("notes", []):
                flags.add("cut_not_silent")
            rec = {**base, "id": p["id"], "resegmented": p["resegmented"], "text_raw": p["text_raw"],
                   "text_latin_official": p["text_latin_official"], "text_lat": p["text_lat"],
                   "text_norm": p["text_norm"], "text_flags": p["text_flags"], "asr_ref": p["asr_text"],
                   "asr_dropped": p.get("asr_dropped", {})}
            if p["status"] != "ok" or not p.get("written"):
                early.append({**rec, "reasons": [p["status"]], "duration": round(p["end"] - p["start"], 4),
                              "orig_span": [round(a["trim"][0] / SR + p["start"], 4),
                                            round(a["trim"][0] / SR + p["end"], 4)], "flags": sorted(flags)})
                continue
            info = p["audio_info"]
            flags |= set(info.get("flags", []))
            segs.append({**rec, "orig_span": p["orig_span"], **_audio_fields(info), "flags": sorted(flags)})
    for s in segs:
        if s.get("asr_dropped"):
            s["flags"] = sorted(set(s["flags"]) | {"asr_dropped_chars"})
        s["audio_16k"] = ctx.rel(ctx.layout.wav(s["id"], SR))
    segs.sort(key=lambda s: s["id"])
    early.sort(key=lambda s: s["id"])
    return segs, early


def _audio_fields(info: dict[str, Any]) -> dict[str, Any]:
    return {"duration": round(info["n_samples"] / SR, 4), "n_samples": info["n_samples"],
            "snr_db": None if info.get("snr_db") is None else round(info["snr_db"], 2),
            "lufs_in": None if info.get("lufs_in") is None else round(info["lufs_in"], 2),
            "gain_db": round(info.get("gain_db", 0.0), 2), "peak_guard_db": round(info.get("peak_guard_db", 0.0), 2),
            "clip_frac": round(info.get("clip_frac", 0.0), 6)}


# --------------------------------------------------------------------------------------------- asr

def _asr_shard(items: list[dict[str, Any]], ctx: Context) -> list[dict[str, Any]]:
    from prep.asr import cer, edit_distance, run_batches

    model = ctx.model()
    by_id = {it["id"]: it for it in items}

    def load(i: str) -> np.ndarray:
        return A.read_audio(ctx.cfg.root / by_id[i]["audio_16k"])

    out: dict[str, dict[str, Any]] = {}
    for i, lp in run_batches(model, [it["id"] for it in items], load, [it["duration"] for it in items],
                             ctx.cfg.batch_seconds):
        ref = by_id[i]["asr_ref"]
        if lp is None:
            out[i] = {"id": i, "asr_hyp": None, "asr_cer": None, "error": "out_of_memory"}
            continue
        hyp = model.greedy_text(lp)
        out[i] = {"id": i, "asr_hyp": hyp, "asr_cer": round(cer(ref, hyp), 4), "ref_chars": len(ref),
                  "char_errors": edit_distance(ref, hyp) if ref else len(hyp)}
    return [out[it["id"]] for it in items]


def step_asr(ctx: Context) -> dict[str, Any]:
    segs, _ = build_segments(ctx)
    items = [{"id": s["id"], "audio_16k": s["audio_16k"], "duration": s["duration"], "asr_ref": s["asr_ref"]}
             for s in segs]
    items.sort(key=lambda it: (-it["duration"], it["id"]))
    recs = sharded_map(ctx.layout.work, "asr", items, functools.partial(_asr_shard, ctx=ctx),
                       key="id", shard_size=ctx.cfg.shard_segments, workers=1)
    write_jsonl(_work(ctx, "asr.jsonl"), recs)
    cers = [r["asr_cer"] for r in recs if r.get("asr_cer") is not None]
    errs = sum(r.get("char_errors", 0) for r in recs)
    chars = sum(r.get("ref_chars", 0) for r in recs)
    over = sum(1 for c in cers if c > ctx.cfg.filters.max_asr_cer)
    log(f"asr: segments {len(recs)}, corpus CER {errs / max(chars, 1):.4f}, median {np.median(cers) if cers else 0:.4f}"
        f", CER > {ctx.cfg.filters.max_asr_cer:g}: {over}, failed {sum(1 for r in recs if r.get('asr_cer') is None)}")
    m = ctx._model
    best = read_json(Path(ctx.cfg.model_dir) / "best.json", {}) or {}
    return {"segments": len(recs), "corpus_cer": round(errs / max(chars, 1), 5), "cer": percentiles(cers),
            "over_threshold": over, "model_sha256": getattr(m, "model_sha256", None) or best.get("sha256"),
            "precision": getattr(m, "precision", None) or ctx.cfg.precision, "device": ctx.cfg.device}


# --------------------------------------------------------------------------------------------- filter

MANIFEST_KEYS = ("id", "audio", "audio_16k", "audio_22k", "audio_24k", "duration", "text_raw", "text_latin_official",
                 "text_lat", "text_norm", "text_flags", "speaker", "split", "source", "license", "orig_audio",
                 "orig_span", "resegmented", "asr_cer", "snr_db", "lufs_in", "gain_db", "clip_frac", "flags")


def manifest_record(ctx: Context, seg: dict[str, Any], split: str | None) -> dict[str, Any]:
    """A record in the CONTRACTS 3.3 schema (key order fixed). `split`: the manifest name; the nested train
    subsets keep split "train"; None (rejected items) gives the official split."""
    if split is not None and S.is_train_family(split):
        split = "train"
    i = seg["id"]
    paths = {"audio_16k": ctx.rel(ctx.layout.wav(i, 16000)), "audio_22k": ctx.rel(ctx.layout.wav(i, 22050)),
             "audio_24k": ctx.rel(ctx.layout.wav(i, 24000))}
    rec = {**seg, **paths, "audio": paths["audio_22k"], "split": split if split is not None else seg["official_split"]}
    return {k: rec.get(k) for k in MANIFEST_KEYS}


def step_filter(ctx: Context) -> dict[str, Any]:
    segs, early = build_segments(ctx)
    asr = {r["id"]: r for r in iter_jsonl(_work(ctx, "asr.jsonl"))}
    fcfg = ctx.cfg.filters
    for s in segs:
        a = asr.get(s["id"], {})
        s["asr_cer"] = a.get("asr_cer")
        s["asr_hyp"] = a.get("asr_hyp")
        s["reasons"] = segment_reasons(s, fcfg)
    kept = [s for s in segs if not s["reasons"]]
    train = [s for s in kept if s["official_split"] == "train"]
    evals = [s for s in kept if s["official_split"] in ("dev", "test")]
    dups = exact_duplicates([(s["id"], s["text_norm"]) for s in train])
    by_id = {s["id"]: s for s in segs}
    for d, k in dups.items():
        by_id[d]["reasons"].append("duplicate_text")
        by_id[d]["duplicate_of"] = k
    train_left = [s for s in train if s["id"] not in dups]
    leaks = near_duplicate_matches([(s["id"], s["text_norm"]) for s in train_left],
                                   [(s["id"], s["text_norm"]) for s in evals], fcfg.near_dup_jaccard, fcfg.near_dup_n)
    for q, (r, sim) in leaks.items():
        by_id[q]["reasons"].append("eval_duplicate" if sim >= 1.0 else "eval_near_duplicate")
        by_id[q]["duplicate_of"] = r
        by_id[q]["duplicate_sim"] = sim
    for s in segs:
        s["kept"] = not s["reasons"]
    write_jsonl(_work(ctx, "candidates.jsonl"), segs)
    rejected = [{**manifest_record(ctx, s, None), "audio": None, "audio_22k": None, "audio_24k": None,
                 "reasons": s["reasons"], **({"duplicate_of": s["duplicate_of"]} if "duplicate_of" in s else {})}
                for s in segs if s["reasons"]]
    rejected += [{**{k: e.get(k) for k in MANIFEST_KEYS}, "split": e["official_split"], "reasons": e["reasons"],
                  **({"detail": e["detail"]} if "detail" in e else {})} for e in early]
    rejected.sort(key=lambda r: r["id"])
    ctx.layout.manifests.mkdir(parents=True, exist_ok=True)
    write_jsonl(ctx.layout.manifests / "feruza_rejected.jsonl", rejected)
    review = sorted((s for s in segs if "asr_cer" in s["reasons"]), key=lambda s: (-(s["asr_cer"] or 0), s["id"]))
    listen_ids = set(S.pick([s["id"] for s in review], N_LISTEN, ctx.cfg.seed, S.STREAM_LISTEN)[0])
    review_rows = [{"id": s["id"], "audio_16k": s["audio_16k"], "duration": s["duration"], "split": s["official_split"],
                    "asr_cer": s["asr_cer"], "text_norm": s["text_norm"], "asr_ref": s["asr_ref"], "asr_hyp": s["asr_hyp"],
                    "other_reasons": [r for r in s["reasons"] if r != "asr_cer"], "listen": s["id"] in listen_ids}
                   for s in review]
    write_jsonl(ctx.layout.manifests / "feruza_review.jsonl", review_rows)
    reason_counts: Counter[str] = Counter()
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    for s in segs:
        for r in s["reasons"]:
            reason_counts[r] += 1
            by_split[s["official_split"]][r] += 1
    for e in early:
        for r in e["reasons"]:
            reason_counts[r] += 1
            by_split[e["official_split"]][r] += 1
    log(f"filter: segments {len(segs)}, kept {sum(1 for s in segs if s['kept'])}, early rejects {len(early)}, "
        f"reasons {dict(reason_counts)}, review list {len(review_rows)} (listen {len(listen_ids)})")
    return {"segments": len(segs), "kept": sum(1 for s in segs if s["kept"]), "early_rejects": len(early),
            "reasons": dict(sorted(reason_counts.items())),
            "reasons_by_split": {k: dict(sorted(v.items())) for k, v in sorted(by_split.items())},
            "train_exact_duplicates": len(dups), "train_eval_matches": len(leaks), "review": len(review_rows),
            "listen_ids": sorted(listen_ids)}


# --------------------------------------------------------------------------------------------- split + stats

def _dist(values: Sequence[float | None]) -> dict[str, Any]:
    return percentiles([v for v in values if v is not None])


def step_split(ctx: Context) -> dict[str, Any]:
    cands = read_jsonl(_work(ctx, "candidates.jsonl"))
    kept = {c["id"]: c for c in cands if c["kept"]}
    train = {i: c["duration"] for i, c in kept.items() if c["official_split"] == "train"}
    dev = [i for i, c in kept.items() if c["official_split"] == "dev"]
    test = [i for i, c in kept.items() if c["official_split"] == "test"]
    splits = S.make_splits(train, dev, test, ctx.cfg.seed, n_test=ctx.cfg.n_test, val_frac=ctx.cfg.val_frac,
                           subsets=ctx.cfg.subsets)
    check = S.check_splits(splits, kept)
    for name in MANIFEST_NAMES:
        ids = sorted(splits.get(name, []))
        write_jsonl(ctx.layout.manifests / f"feruza_{name}.jsonl", [manifest_record(ctx, kept[i], name) for i in ids])
    lines = [f"{name}\t{i}" for name in MANIFEST_NAMES for i in sorted(splits.get(name, []))]
    atomic_write_text(ctx.layout.manifests / "feruza_ids.txt", "\n".join(lines) + "\n")
    stats = build_stats(ctx, cands, splits, check)
    write_json(ctx.layout.manifests / "feruza_stats.json", stats)
    log("split: " + ", ".join(f"{n} {len(splits.get(n, []))} ({stats['manifests'][n]['hours']:.2f} h)"
                              for n in MANIFEST_NAMES))
    return {"counts": {n: len(splits.get(n, [])) for n in MANIFEST_NAMES},
            "ids_sha256": sha256_file(ctx.layout.manifests / "feruza_ids.txt")}


def build_stats(ctx: Context, cands: list[dict[str, Any]], splits: dict[str, list[str]],
                check: dict[str, Any]) -> dict[str, Any]:
    by_id = {c["id"]: c for c in cands}
    edges = list(range(0, 21))
    manifests = {}
    for name in MANIFEST_NAMES:
        items = [by_id[i] for i in splits.get(name, [])]
        durs = [c["duration"] for c in items]
        manifests[name] = {"count": len(items), "hours": round(sum(durs) / 3600, 4),
                           "duration": _dist(durs), "duration_hist": histogram(durs, edges),
                           "resegmented": sum(1 for c in items if c["resegmented"]),
                           "snr_db": _dist([c["snr_db"] for c in items]), "asr_cer": _dist([c["asr_cer"] for c in items]),
                           "lufs_in": _dist([c["lufs_in"] for c in items])}
    infos = {s: ctx.state.info(s) or {} for s in STEPS}
    flags: Counter[str] = Counter()
    tflags: Counter[str] = Counter()
    for c in cands:
        flags.update(c.get("flags", []))
        tflags.update(c.get("text_flags", []))
    return {
        "dataset": "FeruzaSpeech", "created_at": utc_now(), "seed": ctx.cfg.seed,
        "seeds": {"splits": ctx.cfg.seed, "streams": {"test": S.STREAM_TEST, "val": S.STREAM_VAL,
                                                       "subsets": S.STREAM_SUBSETS, "listen": S.STREAM_LISTEN}},
        "thresholds": ctx.cfg.filters.to_dict(), "cuts": ctx.cfg.cuts.to_dict(), "audio": ctx.cfg.audio.to_dict(),
        "split_rules": {"n_test": ctx.cfg.n_test, "val_frac": ctx.cfg.val_frac, "subsets_hours": ctx.cfg.subsets},
        "manifests": manifests,
        "all_segments": {"count": len(cands), "hours": round(sum(c["duration"] for c in cands) / 3600, 4),
                         "duration_hist": histogram([c["duration"] for c in cands], edges),
                         "snr_db": _dist([c["snr_db"] for c in cands]), "asr_cer": _dist([c["asr_cer"] for c in cands]),
                         "lufs_in": _dist([c["lufs_in"] for c in cands]),
                         "snr_hist": histogram([c["snr_db"] for c in cands], list(range(-20, 101, 5))),
                         "cer_hist": histogram([c["asr_cer"] for c in cands],
                                               [0, .01, .02, .05, .1, .15, .2, .3, .5, 1.0, 10.0])},
        "filter": infos.get("filter", {}), "inventory": _strip(infos.get("inventory", {})),
        "text": _strip(infos.get("text", {})), "audio_step": _strip(infos.get("audio", {})),
        "align": _strip(infos.get("align", {})), "asr": _strip(infos.get("asr", {})),
        "flags": dict(sorted(flags.items())), "text_flags": dict(sorted(tflags.items())),
        "split_checks": check,
    }


def _strip(info: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in info.items() if k not in ("step", "dataset", "config_sha256")}


# --------------------------------------------------------------------------------------------- resample

def _resample_shard(items: list[dict[str, Any]], root: str, rates: Sequence[int]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        x = A.read_audio(Path(root) / it["src"])
        rec: dict[str, Any] = {"id": it["id"], "n16k": int(len(x)), "clipped": {}, "lengths": {}}
        for sr, dst in zip(rates, it["dst"]):
            y = A.resample(x, SR, sr)
            rec["clipped"][str(sr)] = A.write_wav(Path(root) / dst, y, sr)
            rec["lengths"][str(sr)] = int(len(y))
        out.append(rec)
    return out


def step_resample(ctx: Context) -> dict[str, Any]:
    ids: set[str] = set()
    recs: dict[str, dict[str, Any]] = {}
    for name in MANIFEST_NAMES:
        for r in iter_jsonl(ctx.layout.manifests / f"feruza_{name}.jsonl"):
            ids.add(r["id"])
            recs[r["id"]] = r
    items = [{"key": i, "id": i, "src": recs[i]["audio_16k"], "dst": [recs[i]["audio_22k"], recs[i]["audio_24k"]]}
             for i in sorted(ids)]
    for sr in RESAMPLE_RATES:
        clean_tmp_files(ctx.layout.wav_dir(sr))
    fn = functools.partial(_resample_shard, root=str(ctx.cfg.root), rates=RESAMPLE_RATES)
    out = sharded_map(ctx.layout.work, "resample", items, fn, shard_size=ctx.cfg.shard_rows, workers=ctx.cfg.workers)
    bad_len = 0
    clipped = Counter()
    for r in out:
        for sr in RESAMPLE_RATES:
            exp = r["n16k"] * sr / SR
            if abs(r["lengths"][str(sr)] - exp) > 1.0:
                bad_len += 1
            clipped[str(sr)] += r["clipped"][str(sr)]
    info = {"files": len(out), "rates": list(RESAMPLE_RATES), "quality": "VHQ", "length_mismatch": bad_len,
            "clipped_samples": dict(clipped)}
    stats_path = ctx.layout.manifests / "feruza_stats.json"
    stats = read_json(stats_path, {}) or {}
    stats["resample"] = info
    write_json(stats_path, stats)
    log(f"resample: {len(out)} items x {len(RESAMPLE_RATES)} rates, length mismatches {bad_len}, clipped samples "
        f"{dict(clipped)}")
    return info


# --------------------------------------------------------------------------------------------- driver

STEP_FUNCS: dict[str, Callable[[Context], dict[str, Any]]] = {
    "inventory": step_inventory, "text": step_text, "audio": step_audio, "copy_asr": step_copy_asr,
    "align": step_align, "asr": step_asr, "filter": step_filter, "split": step_split, "resample": step_resample,
}


def downstream(step: str) -> list[str]:
    """Steps that read the output of `step`, directly or indirectly."""
    out: list[str] = []
    frontier = [step]
    while frontier:
        cur = frontier.pop()
        for s, deps in DEPS.items():
            if cur in deps and s not in out:
                out.append(s)
                frontier.append(s)
    return [s for s in STEPS if s in out]


def _clear_work(ctx: Context, step: str) -> None:
    names = {"inventory": ("inventory_hash",), "text": ("text",), "audio": ("audio",), "align": ("align", "cut"),
             "asr": ("asr",), "resample": ("resample",)}.get(step, ())
    for n in names:
        d = ctx.layout.work / n
        if d.is_dir():
            shutil.rmtree(d)


def run(ctx: Context, steps: Sequence[str], redo: Sequence[str] = ()) -> dict[str, Any]:
    """Run `steps` (in pipeline order). Returns {step: done-marker info}."""
    unknown = [s for s in list(steps) + list(redo) if s not in STEPS]
    if unknown:
        raise PrepError(f"unknown step(s): {', '.join(unknown)}; known: {', '.join(STEPS)}")
    for s in redo:
        for t in [s, *downstream(s)]:
            if ctx.state.clear(t):
                log(f"redo: cleared done-marker of {t}")
            _clear_work(ctx, t)
    results: dict[str, Any] = {}
    for step in [s for s in STEPS if s in steps]:
        cfg_sha = sha256_text(json_line(step_config(ctx, step)))
        if ctx.state.is_done(step):
            info = ctx.state.info(step) or {}
            if info.get("config_sha256") != cfg_sha:
                raise PrepError(f"step {step} is done with other settings; rerun it with --redo {step}")
            log(f"{step}: already done ({info.get('finished_at')}), skipped")
            results[step] = info
            continue
        _require(ctx, step)
        started = ctx.state.started_config(step)
        if started is not None and started != cfg_sha:
            log(f"{step}: an interrupted run with other settings left partial results; they are discarded")
            _clear_work(ctx, step)
        ctx.state.mark_started(step, cfg_sha)
        log(f"{step}: start")
        info = STEP_FUNCS[step](ctx)
        ctx.state.mark_done(step, {"config_sha256": cfg_sha, **info})
        results[step] = info
    return results


def parse_steps(text: str) -> list[str]:
    if text.strip() == "all":
        return list(STEPS)
    return [s.strip() for s in text.split(",") if s.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m prep.feruza", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="repo root (uzbek-tts-benchmark)")
    p.add_argument("--steps", default="all", help=f"all or a comma list of {','.join(STEPS)}")
    p.add_argument("--redo", default="", help="comma list of steps to rerun (their downstream steps are reset)")
    p.add_argument("--feruza-dir", type=Path, default=None, help="dataset root (default data/raw/feruzaspeech)")
    p.add_argument("--asr-src", type=Path, default=CLUSTER_ASR_RUN,
                   help="ASR run folder to copy (default: $UZTTS_ASR_ROOT/experiments/large_char_s1)")
    p.add_argument("--asr-hf-home", type=Path, default=None,
                   help="ASR HF_HOME (default: the run's recorded HF_HOME, then <ASR root>/.cache/huggingface)")
    p.add_argument("--model-dir", type=Path, default=None,
                   help="where copy_asr puts the model and align/asr load it (default models/asr/large_char_s1)")
    p.add_argument("--device", default="cuda", help="cuda | cpu (one GPU: choose it with CUDA_VISIBLE_DEVICES)")
    p.add_argument("--precision", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    p.add_argument("--workers", type=int, default=8, help="CPU processes for the CPU steps")
    p.add_argument("--batch-seconds", type=float, default=600.0, help="padded audio seconds per GPU batch")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--min-snr", type=float, default=FilterConfig.min_snr_db)
    p.add_argument("--max-cer", type=float, default=FilterConfig.max_asr_cer)
    p.add_argument("--max-clip", type=float, default=FilterConfig.max_clip_frac)
    p.add_argument("--cut-at", default="midpoint", choices=CUT_MODES,
                   help="cut position in the CTC gap (midpoint: CONTRACTS 3.2 step 4; quietest: see prep/README.md)")
    p.add_argument("--allow-bad-audio", "--allow-missing-audio", dest="allow_bad_audio", action="store_true",
                   help="inventory: reject TSV rows whose audio is missing or not 16 kHz mono instead of stopping")
    p.add_argument("--clause-dashes", action="store_true",
                   help="text: also split clause units at spaced dashes (not in CONTRACTS 3.2 step 2, which has "
                        "', ; :' only; see prep/README.md section 5); needs --redo text")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    stdout_utf8()
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    cfg = Config(root=root, feruza_dir=args.feruza_dir.resolve() if args.feruza_dir else None, asr_src=args.asr_src,
                 asr_hf_home=args.asr_hf_home, model_dir=args.model_dir, device=args.device, precision=args.precision, workers=args.workers,
                 batch_seconds=args.batch_seconds, seed=args.seed, allow_bad_audio=args.allow_bad_audio,
                 clause_dashes=args.clause_dashes,
                 cuts=replace(CutConfig(), cut_at=args.cut_at),
                 filters=replace(FilterConfig(), min_snr_db=args.min_snr, max_asr_cer=args.max_cer,
                                 max_clip_frac=args.max_clip))
    try:
        run(Context(cfg), parse_steps(args.steps), parse_steps(args.redo) if args.redo else [])
    except PrepError as err:
        log(f"ERROR: {err}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
