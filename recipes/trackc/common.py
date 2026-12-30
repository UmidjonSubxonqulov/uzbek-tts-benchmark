"""Shared helpers of the Track C adapters: text items, seeds, output audio, the resumable synthesis folder, the P1
reference clip, environment facts and failure labels that can never hold text.

Standard library at import time (numpy, soundfile, soxr and torch are imported inside the functions).

- Items: `read_items(texts, ids)` = the Matcha reader (JSONL `id`/`text_norm`, TSV or plain lines) restricted to the
  ids of an ids file (every listed id must exist; texts-file order).
- Seeds: `utterance_seed(seed, id)` is the Matcha / VITS / F5 rule `int(sha256(f"{seed}:{id}")[:8], 16) &
  0x7FFFFFFF`; `seed_all` seeds `random`, numpy and torch (all devices) before every utterance, so each file is
  reproducible on its own and independent of the order of synthesis.
- Output: `to_out` resamples with soxr VHQ (`recipes.m4_matcha.synth.resample`) and clips to [-1, 1], returning the
  pre-clip peak and the clipped fraction; `write_wav_atomic` writes PCM_16 through `<stem>.tmp<pid>.wav` and
  `os.replace`. `failure_reason` is `recipes.m4_matcha.synth.audio_failure` ("empty" / "non-finite output").
- `SynthDir`: `<out>/<id>.wav` + `synth.json`. synth.json (status "running") exists before the first wav and is
  rewritten every `flush_every` items and at the end; a rerun resumes only with the same identity (system, model
  file hashes, parameters, texts and ids hashes); wavs without a synth.json are refused; partial temp files are
  deleted. Failures are a list of {"id", "reason"} (the VITS / Matcha format eval.score reads).
- `load_f5_reference`: the D-F5-6 train clip through data/processed/f5/reference.json, checked (train manifest,
  sha256, 24 kHz mono). Its transcript is returned for the model only; `provenance()` drops text and audio.
- `safe_label(exc)`: "error_<type>". Exception messages are never stored or printed (they can contain the input).
"""

from __future__ import annotations

import json
import os
import platform
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import (REPO_ROOT, RecipeError, iter_jsonl, read_json, sha256_file, sha256_text,
                                      utc_now, write_json)
from recipes.m4_matcha.synth import audio_failure, read_texts, resample
from recipes.m4_matcha.synth import utterance_seed as _matcha_utterance_seed
from recipes.trackc import pins

SR_OUT = 16000                       # evaluation domain (D-004)
SUBTYPE = "PCM_16"
FLUSH_EVERY = 20
SEED_RULE = "random/numpy/torch.manual_seed(int(sha256(f'{seed}:{id}')[:8],16) & 0x7FFFFFFF) per utterance"
TMP_GLOB = "*.tmp[0-9]*.wav"
_TMP_RE = re.compile(r"^.+\.tmp\d+\.wav$")
IDENTITY_KEYS = ("system", "model_files_sha256", "params", "texts_sha256", "ids_sha256")
TRAIN_MANIFEST = Path("data") / "manifests" / "feruza_train.jsonl"


class Terminated(BaseException):
    """SIGTERM arrived (queue runner stop protocol): the synthesis folder is closed with status "stopped"."""


# --------------------------------------------------------------------------------------------- items and seeds

def read_items(texts: Path, ids: Path | None = None) -> list[tuple[str, str]]:
    """(id, text_norm) of `texts`, optionally only the ids listed in `ids` (one per line, `#` comments). Every listed
    id must exist and appear once; the result keeps the order of the texts file."""
    items = read_texts(Path(texts))
    if ids is None:
        return items
    wanted = [ln.strip() for ln in Path(ids).read_text(encoding="utf-8").splitlines()
              if ln.strip() and not ln.lstrip().startswith("#")]
    if len(set(wanted)) != len(wanted):
        raise RecipeError(f"{Path(ids).name}: duplicate ids")
    have = {uid for uid, _ in items}
    missing = [w for w in wanted if w not in have]
    if missing:
        raise RecipeError(f"{len(missing)} ids of {Path(ids).name} are not in {Path(texts).name} (first {missing[0]})")
    keep = set(wanted)
    return [(uid, t) for uid, t in items if uid in keep]


def utterance_seed(seed: int, uid: str) -> int:
    """The per-utterance seed of every recipe of this benchmark (recipes.m4_matcha.synth.utterance_seed)."""
    return _matcha_utterance_seed(seed, uid)


def seed_all(s: int) -> None:
    """random, numpy and torch (CPU and every CUDA device) seeded with `s`."""
    import random

    import numpy as np

    random.seed(int(s))
    np.random.seed(int(s) % (2**32))
    try:
        import torch
    except ImportError:  # pragma: no cover - every env that synthesises has torch
        return
    torch.manual_seed(int(s))


# --------------------------------------------------------------------------------------------- output audio

def to_out(wave: Any, sr_in: int, sr_out: int = SR_OUT) -> tuple[Any, float, float]:
    """(float32 audio at `sr_out` clipped to [-1, 1], peak before clipping, fraction of samples clipped)."""
    import numpy as np

    a = np.asarray(wave, dtype=np.float32).reshape(-1)
    y = resample(a, int(sr_in), int(sr_out))
    if y.size == 0:
        return y.astype(np.float32), 0.0, 0.0
    mag = np.abs(y)
    peak = float(mag.max()) if np.isfinite(mag).all() else float("nan")
    clipped = float(np.mean(mag > 1.0))
    return np.clip(y, -1.0, 1.0).astype(np.float32), peak, clipped


def write_wav_atomic(path: Path, audio: Any, sr: int) -> None:
    """PCM_16 through `<stem>.tmp<pid>.wav` and `os.replace`, so a killed writer never leaves a partial result."""
    import soundfile as sf

    path = Path(path)
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.wav")
    try:
        sf.write(str(tmp), audio, int(sr), subtype=SUBTYPE)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def failure_reason(wave: Any) -> str | None:
    """PREREG 4 failure label of a waveform ("empty" / "non-finite output"), or None when it can be written."""
    return audio_failure(wave)


def safe_label(exc: BaseException) -> str:
    """"error_<exception type>" ([a-z0-9_]); the message is never used (it can contain the input text)."""
    return "error_" + (re.sub(r"[^a-z0-9]+", "_", type(exc).__name__.lower()).strip("_")[:40] or "unknown")


def is_device_error(exc: BaseException) -> bool:
    """CUDA out of memory or another device / driver error: not a TTS failure, the run aborts and a rerun resumes.
    The message is inspected here only; it is never stored or printed."""
    name = type(exc).__name__
    if "OutOfMemory" in name or "Accelerator" in name or "cuda" in name.lower():
        return True
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except (ImportError, AttributeError):  # pragma: no cover
        pass
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(k in msg for k in ("cuda", "cublas", "cudnn", "nccl", "out of memory", "device-side"))
    return False


# --------------------------------------------------------------------------------------------- provenance

def rel(path: Path, root: Path = REPO_ROOT) -> str:
    """`path` relative to `root` (POSIX) when inside it, else the absolute POSIX path."""
    p, r = Path(path).resolve(), Path(root).resolve()
    return p.relative_to(r).as_posix() if p.is_relative_to(r) else p.as_posix()


def sha256_or_none(path: Path | None) -> str | None:
    return sha256_file(Path(path)) if path is not None and Path(path).is_file() else None


def sha256_json(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str))


def adapter_sha256() -> dict[str, str]:
    """sha256 of every recipes/trackc/*.py file (recorded in synth.json, smoke.json and the system cards)."""
    here = Path(__file__).resolve().parent
    return {f"recipes/trackc/{p.name}": sha256_file(p) for p in sorted(here.glob("*.py"))}


def env_info(lock: Path | None = None) -> dict[str, Any]:
    """Python, package versions (from the installed metadata, nothing imported), CUDA facts when torch is already
    imported, and the sha256 of the env's requirements.lock if present."""
    from importlib import metadata

    info: dict[str, Any] = {"python": platform.python_version(), "platform": sys.platform}
    for pkg in ("torch", "torchaudio", "transformers", "omnivoice", "accelerate", "huggingface-hub", "numpy",
                "soundfile", "soxr", "pydub"):
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = None
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            info["cuda_build"] = torch.version.cuda
            info["cuda_available"] = bool(torch.cuda.is_available())
            if info["cuda_available"]:
                info["gpu"] = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001 - facts only
            pass
    info["lock_sha256"] = sha256_or_none(lock)
    return info


# --------------------------------------------------------------------------------------------- the P1 reference

def load_f5_reference(root: Path = REPO_ROOT) -> dict[str, Any]:
    """The D-F5-6 reference clip, as recipes.m6_f5 reads it, with stricter checks: data/processed/f5/reference.json
    must name `pins.F5_REF_ID` with an audio sha256 starting with `pins.F5_REF_SHA_PREFIX`; the record must be in
    feruza_train.jsonl (a reference never comes from val or test); the `audio_24k` file must have that sha256 and be
    24 kHz mono. Returns id, samples, audio (float32), audio_sha256, text (for the model only), text_sha256."""
    import numpy as np
    import soundfile as sf

    root = Path(root)
    ref_json = root / pins.F5_REFERENCE_JSON
    chosen = read_json(ref_json, default=None) or {}
    rid, want = chosen.get("id"), chosen.get("audio_sha256")
    if not rid or not want:
        raise RecipeError(f"{rel(ref_json, root)} is missing or has no id / audio_sha256 (run recipes.m6_f5 prepare)")
    rid = str(rid)
    if rid != pins.F5_REF_ID or not str(want).startswith(pins.F5_REF_SHA_PREFIX):
        raise RecipeError(f"{rel(ref_json, root)} names {rid} / {str(want)[:8]}, the D-F5-6 clip is "
                          f"{pins.F5_REF_ID} / {pins.F5_REF_SHA_PREFIX}")
    manifest = root / TRAIN_MANIFEST
    if not manifest.is_file():
        raise RecipeError(f"{rel(manifest, root)} is missing")
    rec = next((r for r in iter_jsonl(manifest) if str(r.get("id")) == rid), None)
    if rec is None:
        raise RecipeError(f"reference {rid} is not in feruza_train.jsonl (a reference must come from train)")
    if not rec.get("audio_24k"):
        raise RecipeError(f"reference {rid}: the train record has no audio_24k")
    wav = root / str(rec["audio_24k"])
    if not wav.is_file():
        raise RecipeError(f"reference {rid}: {rel(wav, root)} is missing")
    sha = sha256_file(wav)
    if sha != want:
        raise RecipeError(f"reference {rid}: audio sha256 {sha[:12]} != reference.json {str(want)[:12]}")
    audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    if sr != pins.OMNIVOICE_SR or audio.shape[1] != 1:
        raise RecipeError(f"reference {rid}: {sr} Hz x {audio.shape[1]} channels, expected 24000 Hz mono")
    text = rec.get("text_norm")
    if not isinstance(text, str) or not text.strip():
        raise RecipeError(f"reference {rid}: the train record has no text_norm (a clone prompt needs its transcript)")
    return {"id": rid, "samples": int(audio.shape[0]), "audio": np.ascontiguousarray(audio[:, 0]),
            "audio_sha256": sha, "text": text, "text_sha256": sha256_text(text), "sr": int(sr),
            "source": "data/processed/f5/reference.json (D-F5-6)"}


def provenance(ref: dict[str, Any] | None) -> dict[str, Any] | None:
    """What may be recorded about a reference: never its text or audio."""
    if ref is None:
        return None
    return {k: ref[k] for k in ("id", "audio_sha256", "samples", "text_sha256", "source") if k in ref}


# --------------------------------------------------------------------------------------------- synthesis folder

class SynthDir:
    """`<out>/<id>.wav` + `<out>/synth.json` of one synthesis run (module docstring).

    `base` holds the provenance fields written at the top of synth.json; `base[k]` for k in IDENTITY_KEYS is the
    identity a rerun must match. `order` is the id order of the texts file (rows and failures keep it)."""

    def __init__(self, out: Path, *, base: dict[str, Any], order: Iterable[str], overwrite: bool = False,
                 flush_every: int = FLUSH_EVERY):
        self.out = Path(out)
        self.path = self.out / "synth.json"
        self.base = dict(base)
        self.identity = {k: self.base.get(k) for k in IDENTITY_KEYS}
        self.order = list(order)
        self.index = {u: i for i, u in enumerate(self.order)}
        self.overwrite = bool(overwrite)
        self.flush_every = max(1, int(flush_every))
        self.rows: dict[str, dict[str, Any]] = {}
        self.failures: dict[str, dict[str, Any]] = {}
        self.sessions: list[dict[str, Any]] = []
        self.started_at = utc_now()
        self.session_started_at = self.started_at
        self.n_session = 0
        self.n_skipped = 0
        self._pending = 0

    # -- lifecycle
    def open(self) -> "SynthDir":
        out = self.out
        old = read_json(self.path, default=None) if self.path.is_file() else None
        if self.overwrite:
            for uid in self.order:
                self.wav(uid).unlink(missing_ok=True)
            old = None
        elif old is not None:
            prev = {k: old.get(k) for k in IDENTITY_KEYS}
            if prev != self.identity:
                changed = [k for k in IDENTITY_KEYS if prev.get(k) != self.identity.get(k)]
                raise RecipeError(f"{out} holds audio of another {'/'.join(changed)}; use a new --out or --overwrite")
            self.rows = {r["id"]: r for r in old.get("utterances") or [] if isinstance(r, dict)
                         and r.get("id") in self.index}
            self.failures = {f["id"]: {"id": f["id"], "reason": f.get("reason")} for f in old.get("failures") or []
                             if isinstance(f, dict) and f.get("id") in self.index and not self.wav(f["id"]).is_file()}
            self.sessions = list(old.get("sessions") or [])
            self.started_at = old.get("started_at") or self.started_at
        elif out.is_dir() and any(not _TMP_RE.match(p.name) for p in out.glob("*.wav")):
            raise RecipeError(f"{out} holds wavs but no synth.json, so their model and settings are unknown; use a new "
                              "--out or --overwrite")
        out.mkdir(parents=True, exist_ok=True)
        for tmp in out.glob(TMP_GLOB):
            tmp.unlink(missing_ok=True)
        self.flush()
        return self

    def wav(self, uid: str) -> Path:
        return self.out / f"{uid}.wav"

    def skip(self, uid: str) -> None:
        self.n_skipped += 1

    def start(self, uid: str) -> None:
        """`uid` is generated again: an earlier failure entry no longer holds."""
        self.failures.pop(uid, None)

    def add_row(self, row: dict[str, Any]) -> None:
        self.rows[row["id"]] = row
        self.failures.pop(row["id"], None)
        self.n_session += 1
        self._tick()

    def add_failure(self, uid: str, reason: str) -> None:
        self.failures[uid] = {"id": uid, "reason": str(reason)}
        self.rows.pop(uid, None)
        self._tick()

    @property
    def n_failed(self) -> int:
        return len(self.failures)

    def _tick(self) -> None:
        self._pending += 1
        if self._pending >= self.flush_every:
            self.flush()

    def summary(self, status: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        n_written = sum(1 for u in self.order if self.wav(u).is_file())
        return {**self.base, "identity_sha256": sha256_json(self.identity), "n_items": len(self.order),
                "status": status, "n_written": n_written, "n_written_session": self.n_session,
                "n_skipped": self.n_skipped, "n_failed": len(self.failures),
                "failures": sorted(self.failures.values(), key=lambda f: self.index.get(f["id"], len(self.index))),
                "utterances": sorted(self.rows.values(), key=lambda r: self.index.get(r["id"], len(self.index))),
                "started_at": self.started_at, "updated_at": utc_now(), "sessions": self.sessions,
                **(extra or {})}

    def flush(self) -> None:
        write_json(self.path, self.summary("running"))
        self._pending = 0

    def close(self, status: str, **extra: Any) -> dict[str, Any]:
        """Final synth.json. Rows are rebuilt (duration only) for wavs written just before an interruption."""
        import soundfile as sf

        for uid in self.order:
            if uid not in self.rows and self.wav(uid).is_file():
                inf = sf.info(str(self.wav(uid)))
                self.rows[uid] = {"id": uid, "duration_s": round(inf.frames / float(inf.samplerate), 4),
                                  "rebuilt_from_wav": True}
                self.failures.pop(uid, None)
        session = {"started_at": self.session_started_at, "finished_at": utc_now(), "status": status,
                   "n_written": self.n_session, "n_skipped": self.n_skipped, "n_failed": len(self.failures),
                   **{k: extra.get(k) for k in ("abort_reason", "wall_s", "rtf_total", "peak_vram_gib")}}
        self.sessions.append(session)
        rec = self.summary(status, {**extra, "finished_at": session["finished_at"]})
        write_json(self.path, rec)
        return rec
