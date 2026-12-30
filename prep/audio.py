"""Audio master processing (CONTRACTS 3.2 step 3 and step 9; spec 6.1).

Chain for one segment of a 16 kHz mono file (`process_segment`):
1. clipping fraction of the input samples (|x| >= 0.999);
2. trim of leading/trailing silence with an energy rule on 25 ms frames every 10 ms: a frame is active when its RMS
   level is at least max(loudest frame - `rel_db`, `floor_db`); the kept span runs from the first to the last
   active frame plus a 100 ms margin on each side (clamped to the signal), so at least 100 ms (at most 100 ms + one
   25 ms frame) of the quiet part stays next to the speech;
3. loudness normalisation to -23 LUFS (pyloudnorm, ITU-R BS.1770-4 integrated loudness) with a peak guard: if the
   sample peak after the gain would exceed -1 dBFS, the gain is lowered to put the peak at -1 dBFS and the
   reduction is recorded;
4. WADA-SNR of the result (Kim & Stern, Interspeech 2008).
Outputs are written as mono PCM16 WAV; 22.05 / 24 kHz copies come from the 16 kHz master with soxr VHQ.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SR = 16000
CLIP_LEVEL = 0.999
PCM16_SCALE = 32768.0


@dataclass(frozen=True)
class AudioConfig:
    """Parameters of the audio chain (logged into the stats files)."""

    sample_rate: int = SR
    trim_win_s: float = 0.025
    trim_hop_s: float = 0.010
    trim_rel_db: float = 40.0          # active: frame level >= loudest frame - rel_db ...
    trim_floor_db: float = -60.0       # ... and >= this absolute floor (dBFS RMS)
    trim_margin_s: float = 0.100
    target_lufs: float = -23.0
    peak_ceiling_db: float = -1.0
    clip_level: float = CLIP_LEVEL

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------------------------- io

class AudioFormatError(ValueError):
    """The file is not 16 kHz mono (or unreadable)."""


def read_audio(path: Path, *, expect_sr: int | None = SR, expect_mono: bool = True,
               start: int = 0, stop: int | None = None) -> np.ndarray:
    """float32 samples of `path` ([start, stop) frames); AudioFormatError unless the rate / channels are right."""
    try:
        info = sf.info(str(path))
    except Exception as err:  # noqa: BLE001 - libsndfile reports broken files variously
        raise AudioFormatError(f"unreadable: {type(err).__name__}") from None
    if expect_sr is not None and int(info.samplerate) != expect_sr:
        raise AudioFormatError(f"sample_rate_{info.samplerate}")
    if expect_mono and int(info.channels) != 1:
        raise AudioFormatError(f"channels_{info.channels}")
    data, _ = sf.read(str(path), dtype="float32", always_2d=True, start=start, stop=stop)
    return np.ascontiguousarray(data[:, 0] if data.shape[1] == 1 else data.mean(axis=1), dtype=np.float32)


def pcm16_sha256(path: Path, *, expect_sr: int = SR) -> str:
    """sha256 of the decoded mono int16 little-endian PCM samples of `path`.

    This is the `audio_sha256` convention of the authors' CTC ASR code base (src/data/manifest.py: "sha256 of the
    16 kHz int16 little-endian mono PCM bytes", computed in src/data/convert.py from the samples written to FLAC),
    not the sha256 of the file bytes. AudioFormatError when the file is unreadable or not `expect_sr` mono."""
    import hashlib

    try:
        info = sf.info(str(path))
    except Exception as err:  # noqa: BLE001 - libsndfile reports broken files variously
        raise AudioFormatError(f"unreadable: {type(err).__name__}") from None
    if int(info.samplerate) != expect_sr:
        raise AudioFormatError(f"sample_rate_{info.samplerate}")
    if int(info.channels) != 1:
        raise AudioFormatError(f"channels_{info.channels}")
    try:
        ints, _ = sf.read(str(path), dtype="int16", always_2d=False)
    except Exception as err:  # noqa: BLE001
        raise AudioFormatError(f"unreadable: {type(err).__name__}") from None
    return hashlib.sha256(np.ascontiguousarray(ints, dtype="<i2").tobytes()).hexdigest()


def to_pcm16(x: np.ndarray) -> tuple[np.ndarray, int]:
    """int16 samples (x * 32768, rounded, clipped) and the number of samples that had to be clipped."""
    scaled = np.round(np.asarray(x, dtype=np.float64) * PCM16_SCALE)
    clipped = int(np.count_nonzero((scaled > 32767) | (scaled < -32768)))
    return np.clip(scaled, -32768, 32767).astype(np.int16), clipped


def write_wav(path: Path, x: np.ndarray, sr: int) -> int:
    """Atomically write mono PCM16 WAV; returns the number of clipped samples."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm, clipped = to_pcm16(x)
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.wav")
    try:
        sf.write(str(tmp), pcm, sr, subtype="PCM_16", format="WAV")
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return clipped


# --------------------------------------------------------------------------------------------- measures

def clip_fraction(x: np.ndarray, level: float = CLIP_LEVEL) -> float:
    if len(x) == 0:
        return 0.0
    return float(np.count_nonzero(np.abs(x) >= level) / len(x))


def frame_levels_db(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    """RMS level (dBFS) of frames [k*hop, k*hop + win); a signal shorter than `win` is one zero-padded frame."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    power = np.mean(x[idx] ** 2, axis=1)
    return 10.0 * np.log10(power + 1e-12)


def trim_span(x: np.ndarray, cfg: AudioConfig = AudioConfig()) -> tuple[int, int] | None:
    """[start, end) sample span kept by the silence trim, or None when no frame is active (silence)."""
    sr = cfg.sample_rate
    win = int(round(cfg.trim_win_s * sr))
    hop = int(round(cfg.trim_hop_s * sr))
    margin = int(round(cfg.trim_margin_s * sr))
    if len(x) == 0:
        return None
    db = frame_levels_db(x, win, hop)
    threshold = max(float(db.max()) - cfg.trim_rel_db, cfg.trim_floor_db)
    active = np.nonzero(db >= threshold)[0]
    if active.size == 0:
        return None
    first, last = int(active[0]), int(active[-1])
    start = max(0, first * hop - margin)
    end = min(len(x), last * hop + win + margin)
    return start, end


@lru_cache(maxsize=4)
def _meter(sr: int) -> Any:
    import pyloudnorm

    return pyloudnorm.Meter(sr)


def integrated_loudness(x: np.ndarray, sr: int = SR) -> float | None:
    """BS.1770 integrated loudness (LUFS); None when shorter than one 400 ms block; -inf for digital silence."""
    meter = _meter(sr)
    if len(x) < int(round(meter.block_size * sr)) + 1:
        return None
    return float(meter.integrated_loudness(np.asarray(x, dtype=np.float64)))


def loudness_gain(lufs_in: float, peak: float, cfg: AudioConfig = AudioConfig()) -> tuple[float, float]:
    """(gain dB, peak-guard reduction dB >= 0) that bring `lufs_in` to the target without passing the ceiling."""
    gain = cfg.target_lufs - lufs_in
    if peak > 0:
        peak_db = 20.0 * math.log10(peak)
        allowed = cfg.peak_ceiling_db - peak_db
        if gain > allowed:
            return allowed, gain - allowed
    return gain, 0.0


# WADA-SNR lookup table: E-function values for SNR -20..100 dB of the Gamma(0.4) speech model in
# Kim & Stern (2008); the values are those of the authors' MATLAB implementation (as distributed with LabROSA snreval).
_WADA_DB = np.arange(-20, 101, dtype=np.float64)
_WADA_G = np.array([
    0.40974774, 0.40986926, 0.40998566, 0.40969089, 0.40986186, 0.40999006, 0.41027138, 0.41052627, 0.41101024,
    0.41143264, 0.41231718, 0.41337272, 0.41526426, 0.4178192, 0.42077252, 0.42452799, 0.42918886, 0.43510373,
    0.44234195, 0.45161485, 0.46221153, 0.47491647, 0.48883809, 0.50509236, 0.52353709, 0.54372088, 0.56532427,
    0.58847532, 0.61346212, 0.63954496, 0.66750818, 0.69583724, 0.72454762, 0.75414799, 0.78323148, 0.81240985,
    0.84219775, 0.87166406, 0.90030504, 0.92880418, 0.95655449, 0.9835349, 1.01047155, 1.0362095, 1.06136425,
    1.08579312, 1.1094819, 1.13277995, 1.15472826, 1.17627308, 1.19703503, 1.21671694, 1.23535898, 1.25364313,
    1.27103891, 1.28718029, 1.30302865, 1.31839527, 1.33294817, 1.34700935, 1.3605727, 1.37345513, 1.38577122,
    1.39733504, 1.40856397, 1.41959619, 1.42983624, 1.43958467, 1.44902176, 1.45804831, 1.46669568, 1.47486938,
    1.48269965, 1.49034339, 1.49748214, 1.50435106, 1.51076426, 1.51698915, 1.5229097, 1.528578, 1.53389835,
    1.5391211, 1.5439065, 1.54858517, 1.55310776, 1.55744391, 1.56164927, 1.56566348, 1.56938671, 1.57307767,
    1.57654764, 1.57980083, 1.58304129, 1.58602496, 1.58880681, 1.59162477, 1.5941969, 1.59693155, 1.599446,
    1.60185011, 1.60408668, 1.60627134, 1.60826199, 1.61004547, 1.61192472, 1.61369656, 1.61534074, 1.61688905,
    1.61838916, 1.61985374, 1.62135878, 1.62268119, 1.62390423, 1.62513143, 1.62632463, 1.6274027, 1.62842767,
    1.62945532, 1.6303307, 1.63128026, 1.63204102])


def wada_snr(x: np.ndarray) -> float | None:
    """Blind SNR estimate (dB, -20..100) of a speech signal by waveform amplitude distribution analysis."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return None
    peak = float(np.max(np.abs(x)))
    if peak <= 0.0:
        return None
    eps = 1e-10
    a = np.abs(x / peak)
    a[a < eps] = eps
    v1 = max(eps, float(a.mean()))           # E[|z|]
    v2 = float(np.log(a).mean())             # E[log |z|]
    v3 = math.log(v1) - v2
    below = np.nonzero(_WADA_G < v3)[0]
    if below.size == 0:
        return float(_WADA_DB[0])
    i = int(below.max())
    if i == len(_WADA_DB) - 1:
        return float(_WADA_DB[-1])
    return float(_WADA_DB[i] + (v3 - _WADA_G[i]) / (_WADA_G[i + 1] - _WADA_G[i]) * (_WADA_DB[i + 1] - _WADA_DB[i]))


# --------------------------------------------------------------------------------------------- chain

def process_segment(x: np.ndarray, cfg: AudioConfig = AudioConfig(), *, trim: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the chain on raw samples `x`; returns (processed float32 samples, info).

    info: clip_frac (of the untrimmed input), trim [start, end) in input samples, lufs_in, gain_db, peak_guard_db,
    snr_db, n_samples, duration, reason (None, "silent").
    """
    x = np.asarray(x, dtype=np.float32)
    info: dict[str, Any] = {"clip_frac": clip_fraction(x, cfg.clip_level), "reason": None, "flags": []}
    span = trim_span(x, cfg) if trim else ((0, len(x)) if len(x) else None)
    if span is None:
        info.update({"trim": [0, len(x)], "n_samples": 0, "duration": 0.0, "lufs_in": None, "gain_db": 0.0,
                     "peak_guard_db": 0.0, "snr_db": None, "reason": "silent"})
        return np.zeros(0, dtype=np.float32), info
    y = x[span[0]:span[1]].astype(np.float64)
    lufs = integrated_loudness(y, cfg.sample_rate)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    gain_db, guard_db = 0.0, 0.0
    if lufs is None:
        info["flags"].append("loudness_unmeasured")
    elif not math.isfinite(lufs):
        info["reason"] = "silent"
    else:
        gain_db, guard_db = loudness_gain(lufs, peak, cfg)
        y = y * (10.0 ** (gain_db / 20.0))
    if guard_db > 0:
        info["flags"].append("peak_limited")
    out = y.astype(np.float32)
    info.update({"trim": [int(span[0]), int(span[1])], "n_samples": int(len(out)),
                 "duration": len(out) / cfg.sample_rate,
                 "lufs_in": None if lufs is None or not math.isfinite(lufs) else float(lufs),
                 "gain_db": float(gain_db), "peak_guard_db": float(guard_db), "snr_db": wada_snr(out)})
    return out, info


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """soxr VHQ resampling (identity when the rates are equal)."""
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    import soxr

    return soxr.resample(np.asarray(x, dtype=np.float32), sr_in, sr_out, quality="VHQ").astype(np.float32)
