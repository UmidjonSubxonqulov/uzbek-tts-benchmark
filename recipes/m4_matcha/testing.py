"""Test support for tests/test_recipes_*.py (not used at training time).

- `FakeTokenize`: a stand-in for `frontend.tokenize` with the CONTRACTS 2.5 API (PAD id 0, WORD_SEP, PUNCT,
  SYL_SEP for C). The real module is developed in parallel; recipe tests must not depend on its state.
- `slaney_mel`: numpy port of `librosa.filters.mel` (librosa 0.11, ISC licence, Slaney scale and norm) so the mel
  tests run where librosa is not installed (the laptop venv has numpy 2.5, which numba/librosa do not support).
  Both mel implementations under test get the same filterbank, so the comparison checks everything else.
- `make_repo`: a temporary repo root with manifests and short synthetic 22050 Hz PCM16 wavs. The sentences are
  our own examples, not FeruzaSpeech text.
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

PAD = "<pad>"
WORD_SEP = "␣"
SYL_SEP = "·"
PUNCT = (",", ".", "?", "!", ":", ";", "—")
LETTERS = tuple("abdefghijklmnopqrstuvxyz") + ("o'", "g'", "sh", "ch", "ng", "'")
_DIGRAPHS = ("o'", "g'", "sh", "ch")

EXAMPLE_SENTENCES = (
    "salom dunyo.",
    "bugun havo juda yaxshi.",
    "kitob o'qish foydali.",
    "men maktabga boraman.",
    "qishda qor yog'adi.",
    "bolalar bog'da o'ynashdi.",
    "choy issiq, non yangi.",
    "shahar katta va chiroyli.",
    "ertaga yomg'ir yog'adimi?",
    "ota-ona farzandini sevadi.",
)


def _letters(word: str) -> list[str]:
    out, i = [], 0
    while i < len(word):
        two = word[i:i + 2]
        if two in _DIGRAPHS:
            out.append(two)
            i += 2
        elif two == "ng" and i == len(word) - 2:
            out.append("ng")
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


class FakeTokenize(types.ModuleType):
    PAD = PAD
    WORD_SEP = WORD_SEP
    SYL_SEP = SYL_SEP
    VARIANTS = ("A", "B", "C")

    def __init__(self) -> None:
        super().__init__("frontend.tokenize")

    @staticmethod
    def build_vocab(variant: str) -> list[str]:
        if variant not in ("A", "B", "C"):
            raise ValueError(variant)
        vocab = [PAD, WORD_SEP, *PUNCT, *LETTERS]
        if variant == "C":
            vocab.append(SYL_SEP)
        return vocab

    @staticmethod
    def tokens(text_norm: str, variant: str) -> list[str]:
        out: list[str] = []
        for w in text_norm.replace("-", " ").split():
            punct = None
            if w and w[-1] in PUNCT:
                punct, w = w[-1], w[:-1]
            if out:
                out.append(WORD_SEP)
            letters = _letters(w)
            if variant == "C":  # fake syllables of two letters
                with_syl: list[str] = []
                for i, t in enumerate(letters):
                    if i and i % 2 == 0:
                        with_syl.append(SYL_SEP)
                    with_syl.append(t)
                letters = with_syl
            out.extend(letters)
            if punct:
                out.append(punct)
        return out

    @staticmethod
    def encode(toks: list[str], vocab: list[str]) -> list[int]:
        index = {t: i for i, t in enumerate(vocab)}
        return [index[t] for t in toks]

    @staticmethod
    def decode(ids: list[int], vocab: list[str]) -> list[str]:
        return [vocab[i] for i in ids]


def install_fake_tokenize(monkeypatch) -> FakeTokenize:
    """Make `from frontend import tokenize` return the fake (both the sys.modules entry and the attribute)."""
    import frontend

    from recipes.m4_matcha import tokens

    fake = FakeTokenize()
    monkeypatch.setitem(sys.modules, "frontend.tokenize", fake)
    monkeypatch.setattr(frontend, "tokenize", fake, raising=False)
    tokens.clear_cache()
    monkeypatch.setattr(tokens, "_VOCABS", {})
    return fake


# --------------------------------------------------------------------------------------------- mel filterbank

def _hz_to_mel(frequencies):
    frequencies = np.asanyarray(frequencies, dtype=np.float64)
    f_min, f_sp = 0.0, 200.0 / 3
    mels = (frequencies - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    if frequencies.ndim:
        log_t = frequencies >= min_log_hz
        mels[log_t] = min_log_mel + np.log(frequencies[log_t] / min_log_hz) / logstep
    elif frequencies >= min_log_hz:
        mels = min_log_mel + np.log(frequencies / min_log_hz) / logstep
    return mels


def _mel_to_hz(mels):
    mels = np.asanyarray(mels, dtype=np.float64)
    f_min, f_sp = 0.0, 200.0 / 3
    freqs = f_min + f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    if mels.ndim:
        log_t = mels >= min_log_mel
        freqs[log_t] = min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
    elif mels >= min_log_mel:
        freqs = min_log_hz * np.exp(logstep * (mels - min_log_mel))
    return freqs


def slaney_mel(*, sr, n_fft, n_mels=128, fmin=0.0, fmax=None, htk=False, norm="slaney", dtype=np.float32):
    """Keyword-only like librosa >= 0.10 `filters.mel`; Slaney scale and Slaney area normalisation only."""
    if htk or norm != "slaney":
        raise NotImplementedError("only htk=False, norm='slaney'")
    if fmax is None:
        fmax = float(sr) / 2
    weights = np.zeros((int(n_mels), int(1 + n_fft // 2)), dtype=dtype)
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), int(n_mels) + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    for i in range(int(n_mels)):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2: int(n_mels) + 2] - mel_f[: int(n_mels)])
    weights *= enorm[:, np.newaxis]
    return weights


def mel_basis_fn():
    """librosa.filters.mel if importable, else the numpy port."""
    try:
        from librosa.filters import mel

        return mel
    except ImportError:
        return slaney_mel


# --------------------------------------------------------------------------------------------- fixtures

def write_wav(path: Path, seconds: float, sr: int = 22050, seed: int = 0, subtype: str = "PCM_16") -> None:
    import soundfile as sf

    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 120 + 40 * rng.random()
    y = 0.3 * np.sin(2 * math.pi * f0 * t) + 0.05 * rng.standard_normal(t.shape)
    y *= np.minimum(1.0, np.minimum(t, t[-1] - t + 1e-3) * 20)  # short fades
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y.astype(np.float32), sr, subtype=subtype)


def make_repo(root: Path, *, n_train: int = 8, n_val: int = 3, seconds: float = 1.2, absolute_audio: bool = False,
              extra_train: list[dict[str, Any]] | None = None) -> dict[str, Path]:
    """Manifests feruza_train / _10h / _2h (same items), feruza_val and usc_pretrain with synthetic wavs."""
    root = Path(root)
    man = root / "data" / "manifests"
    man.mkdir(parents=True, exist_ok=True)

    def rec(split: str, i: int) -> dict[str, Any]:
        rid = f"fz_{split}_{i:03d}-01_0"
        wav = root / "data" / "processed" / "feruza" / "wav22k" / f"{rid}.wav"
        dur = seconds + 0.1 * (i % 3)
        write_wav(wav, dur, seed=i + (100 if split == "dev" else 0))
        audio = wav.as_posix() if absolute_audio else wav.relative_to(root).as_posix()
        return {"id": rid, "audio": audio, "audio_22k": audio, "duration": round(dur, 3),
                "text_norm": EXAMPLE_SENTENCES[i % len(EXAMPLE_SENTENCES)], "speaker": "feruza", "split": split}

    train = [rec("train", i) for i in range(n_train)] + list(extra_train or [])
    val = [rec("dev", i) for i in range(n_val)]
    paths = {}
    for name, rows in (("feruza_train", train), ("feruza_train_10h", train), ("feruza_train_2h", train),
                       ("feruza_val", val), ("usc_pretrain", train)):
        p = man / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        paths[name] = p
    return paths
