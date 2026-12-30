"""Fakes for the eval.metrics54 tests: stand-ins for UTMOSv2, ECAPA and the WORLD / SPTK backend.

They live in the package (not under tests/) because spawned DataLoader / pool workers must be able to import them
by name (`eval.metrics54_testing:fake_item`, `eval.metrics54_testing:fake_world_backend`). Every value is a
deterministic function of the audio and the seed, so tests know exactly what each unit "measured". Nothing here
touches a model, the network or a GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np

RAISE_LEN = 7777            # FakeWorldBackend raises ValueError on a signal of exactly this many samples
FAKE_FFT = 1024


# --------------------------------------------------------------------------------------------- UTMOS

def fake_cfg() -> Any:
    return SimpleNamespace(fake=True)


def fake_item(cfg: Any, wave: np.ndarray, seed: int,
              remove_silent_section: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x1, x2, d) carrying the seed, the length and the energy of the clip (no randomness at all); with
    `remove_silent_section` the samples with |x| < 0.1 are dropped first (a stand-in for the upstream heuristic)."""
    w = np.asarray(wave, dtype=np.float64)
    if remove_silent_section:
        w = w[np.abs(w) >= 0.1] if np.any(np.abs(w) >= 0.1) else w
    x1 = np.array([float(seed), float(len(w)), float(np.sum(w * w))], dtype=np.float64)
    return x1, np.zeros(2, dtype=np.float32), np.zeros(10, dtype=np.float32)


def fake_mos(fold: int, x1: Any) -> float:
    seed, n, energy = (float(v) for v in list(x1)[:3])
    return 1.0 + 2.0 * ((seed % 10007.0) / 10007.0) + 0.1 * int(fold) + (n % 101.0) / 1000.0 + min(energy, 1.0) / 10.0


class FakeUtmosScorer:
    """Records fold loads and forwards; `fail_after` raises RuntimeError("killed") at that forward call."""

    def __init__(self, folds: Sequence[int] = (0, 1, 2, 3, 4), device: str = "cpu", fail_after: int | None = None):
        self.folds = tuple(int(f) for f in folds)
        self.device_type = str(device or "cpu").split(":")[0]
        self.fail_after = fail_after
        self.loaded: list[int] = []
        self.forwards = 0
        self.current_fold: int | None = None
        self.closed = False

    def identity(self) -> dict[str, Any]:
        return {"utmosv2_commit": "fake", "weights_revision": "fake",
                "fold_sha256": {str(f): f"{f:064d}" for f in self.folds}, "device_type": self.device_type,
                "effective_precision": "fp32"}

    def info(self) -> dict[str, Any]:
        return {"fake": True, "parameters": 1, "fold_load_s": {}}

    def load_fold(self, fold: int) -> None:
        if fold != self.current_fold:
            self.loaded.append(int(fold))
            self.current_fold = int(fold)

    def forward(self, x1: Any, x2: Any, d: Any) -> float:
        if self.fail_after is not None and self.forwards >= self.fail_after:
            raise RuntimeError("killed")
        self.forwards += 1
        return fake_mos(self.current_fold or 0, x1)

    def upstream_predict(self, wave: np.ndarray, seed: int, remove_silent_section: bool = False) -> float:
        # like upstream predict() at cc2700db, the flag has no effect (it is restored before the items are read)
        x1, x2, d = fake_item(None, wave, seed)
        return fake_mos(self.current_fold or 0, x1)

    def silent_removed_share(self, wave: np.ndarray) -> float:
        w = np.asarray(wave)
        return float(np.mean(w < 0.1)) if len(w) else 0.0

    def close(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------------------------- ECAPA

def fake_embed(wave: np.ndarray) -> np.ndarray:
    """A 6-dimensional "embedding" from simple signal statistics (deterministic, non-zero)."""
    w = np.asarray(wave, dtype=np.float64)
    n = max(1, len(w))
    half = max(1, n // 2)
    return np.array([np.sqrt(np.mean(w * w)) + 1e-3, np.mean(np.abs(np.diff(w))) + 1e-3 if n > 1 else 1e-3,
                     n / 16000.0, 10.0 * np.mean(w[:half] ** 2) + 1e-3, 10.0 * np.mean(w[half:] ** 2) + 1e-3, 1.0])


class FakeEcapa:
    def __init__(self, device: str = "cpu"):
        self.device_type = str(device or "cpu").split(":")[0]
        self.calls = 0
        self.closed = False

    def identity(self) -> dict[str, Any]:
        return {"repo": "fake/ecapa", "revision": "0" * 40, "embedding_model_sha256": "e" * 64,
                "hyperparams_sha256": "h" * 64, "device_type": self.device_type, "effective_precision": "fp32"}

    def info(self) -> dict[str, Any]:
        return {"fake": True, "parameters": 6}

    def embed(self, wave: np.ndarray) -> np.ndarray:
        self.calls += 1
        return fake_embed(wave)

    def close(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------------------------- WORLD

def _frames(x: np.ndarray, hop: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(x) // hop + 1
    pad = np.concatenate([x, np.zeros(n * hop - len(x) + hop)])
    fr = pad[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(fr * fr, axis=1))
    zcr = np.mean(np.abs(np.diff(np.signbit(fr).astype(np.int8), axis=1)), axis=1)
    return rms, zcr


def _fake_harvest(x: np.ndarray, fs: int, f0_floor: float = 71.0, f0_ceil: float = 800.0,
                  frame_period: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    if len(x) == RAISE_LEN:
        raise ValueError("fake backend failure with some text that must not reach a row")
    hop = int(round(fs * frame_period / 1000.0))
    rms, zcr = _frames(np.asarray(x, dtype=np.float64), hop)
    f0 = np.where(rms > 100.0, np.clip(zcr * fs / 2.0, f0_floor, f0_ceil), 0.0)
    return f0, np.arange(len(f0)) * frame_period / 1000.0


def _fake_cheaptrick(x: np.ndarray, f0: np.ndarray, t: np.ndarray, fs: int, fft_size: int = FAKE_FFT,
                     **_: Any) -> np.ndarray:
    hop = int(round(fs * (t[1] - t[0]))) if len(t) > 1 else 80
    rms, zcr = _frames(np.asarray(x, dtype=np.float64), hop)
    rms, zcr = rms[: len(f0)], zcr[: len(f0)]
    j = np.arange(fft_size // 2 + 1)[None, :]
    return (rms[:, None] ** 2 + 1.0) * (1.0 + zcr[:, None] * j / (fft_size // 2))


def _fake_sp2mc(sp: np.ndarray, order: int, alpha: float) -> np.ndarray:
    L = np.log(np.asarray(sp, dtype=np.float64))
    step = max(1, (L.shape[1] - 1) // order)
    mc = np.empty((L.shape[0], order + 1))
    mc[:, 0] = L[:, 0]
    for k in range(1, order + 1):
        mc[:, k] = 10.0 * (L[:, min(k * step, L.shape[1] - 1)] - L[:, 0])
    return mc


def fake_world_backend() -> Any:
    from eval.metrics54_world import Backend

    return Backend(harvest=_fake_harvest, cheaptrick=_fake_cheaptrick, sp2mc=_fake_sp2mc,
                   versions=lambda: {"fake_world": "1"}, fft_size_for=lambda fs, floor: FAKE_FFT)


# --------------------------------------------------------------------------------------------- factories

def fake_factories(made: dict[str, list[Any]] | None = None, *, utmos: dict[str, Any] | None = None,
                   ecapa: dict[str, Any] | None = None) -> dict[str, Any]:
    """FACTORIES for eval.metrics54.run with the fakes; every created object is appended to `made[unit]`."""
    made = made if made is not None else {}

    def make_utmos(device: str | None = None, folds: Sequence[int] = (0, 1, 2, 3, 4), verify: bool = True):
        s = FakeUtmosScorer(folds, device or "cpu", **(utmos or {}))
        made.setdefault("utmos", []).append(s)
        return s

    def make_ecapa(device: str | None = None, verify: bool = True):
        e = FakeEcapa(device or "cpu", **(ecapa or {}))
        made.setdefault("ecapa", []).append(e)
        return e

    return {"utmos": make_utmos, "ecapa": make_ecapa, "world_backend": "eval.metrics54_testing:fake_world_backend",
            "utmos_item": "eval.metrics54_testing:fake_item", "utmos_cfg": "eval.metrics54_testing:fake_cfg"}
