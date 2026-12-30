"""Audio chain of the data pipeline (CONTRACTS 3.2 steps 3 and 9) on synthetic signals."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prep import audio as A  # noqa: E402

SR = 16000


def speechlike(seconds: float, seed: int = 0, level: float = 0.3) -> np.ndarray:
    """Harmonic signal with a syllable-rate envelope (Laplacian-ish amplitude distribution, like speech)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = sum((0.6 / k) * np.sin(k * phase + rng.uniform(0, 2 * np.pi)) for k in range(1, 12))
    env = np.clip(np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 6.28)), 0, None) ** 2
    x = x * env
    return (level * x / np.max(np.abs(x))).astype(np.float32)


def test_trim_keeps_100ms_margins():
    lead, body, tail = 0.5, 1.2, 0.7
    rng = np.random.default_rng(1)
    x = np.concatenate([np.zeros(int(lead * SR)), 0.2 * rng.standard_normal(int(body * SR)), np.zeros(int(tail * SR))])
    x = (x + 1e-5 * rng.standard_normal(len(x))).astype(np.float32)      # -100 dB floor
    start, end = A.trim_span(x)
    # Speech runs from 0.5 s to 1.7 s. The first/last active 25 ms frame overlaps the onset/offset, so the kept
    # margin is at least 100 ms and at most 100 ms + one frame.
    lead_margin = lead - start / SR
    tail_margin = end / SR - (lead + body)
    assert 0.1 - 1e-9 <= lead_margin <= 0.1 + 0.025 + 1e-9
    assert 0.1 - 1e-9 <= tail_margin <= 0.1 + 0.025 + 1e-9


def test_trim_clamps_and_detects_silence():
    x = speechlike(1.0)
    start, end = A.trim_span(x)
    assert start == 0 and end <= len(x)
    assert A.trim_span(np.zeros(SR, dtype=np.float32)) is None
    _, info = A.process_segment(np.zeros(SR, dtype=np.float32))
    assert info["reason"] == "silent"


def test_floor_ignores_very_quiet_noise():
    x = np.concatenate([1e-4 * np.ones(SR), speechlike(1.0), 1e-4 * np.ones(SR)]).astype(np.float32)
    start, end = A.trim_span(x)
    assert start >= int(0.85 * SR) and end <= int(2.15 * SR)


def test_loudness_target_after_pcm16_roundtrip(tmp_path):
    x = speechlike(3.0, level=0.05)
    y, info = A.process_segment(x)
    assert info["peak_guard_db"] == 0.0
    path = tmp_path / "out.wav"
    A.write_wav(path, y, SR)
    z, sr = sf.read(path, dtype="float32")
    assert sr == SR and sf.info(str(path)).subtype == "PCM_16"
    assert abs(A.integrated_loudness(z, SR) - (-23.0)) <= 0.5
    assert abs(info["lufs_in"] + info["gain_db"] - (-23.0)) < 1e-6


def test_peak_guard_limits_to_minus_1_dbfs():
    # A very peaky signal: quiet speech with sparse loud clicks needs > 22 dB of gain but its peak forbids it.
    x = speechlike(3.0, level=0.01)
    x[::4000] = 0.9
    y, info = A.process_segment(x, A.AudioConfig(trim_rel_db=80, trim_floor_db=-90))
    assert info["peak_guard_db"] > 0
    assert "peak_limited" in info["flags"]
    peak_db = 20 * np.log10(np.max(np.abs(y)))
    assert abs(peak_db - (-1.0)) < 1e-3
    assert info["gain_db"] == pytest.approx(-1.0 - 20 * np.log10(0.9), abs=1e-6)


def test_clipping_detection():
    x = speechlike(2.0, level=0.5)
    assert A.clip_fraction(x) == 0.0
    x2 = np.clip(x * 4, -1.0, 1.0)
    frac = A.clip_fraction(x2)
    assert frac > 0.001
    assert frac == pytest.approx(np.mean(np.abs(x2) >= 0.999))
    _, info = A.process_segment(x2)
    assert info["clip_frac"] == pytest.approx(frac)


def test_wada_snr_decreases_with_noise():
    s = speechlike(4.0, level=0.3)
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(len(s)).astype(np.float32)
    values = []
    for snr in (40, 25, 15, 5):
        gain = np.sqrt(np.mean(s ** 2) / (10 ** (snr / 10)))
        values.append(A.wada_snr(s + gain * noise))
    assert all(a > b for a, b in zip(values, values[1:])), values
    assert values[0] > 20 and values[-1] < 15


def test_wada_snr_edge_cases():
    assert A.wada_snr(np.zeros(100)) is None
    assert A.wada_snr(np.zeros(0)) is None
    assert -20.0 <= A.wada_snr(np.random.default_rng(0).standard_normal(16000)) <= 100.0


@pytest.mark.parametrize("n", [16000, 16001, 12345, 1])
@pytest.mark.parametrize("sr_out", [22050, 24000])
def test_resample_lengths(n, sr_out):
    x = speechlike(n / SR + 0.001)[:n]
    y = A.resample(x, SR, sr_out)
    assert abs(len(y) - n * sr_out / SR) <= 1.0
    assert y.dtype == np.float32


def test_resample_preserves_a_tone():
    t = np.arange(SR) / SR
    x = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    y = A.resample(x, SR, 22050)
    ty = np.arange(len(y)) / 22050
    ref = 0.5 * np.sin(2 * np.pi * 1000 * ty)
    mid = slice(2000, len(y) - 2000)
    assert np.max(np.abs(y[mid] - ref[mid])) < 1e-3


def test_pcm16_clipping_count_and_format(tmp_path):
    x = np.array([0.0, 0.5, -1.0, 1.2, -1.5], dtype=np.float32)
    pcm, clipped = A.to_pcm16(x)
    assert clipped == 2 and pcm.dtype == np.int16 and pcm[2] == -32768
    p = tmp_path / "x.wav"
    assert A.write_wav(p, x, 22050) == 2
    info = sf.info(str(p))
    assert (info.samplerate, info.channels, info.subtype) == (22050, 1, "PCM_16")


def test_read_audio_checks_format(tmp_path):
    p = tmp_path / "st.wav"
    sf.write(str(p), np.zeros((800, 2), dtype=np.int16), SR, subtype="PCM_16")
    with pytest.raises(A.AudioFormatError, match="channels_2"):
        A.read_audio(p)
    q = tmp_path / "r.wav"
    sf.write(str(q), np.zeros(800, dtype=np.int16), 22050, subtype="PCM_16")
    with pytest.raises(A.AudioFormatError, match="sample_rate_22050"):
        A.read_audio(q)
    r = tmp_path / "ok.wav"
    sf.write(str(r), (np.arange(1000) % 50).astype(np.int16), SR, subtype="PCM_16")
    assert len(A.read_audio(r, start=100, stop=300)) == 200


def test_loudness_unmeasured_for_very_short():
    y, info = A.process_segment(speechlike(0.3), trim=False)
    assert "loudness_unmeasured" in info["flags"] and info["gain_db"] == 0.0
