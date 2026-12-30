"""eval.metrics54_world: exact DTW, the MCD / log-F0 / V/UV formulas, flags, and the pool task with a fake backend.

The pure-numpy parts are checked against brute force and hand-made inputs; the real pyworld / pysptk paths run only
where those libraries are installed (envs/metrics on the cluster).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import metrics54_world as W  # noqa: E402
from eval.metrics54_testing import RAISE_LEN, fake_world_backend  # noqa: E402

FAKE = "eval.metrics54_testing:fake_world_backend"


def brute_dtw(c: np.ndarray) -> float:
    n, m = c.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = c[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return float(D[n, m])


def test_dtw_matches_brute_force_and_gives_a_valid_path():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, m = int(rng.integers(1, 13)), int(rng.integers(1, 13))
        X, Y = rng.standard_normal((n, 3)), rng.standard_normal((m, 3))
        c = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
        cost, path = W.dtw(X, Y)
        assert cost == pytest.approx(brute_dtw(c), abs=1e-9)
        assert tuple(path[0]) == (0, 0) and tuple(path[-1]) == (n - 1, m - 1)
        steps = np.diff(path, axis=0)
        assert np.all((steps >= 0) & (steps <= 1)) and np.all(steps.sum(axis=1) >= 1)
        assert W.path_cost(X, Y, path).sum() == pytest.approx(cost, abs=1e-9)


def test_dtw_uint8_steps_equal_the_full_matrix_backtrack_also_with_ties():
    rng = np.random.default_rng(2)
    for trial in range(600):
        n, m = int(rng.integers(1, 15)), int(rng.integers(1, 15))
        if trial % 2:                              # small integer features: many exactly tied predecessors
            X, Y = rng.integers(0, 2, (n, 2)).astype(float), rng.integers(0, 2, (m, 2)).astype(float)
        else:
            X, Y = rng.standard_normal((n, 3)), rng.standard_normal((m, 3))
        D = W.dtw_cost_matrix_rows(X, Y)
        cost, path = W.dtw(X, Y)
        assert cost == D[-1, -1] and np.array_equal(path, W.backtrack(D))
    assert W.MAX_DTW_CELLS >= (200 * 30 + 1) ** 2      # a 30 s clip has 6001 frames at 5 ms


def test_dtw_identity_repetition_and_edges():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((7, 4))
    cost, path = W.dtw(X, X)
    assert cost == 0.0 and np.array_equal(path, np.stack([np.arange(7)] * 2, axis=1))
    cost2, path2 = W.dtw(X, np.repeat(X, 2, axis=0))
    assert cost2 == 0.0 and len(path2) == 14
    one = X[:1]
    c1, p1 = W.dtw(one, X)
    assert len(p1) == 7 and c1 == pytest.approx(np.linalg.norm(X - one, axis=1).sum())
    c2, p2 = W.dtw(X, one)
    assert len(p2) == 7 and c2 == pytest.approx(c1)
    c3, p3 = W.dtw(one, one)
    assert c3 == 0.0 and p3.tolist() == [[0, 0]]
    with pytest.raises(ValueError):
        W.dtw(np.zeros((0, 4)), X)


def _onehot_mcep(n: int, c0: float = 0.0) -> np.ndarray:
    mc = np.zeros((n, 25))
    mc[np.arange(n), 1 + np.arange(n) % 24] = 10.0
    mc[:, 0] = c0
    return mc


def test_mcd_constant_and_c0_excluded():
    assert W.MCD_CONST == pytest.approx(6.141851463713754, abs=1e-12)
    assert W.CENTS == pytest.approx(1731.2340490667560, abs=1e-9)
    n = 12
    mc_s = _onehot_mcep(n, c0=3.0)
    delta = np.ones(24) / math.sqrt(24.0)
    mc_g = mc_s.copy()
    mc_g[:, 1:] += delta
    f0 = np.full(n, 120.0)
    r = W.compare(f0, mc_s, f0, mc_g)
    assert r["mcd_db"] == pytest.approx(W.MCD_CONST, abs=1e-9)
    assert r["n_path"] == n and r["flags"] == [] and r["sum_dist"] == pytest.approx(n)
    mc_g2 = mc_g.copy()
    mc_g2[:, 0] = -50.0 + np.arange(n)            # any gain term: MCD is unchanged
    assert W.compare(f0, mc_s, f0, mc_g2)["mcd_db"] == pytest.approx(r["mcd_db"], abs=1e-12)


def test_logf0_rmse_vuv_and_no_voiced_overlap():
    n = 10
    mc = _onehot_mcep(n)
    f0_g = np.linspace(100.0, 200.0, n)
    r = W.compare(2.0 * f0_g, mc, f0_g, mc)
    assert r["logf0_rmse"] == pytest.approx(math.log(2.0), abs=1e-12)
    assert r["logf0_rmse_cents"] == pytest.approx(1200.0, abs=1e-9)
    assert r["vuv_error"] == 0.0 and r["n_both_voiced"] == n and r["mcd_db"] == 0.0
    f0_s = f0_g.copy()
    f0_s[[0, 3, 4]] = 0.0                          # 3 unvoiced on the synthetic side
    f0_g2 = f0_g.copy()
    f0_g2[9] = 0.0                                 # 1 unvoiced on the ground-truth side
    r2 = W.compare(f0_s, mc, f0_g2, mc)
    assert r2["vuv_error"] == pytest.approx(4 / n) and r2["n_vuv_mismatch"] == 4
    assert r2["n_both_voiced"] == 6 and r2["n_voiced"] == [7, 9] and r2["logf0_rmse"] == pytest.approx(0.0)
    r3 = W.compare(np.zeros(n), mc, f0_g, mc)
    assert r3["logf0_rmse"] is None and r3["logf0_rmse_cents"] is None
    assert r3["flags"] == ["no_voiced_overlap"] and r3["vuv_error"] == 1.0 and r3["mcd_db"] == 0.0


def test_cell_cap_gives_null_values_and_flag():
    mc = _onehot_mcep(6)
    f0 = np.full(6, 100.0)
    r = W.compare(f0, mc, f0, mc, max_cells=35)
    assert r["flags"] == ["too_long_for_dtw"] and r["mcd_db"] is None and r["n_path"] is None
    assert r["n_frames"] == [6, 6]
    assert W.compare(f0, mc, f0, mc, max_cells=36)["mcd_db"] == 0.0


def _wav(path: Path, x: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x.astype(np.float32), 16000, subtype="PCM_16")
    return path


def _saw(n: int, f: float = 200.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(n) / 16000.0
    return amp * (2.0 * ((f * t) % 1.0) - 1.0)


def test_pair_task_row_schema_and_backend_errors_without_text(tmp_path):
    s = W.WorldSettings()
    settings = W.unit_settings(s)
    a = _wav(tmp_path / "a.wav", _saw(8000))
    b = _wav(tmp_path / "b.wav", _saw(9600, 210.0))
    r = W.pair_task(("u1", str(a), str(b), None, settings, FAKE, W.MAX_DTW_CELLS))
    assert set(r) == set(W.VALUE_FIELDS + W.COUNT_FIELDS) | {"flags"}
    assert r["flags"] == [] and r["mcd_db"] is not None and r["n_frames"][0] < r["n_frames"][1]
    assert r == W.pair_task(("u1", str(a), str(b), None, settings, FAKE, W.MAX_DTW_CELLS))   # deterministic
    bad = _wav(tmp_path / "bad.wav", _saw(RAISE_LEN))
    e = W.pair_task(("u2", str(bad), str(b), None, settings, FAKE, W.MAX_DTW_CELLS))
    assert e["flags"] == ["world_error=ValueError"] and e["mcd_db"] is None
    assert "must not reach" not in json.dumps(e)
    gone = W.pair_task(("u3", str(tmp_path / "nope.wav"), str(b), None, settings, FAKE, W.MAX_DTW_CELLS))
    assert gone["flags"] == ["audio_changed=missing"]


def test_world_features_checks_shapes_and_fft_size():
    be = fake_world_backend()
    f0, mc = W.world_features(_saw(4000), W.WorldSettings(), be)
    assert mc.shape == (f0.shape[0], 25) and mc.dtype == np.float64
    with pytest.raises(ValueError, match="fft size"):
        W.world_features(_saw(4000), W.WorldSettings(fft_size=2048), be)
    assert W.WorldSettings.from_dict(W.unit_settings()) == W.WorldSettings()


def test_harvest_on_a_sawtooth_and_silence():
    pyworld = pytest.importorskip("pyworld")
    x = _saw(16000) * 32768.0
    f0, _ = pyworld.harvest(x.astype(np.float64), 16000, f0_floor=71.0, f0_ceil=800.0, frame_period=5.0)
    assert np.median(f0[f0 > 0]) == pytest.approx(200.0, rel=0.01)
    f0z, _ = pyworld.harvest(np.zeros(8000), 16000, f0_floor=71.0, f0_ceil=800.0, frame_period=5.0)
    assert not np.any(f0z > 0)
    assert pyworld.get_cheaptrick_fft_size(16000, 71.0) == 1024


def test_real_backend_self_zero_gain_invariance_and_flat_spectrum():
    pytest.importorskip("pyworld")
    pysptk = pytest.importorskip("pysptk")
    be = W.default_backend()
    s = W.WorldSettings()
    rng = np.random.default_rng(0)
    x = (_saw(16000, 180.0) + 0.01 * rng.standard_normal(16000)).astype(np.float32)
    assert W.compare_waves(x, x, s, be)["mcd_db"] == pytest.approx(0.0, abs=1e-9)
    assert W.compare_waves((0.5 * x).astype(np.float32), x, s, be)["mcd_db"] < 0.05
    mc = pysptk.sp2mc(np.ones((3, 513)), order=24, alpha=0.42)
    assert np.max(np.abs(mc[:, 1:])) < 1e-8
