"""recipes/trackc/levels.py: loudness of a synthetic sine against pyloudnorm directly, the short-clip rule, peaks /
clipping / RMS, the --refs id selection, and a numbers-only JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.trackc import levels as L  # noqa: E402
from recipes.trackc import run as R  # noqa: E402

pyln = pytest.importorskip("pyloudnorm")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("HF_HUB_DISABLE_TELEMETRY", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)


def _sine(seconds: float, amp: float, sr: int = 16000, f: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_levels_match_pyloudnorm_and_count_short_and_clipped_files(tmp_path, capsys):
    d = tmp_path / "w"
    d.mkdir()
    sf.write(str(d / "a.wav"), _sine(2.0, 0.1), 16000, subtype="PCM_16")
    sf.write(str(d / "b.wav"), _sine(2.0, 0.3), 16000, subtype="PCM_16")
    sf.write(str(d / "short.wav"), _sine(0.3, 0.1), 16000, subtype="PCM_16")
    sf.write(str(d / "hot.wav"), np.clip(_sine(1.0, 2.0), -1, 1), 16000, subtype="PCM_16")
    (d / "x.tmp123.wav").write_bytes(b"partial")
    res = L.levels(d)
    a, _ = sf.read(str(d / "a.wav"), dtype="float64")
    b, _ = sf.read(str(d / "b.wav"), dtype="float64")
    h, _ = sf.read(str(d / "hot.wav"), dtype="float64")
    m = pyln.Meter(16000)
    direct = sorted(m.integrated_loudness(x) for x in (a, b, h))
    assert res["n"] == 4 and res["n_loudness"] == 3 and res["n_loudness_skipped"] == 1
    assert res["lufs_median"] == pytest.approx(direct[1], abs=0.5)
    assert res["n_files_clipped"] == 1 and res["peak_dbfs_max"] == pytest.approx(0.0, abs=0.01)
    assert res["sample_rates"] == {"16000": 4}
    refs = tmp_path / "refs.jsonl"
    refs.write_text("".join(json.dumps({"id": i, "text_norm": "salom dunyo."}) + "\n" for i in ("a", "b", "gone")),
                    encoding="utf-8")
    rc = R.main(["levels", "--wavs", str(d), "--refs", str(refs), "--write", str(tmp_path / "lv.json")])
    assert rc == 0
    rec = json.loads((tmp_path / "lv.json").read_text(encoding="utf-8"))
    assert rec["n_expected"] == 3 and rec["n"] == 2 and rec["n_missing"] == 1
    text = (tmp_path / "lv.json").read_text(encoding="utf-8") + capsys.readouterr().out
    assert "salom" not in text and "dunyo" not in text
    for k, v in rec.items():
        assert v is None or isinstance(v, (int, float, dict, str)), k
        if isinstance(v, str):
            assert k in ("kind", "wavs", "refs", "clip_rule", "computed_at"), k
