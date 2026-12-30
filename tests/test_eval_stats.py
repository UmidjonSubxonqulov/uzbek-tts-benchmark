"""eval/stats.py is the ASR project's module byte for byte (PREREG 5.2); eval.decision implements PREREG 5.3 on it.

The data are synthetic per-sentence error counts; no model output is involved.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import decision as D  # noqa: E402
from eval import stats as S  # noqa: E402

ASR_STATS = Path(os.environ.get("UZTTS_ASR_ROOT") or ROOT / "_no_asr_root") / "src" / "eval" / "stats.py"
SOURCE_SHA = "30303a20eac30d1b4325fffdfaa70de40b9a6a73168c4809eb950e82d9c3a5de"
END = b"# --- end of provenance header ---\n"
B = 2000


def test_stats_is_the_unchanged_asr_module():
    data = (ROOT / "eval" / "stats.py").read_bytes()
    head, sep, body = data.partition(END)
    assert sep and all(line.startswith(b"#") for line in head.splitlines())
    assert SOURCE_SHA.encode() in head
    assert hashlib.sha256(body).hexdigest() == SOURCE_SHA
    if ASR_STATS.is_file():
        assert body == ASR_STATS.read_bytes()
    assert S.BASE_SEED == 20261124


def _world(n=600, seeds=(1, 2, 3), effects=None, base=0.06, judge_bias=None, seed=0):
    """Per-sentence char errors for judges x systems x seeds with given system effects (absolute CER shifts)."""
    gen = np.random.default_rng(seed)
    ref = gen.integers(20, 120, size=n)
    difficulty = gen.gamma(2.0, 0.5, size=n)                     # shared across systems: makes pairing matter
    effects = effects or {"B": 0.0, "C": 0.0}
    judge_bias = judge_bias or {"gigaam": 0.0, "navai": 0.01, "core_char": -0.01}
    counts = {}
    for j, jb in judge_bias.items():
        for s, eff in effects.items():
            e = eff[j] if isinstance(eff, dict) else eff
            for k in seeds:
                p = np.clip((base + jb + e + gen.normal(0, 0.002)) * difficulty, 0, 1)
                counts[(j, s, k)] = gen.binomial(ref, p)
    return counts, ref


def test_macro_of_judge_columns_equals_the_pooled_macro():
    counts, ref = _world()
    cols = D._cols_for(D.JUDGES, ("B",), (1,))
    R, point = D.resample(counts, ref, cols, 50, "k")
    mR, mp = D._macro(R, point, cols, D.JUDGES, [("B", 1)])
    pooled = sum(int(counts[c].sum()) for c in cols) / (len(D.JUDGES) * int(ref.sum()))
    assert mp[0] == pytest.approx(pooled, rel=1e-12)


def test_clear_effect_is_directional_with_all_judges_agreeing():
    counts, ref = _world(effects={"B": 0.0, "C": -0.02})
    r = D.contrast(counts, ref, a="C", b="B", B=B, key="test|clear")
    assert r["verdict"] == "a lower" and r["superiority"]["holds"]
    assert r["ci95"][1] < 0 and r["superiority"]["judges_agreeing"] == 3
    assert r["delta"] == pytest.approx(r["cer_a"] - r["cer_b"])
    assert r["relative_change"] < 0
    assert set(r["per_judge"]) == set(D.JUDGES) and set(r["per_seed"]) == {"1", "2", "3"}
    assert all(v["sign"] == -1 for v in r["per_judge"].values())


def test_no_effect_with_many_sentences_is_equivalent():
    counts, ref = _world(n=3000, effects={"B": 0.0, "C": 0.0}, seed=1)
    r = D.contrast(counts, ref, a="C", b="B", B=B, key="test|null")
    assert r["equivalence"]["holds"] and -0.005 <= r["ci90"][0] and r["ci90"][1] <= 0.005
    assert r["verdict"] in ("equivalent", "a lower", "a higher")
    if r["verdict"] != "equivalent":
        assert r["also_equivalent"]


def test_two_of_three_rule_blocks_a_direction_carried_by_one_judge():
    effects = {"B": 0.0, "C": {"gigaam": -0.09, "navai": 0.004, "core_char": 0.004}}
    counts, ref = _world(n=1500, effects=effects, seed=2)
    r = D.contrast(counts, ref, a="C", b="B", B=B, key="test|one-judge")
    assert r["superiority"]["ci95_excludes_0"] and r["superiority"]["direction"] == -1
    assert r["superiority"]["judges_agreeing"] == 1 and not r["superiority"]["holds"]
    assert r["verdict"] == "undetermined"


def test_contrast_is_reproducible_and_keyed():
    counts, ref = _world(effects={"B": 0.0, "C": 0.005})
    a = D.contrast(counts, ref, a="C", b="B", B=500, key="same")
    b = D.contrast(counts, ref, a="C", b="B", B=500, key="same")
    c = D.contrast(counts, ref, a="C", b="B", B=500, key="other")
    assert a["ci95"] == b["ci95"] and a["ci95"] != c["ci95"] and a["delta"] == c["delta"]


def test_contrast_matches_a_direct_use_of_stats():
    counts, ref = _world()
    key = "rq3|tts_eval|cer|two_level"
    r = D.contrast(counts, ref, a="C", b="B", B=B, key=key)
    cols = [(j, v, s) for j in D.JUDGES for v in ("C", "B") for s in (1, 2, 3)]
    errors = np.stack([counts[c] for c in cols], axis=1)
    R = S.resample_rates(errors, ref, B, S.rng_for(key))
    idx = {c: i for i, c in enumerate(cols)}
    macro = np.stack([R[:, [idx[(j, v, s)] for j in D.JUDGES]].mean(1) for v in ("C", "B") for s in (1, 2, 3)], 1)
    samples = S.two_level_contrast(macro, [0, 1, 2], [3, 4, 5], S.rng_for(f"{key}|C-B"))
    pts = S.point_rates(errors, ref)
    mp = np.array([pts[[idx[(j, v, s)] for j in D.JUDGES]].mean() for v in ("C", "B") for s in (1, 2, 3)])
    s95 = S.summarize(samples, float(np.mean(mp[:3] - mp[3:])), alpha=0.05)
    assert r["ci95"] == [s95["ci_low"], s95["ci_high"]] and r["p_two"] == s95["p_two"]
    assert r["delta"] == pytest.approx(s95["diff"], abs=1e-15)


def test_interaction_finds_a_contrast_that_exists_only_at_2h():
    counts2, ref = _world(n=800, effects={"B2h": 0.0, "C2h": -0.02, "Bfull": 0.0, "Cfull": 0.0}, seed=4)
    r = D.interaction(counts2, ref, a1="C2h", b1="B2h", a2="Cfull", b2="Bfull", B=B, key="test|h4")
    assert r["delta_1"] < -0.01 and abs(r["delta_2"]) < 0.01
    assert r["ci95_excludes_0"] and r["delta"] == pytest.approx(r["delta_1"] - r["delta_2"])


def test_holm_family():
    fam = {"x": {"p_two": 0.01}, "y": {"p_two": 0.04}, "z": {"p_two": 0.5}}
    out = D.holm_family(fam)
    assert out["x"]["p_holm"] == pytest.approx(0.03) and out["x"]["significant_holm"]
    assert out["y"]["p_holm"] == pytest.approx(0.08) and not out["y"]["significant_holm"]
    assert out["z"]["p_holm"] == pytest.approx(0.5)


def test_missing_columns_are_refused():
    counts, ref = _world()
    del counts[("navai", "C", 2)]
    with pytest.raises(KeyError):
        D.contrast(counts, ref, a="C", b="B", B=100, key="k")


def test_corpus_cer_table():
    counts, ref = _world()
    t = D.corpus_cer_table(counts, ref)
    c = ("gigaam", "B", 1)
    assert t[c] == pytest.approx(counts[c].sum() / ref.sum())



# --------------------------------------------------------------------------------------------- load_counts

def _score_dirs(tmp_path):
    """Two systems x two seeds scored with fake judges through eval.score (our own sentences)."""
    import soundfile as sf

    from eval import judges as J
    from eval import score as SC

    refs = [("a1", "salom dunyo."), ("a2", "kitob o'qidim."), ("a3", "ota-ona keldi.")]
    heard = {"B": ["salom dunya", "kitob o'qidim", "ota ona keld"], "C": ["salom dunyo", "kitob oqidim", "ota ona"]}

    class Fake(J.Judge):
        def __init__(self, name, texts):
            super().__init__("cpu", 1, "fake", {"model_sha256": name * 3})
            self.name, self.texts = name, texts

        def transcribe_waves(self, waves, batch=None):
            return [self.texts[len(w) // 1000 - 8] for w in waves]

    dirs = {}
    for system in ("B", "C"):
        for seed in (1, 2):
            w = tmp_path / f"w_{system}{seed}"
            w.mkdir()
            for k, (uid, _) in enumerate(refs):
                sf.write(str(w / f"{uid}.wav"), np.full(8000 + 1000 * k, 0.05, dtype=np.float32), 16000,
                         subtype="PCM_16")
            out = tmp_path / f"s_{system}{seed}"
            SC.score(wavs=w, refs=refs, judges=list(D.JUDGES), out=out,
                     judge_factory=lambda name, s=system: Fake(name, heard[s]))
            dirs[(system, seed)] = out
    return dirs, refs


def test_load_counts_builds_comparable_columns(tmp_path):
    import json

    from eval.common import EvalError

    dirs, refs = _score_dirs(tmp_path)
    counts, ref, ids = D.load_counts(dirs)
    assert ids == ["a1", "a2", "a3"] and ref.tolist() == [len("salom dunyo"), len("kitob o'qidim"), len("ota ona keldi")]
    assert counts[("navai", "B", 1)].tolist() == [1, 0, 1] and counts[("gigaam", "C", 2)].tolist() == [0, 1, 6]
    assert len(counts) == 3 * 2 * 2
    r = D.contrast(counts, ref, a="C", b="B", seeds=(1, 2), B=200, key="t")
    assert r["delta"] == pytest.approx((7 - 2) / int(ref.sum()))
    sc, sref, _ = D.load_counts(dirs, form="strict", ids=["a3", "a1"])
    assert sref.tolist() == [len("ota ona keldi"), len("salom dunyo")]
    cfg_path = dirs[("C", 2)] / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["judges"]["navai"]["identity"]["effective_precision"] = "bf16"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(EvalError, match="navai"):
        D.load_counts(dirs)
    cfg["judges"]["navai"]["identity"]["effective_precision"] = "fake"
    cfg["scoring_files_sha256"] = {"eval/textnorm.py": "0" * 64}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(EvalError, match="scoring_files_sha256"):
        D.load_counts(dirs)
    with pytest.raises(EvalError, match="no row"):
        D.load_counts({("B", 1): dirs[("B", 1)]}, ids=["a1", "zz"])
