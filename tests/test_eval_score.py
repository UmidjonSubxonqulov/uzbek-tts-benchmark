"""eval.score with fake judges: counts, summary, failures, resumability, refused reruns, the CLI.

A fake judge reads nothing but the length of each wave and answers from a table, so every test knows exactly what
each judge "heard". Sentences are our own.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import judges as J  # noqa: E402
from eval import score as SC  # noqa: E402
from eval.common import EvalError, JsonlAppender  # noqa: E402

REFS = [("u1", "salom, dunyo."), ("u2", "o'zbek tili go'zal."), ("u3", "ota-ona keldi."), ("u4", "beshta olma bor."),
        ("u5", "kitob o'qidim.")]
LEN = {uid: 8000 + 160 * k for k, (uid, _) in enumerate(REFS)}


class FakeJudge(J.Judge):
    def __init__(self, name: str, table: dict[int, str], batch: int = 1, fail_after: int | None = None):
        super().__init__("cpu", batch, "fake", {"model_sha256": "f" * 64})
        self.name = name
        self.table = table
        self.calls: list[int] = []
        self.fail_after = fail_after

    def transcribe_waves(self, waves, batch=None):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("killed")
        self.calls.append(len(waves))
        return [self.table.get(len(w), "?") for w in waves]


def write_wavs(d: Path, lens: dict[str, int]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for uid, n in lens.items():
        sf.write(str(d / f"{uid}.wav"), (0.05 * rng.standard_normal(n)).astype(np.float32), 16000, subtype="PCM_16")
    return d


HYPS = {
    "gigaam": {"u1": "salom dunyo", "u2": "o'zbek tili go'zal", "u3": "ota ona keldi", "u4": "beshta olma bor",
               "u5": "kitob o'qidim"},
    "navai": {"u1": "Salom, dunyo!", "u2": "O‘zbek tili go‘zal.", "u3": "Ota-ona keldi.", "u4": "5 ta olma bor.",
              "u5": "Kitob o‘qidim."},
    "core_char": {"u1": "salom dunya", "u2": "oʻzbek tili goʻzal", "u3": "ota ona keldi", "u4": "beshta olma bor",
                  "u5": "kitob oʻqidim"},
}


def factory(made: dict, **kw):
    def make(name):
        table = {LEN[uid]: text for uid, text in HYPS[name].items()}
        judge = FakeJudge(name, table, **kw.get(name, {}))
        made.setdefault(name, []).append(judge)
        return judge
    return make


def rows_by(out: Path) -> dict:
    return {(r["judge"], r["id"]): r for r in JsonlAppender(out / SC.ROWS).load()}


def test_scores_every_judge_and_writes_no_reference_text(tmp_path):
    wavs = write_wavs(tmp_path / "wavs", LEN)
    made: dict = {}
    s = SC.score(wavs=wavs, refs=REFS, judges=list(J.PREREG_JUDGES), out=tmp_path / "out", judge_factory=factory(made))
    assert s["judges"]["gigaam"]["cer"] == 0.0 and s["judges"]["navai"]["cer"] == 0.0
    ref_chars = sum(len(t) for t in ["salom dunyo", "o'zbek tili go'zal", "ota ona keldi", "beshta olma bor",
                                     "kitob o'qidim"])
    assert s["judges"]["core_char"]["char_errors"] == 1 and s["judges"]["core_char"]["ref_chars"] == ref_chars
    assert s["macro"]["complete"] and s["macro"]["cer"] == pytest.approx(1 / ref_chars / 3)
    rows = rows_by(tmp_path / "out")
    assert len(rows) == 15 and rows[("core_char", "u2")]["hyp"] == "o'zbek tili go'zal"
    assert rows[("navai", "u4")]["hyp_raw"] == "5 ta olma bor." and rows[("navai", "u4")]["char_errors"] == 0
    text = (tmp_path / "out" / SC.ROWS).read_text(encoding="utf-8") + (tmp_path / "out" / SC.SUMMARY).read_text(
        encoding="utf-8") + (tmp_path / "out" / SC.CONFIG).read_text(encoding="utf-8")
    assert "salom, dunyo." not in text and "beshta olma bor." not in text      # no reference text written
    assert made["gigaam"][0].calls == made["core_char"][0].calls == [1] * 5     # CTC judges: one clip per call
    assert made["navai"][0].calls == [5]                                        # navai: chunks of its batch (16)


def test_resume_gives_the_rows_of_an_uninterrupted_run(tmp_path):
    wavs = write_wavs(tmp_path / "wavs", LEN)
    clean = tmp_path / "clean"
    SC.score(wavs=wavs, refs=REFS, judges=["core_char", "navai"], out=clean, judge_factory=factory({}))
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="killed"):
        SC.score(wavs=wavs, refs=REFS, judges=["core_char", "navai"], out=out,
                 judge_factory=factory({}, core_char={"fail_after": 2}))
    assert len(rows_by(out)) == 2
    made: dict = {}
    SC.score(wavs=wavs, refs=REFS, judges=["core_char", "navai"], out=out, judge_factory=factory(made))
    assert sum(made["core_char"][0].calls) == 3                    # only the 3 pending ids
    assert rows_by(out) == rows_by(clean)
    made2: dict = {}
    SC.score(wavs=wavs, refs=REFS, judges=["core_char", "navai"], out=out, judge_factory=factory(made2))
    assert made2 == {}                                              # nothing left: no judge is loaded


def test_a_torn_last_line_is_dropped_and_redone(tmp_path):
    wavs = write_wavs(tmp_path / "wavs", LEN)
    out = tmp_path / "out"
    SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out, judge_factory=factory({}))
    path = out / SC.ROWS
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:-1]) + lines[-1][:25], encoding="utf-8")
    made: dict = {}
    SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out, judge_factory=factory(made))
    assert sum(made["gigaam"][0].calls) == 1 and len(rows_by(out)) == 5


def test_audio_failures_score_cer_one_without_running_the_judge(tmp_path):
    lens = dict(LEN)
    wavs = write_wavs(tmp_path / "wavs", {k: v for k, v in lens.items() if k in ("u1", "u2")})
    sf.write(str(wavs / "u3.wav"), np.zeros(0, dtype=np.float32), 16000, subtype="PCM_16")          # empty
    bad = np.full(9000, np.nan, dtype=np.float32)
    sf.write(str(wavs / "u4.wav"), bad, 16000, subtype="FLOAT")                                      # non-finite
    with pytest.raises(EvalError, match="missing"):
        SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=tmp_path / "o1", judge_factory=factory({}))
    made: dict = {}
    s = SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=tmp_path / "o2", judge_factory=factory(made),
                 missing="fail")
    rows = rows_by(tmp_path / "o2")
    assert rows[("gigaam", "u3")]["audio_failure"] == "empty" and rows[("gigaam", "u4")]["audio_failure"] == "nonfinite"
    assert rows[("gigaam", "u5")]["audio_failure"] == "missing"
    for uid in ("u3", "u4", "u5"):
        assert rows[("gigaam", uid)]["hyp"] == "" and rows[("gigaam", uid)]["cer"] == 1.0
        assert rows[("gigaam", uid)]["failure"]
    assert sum(made["gigaam"][0].calls) == 2
    assert s["judges"]["gigaam"]["failures"] == 3 and s["audio"]["failures"] == {"empty": 1, "nonfinite": 1,
                                                                                 "missing": 1}


def test_short_clips_are_padded_and_flagged(tmp_path):
    wavs = tmp_path / "wavs"
    wavs.mkdir()
    sf.write(str(wavs / "u1.wav"), np.full(100, 0.1, dtype=np.float32), 16000, subtype="PCM_16")
    SC.score(wavs=wavs, refs=REFS[:1], judges=["gigaam"], out=tmp_path / "o", judge_factory=factory({}))
    r = rows_by(tmp_path / "o")[("gigaam", "u1")]
    assert "padded" in r["audio_flags"] and r["duration_s"] == pytest.approx(100 / 16000, abs=1e-4)


def test_changed_settings_are_refused(tmp_path):
    wavs = write_wavs(tmp_path / "wavs", LEN)
    out = tmp_path / "out"
    SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out, judge_factory=factory({}))
    with pytest.raises(EvalError, match="lufs"):
        SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out, judge_factory=factory({}), lufs=-23.0)
    with pytest.raises(EvalError, match="batch"):
        SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out, judge_factory=factory({}), batch={"gigaam": 2})
    with pytest.raises(EvalError, match="refs_sha256"):
        SC.score(wavs=wavs, refs=REFS[:4], judges=["gigaam"], out=out, judge_factory=factory({}))
    SC.score(wavs=wavs, refs=REFS, judges=["gigaam", "navai"], out=out, judge_factory=factory({}))   # a new judge


def test_plan_batches_do_not_depend_on_progress():
    ids = ["c", "a", "b", "e", "d"]
    assert SC.plan_batches(ids, 2) == [["a", "b"], ["c", "d"], ["e"]]
    assert SC.plan_batches(ids, 1) == [["a"], ["b"], ["c"], ["d"], ["e"]]
    durs = {"a": 10.0, "b": 1.0, "c": 9.0, "d": 2.0, "e": 30.0}
    batches = SC.plan_batches(ids, 8, "duration", durs, budget_s=30.0)
    assert batches[0] == ["e"] and sorted(sum(batches, [])) == sorted(ids)
    assert all(max(durs[i] for i in b) * len(b) <= 30.0 or len(b) == 1 for b in batches)


def test_navai_style_fixed_batches_are_cut_from_all_ids(tmp_path):
    wavs = write_wavs(tmp_path / "wavs", LEN)
    made: dict = {}
    SC.score(wavs=wavs, refs=REFS, judges=["navai"], out=tmp_path / "o", judge_factory=factory(made),
             batch={"navai": 2})
    assert made["navai"][0].calls == [2, 2, 1]


def test_cli(tmp_path, monkeypatch):
    wavs = write_wavs(tmp_path / "wavs", LEN)
    refs = tmp_path / "refs.jsonl"
    refs.write_text("".join(json.dumps({"id": i, "text_norm": t}, ensure_ascii=False) + "\n" for i, t in REFS),
                    encoding="utf-8")
    ids = tmp_path / "ids.txt"
    ids.write_text("u2\nu1\n", encoding="utf-8")
    made: dict = {}
    make = factory(made)
    monkeypatch.setattr(J, "load_judge", lambda name, **kw: make(name))
    rc = SC.main(["--wavs", str(wavs), "--refs", str(refs), "--judges", "gigaam", "core_char", "--out",
                  str(tmp_path / "o"), "--ids", str(ids), "--system", "fake"])
    assert rc == 0
    s = json.loads((tmp_path / "o" / SC.SUMMARY).read_text(encoding="utf-8"))
    assert s["n_ids"] == 2 and s["system"] == "fake" and set(s["judges"]) == {"gigaam", "core_char"}
    assert SC.main(["--wavs", str(wavs), "--refs", str(refs), "--out", str(tmp_path / "o"),
                    "--batch", "nojudge=3"]) == 1


# --------------------------------------------------------------------------------------------- fixes (review round 1)

def test_synth_json_failures_score_cer_one_and_only_undeclared_missing_stops(tmp_path):
    wavs = write_wavs(tmp_path / "wavs", {k: v for k, v in LEN.items() if k not in ("u3", "u4")})
    (wavs / "synth.json").write_text(json.dumps({"failures": [{"id": "u3", "reason": "non-finite output",
                                                               "dropped": "zz"},
                                                              {"id": "u1", "reason": "empty"}]}))
    with pytest.raises(EvalError, match="1 of 5 wavs are missing"):              # u4 is not declared
        SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=tmp_path / "o1", judge_factory=factory({}))
    (wavs / "synth.json").write_text(json.dumps({"failures": {"u3": "nonfinite", "u4": "text: bad char x",
                                                              "u1": "empty"}}))   # the F5 form
    made: dict = {}
    s = SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=tmp_path / "o2", judge_factory=factory(made))
    rows = rows_by(tmp_path / "o2")
    assert rows[("gigaam", "u3")]["audio_failure"] == "synth_failed" and rows[("gigaam", "u3")]["cer"] == 1.0
    assert rows[("gigaam", "u4")]["audio_flags"] == ["synth_reason=text"]          # no detail text kept
    assert rows[("gigaam", "u1")]["audio_failure"] is None and rows[("gigaam", "u1")]["cer"] == 0.0   # wav wins
    assert sum(made["gigaam"][0].calls) == 3
    assert s["audio"]["synth_declared_failures"] == 2 and s["audio"]["synth_listed_but_wav_present"] == 1
    assert s["audio"]["failures"] == {"synth_failed": 2}
    s = SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=tmp_path / "o3", judge_factory=factory({}),
                 synth_json="none", missing="fail")
    assert s["audio"]["failures"] == {"missing": 2}


def test_pcm_trace_of_a_nan_output_is_a_failure(tmp_path):
    import soxr

    from eval import audio as A

    wavs = write_wavs(tmp_path / "wavs", LEN)
    sig = (0.3 * np.sin(np.arange(22050) / 7)).astype(np.float32)
    sig[11000] = np.nan                                                # one NaN sample, Matcha-style write path
    sf.write(str(wavs / "u2.wav"), np.clip(soxr.resample(sig, 22050, 16000, quality="VHQ"), -1, 1), 16000,
             subtype="PCM_16")
    sf.write(str(wavs / "u5.wav"), np.full(16000, np.nan, dtype=np.float32), 16000, subtype="PCM_16")
    clipped = np.clip(1.5 * np.sin(2 * np.pi * 100 * np.arange(16000) / 16000), -1, 1)   # loud, clipped speech-like
    sf.write(str(wavs / "u1.wav"), clipped, 16000, subtype="PCM_16")
    assert A.load_clip(wavs / "u1.wav").failure is None
    c = A.load_clip(wavs / "u2.wav")
    assert c.failure == "nonfinite_pcm" and int(c.flags[0].split("=")[1]) >= A.NAN_RUN_SAMPLES
    assert A.longest_run(np.array([1, 1, 0, 1, 1, 1, 0], dtype=bool)) == 3 and A.longest_run(np.zeros(3, bool)) == 0
    made: dict = {}
    s = SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=tmp_path / "o", judge_factory=factory(made))
    assert s["audio"]["failures"] == {"nonfinite_pcm": 2} and sum(made["gigaam"][0].calls) == 3


def test_changed_audio_and_another_judge_identity_are_refused(tmp_path):
    import os

    wavs = write_wavs(tmp_path / "wavs", LEN)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError):                                  # 2 rows, then killed
        SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out,
                 judge_factory=factory({}, gigaam={"fail_after": 2}))
    cfg = json.loads((out / SC.CONFIG).read_text(encoding="utf-8"))
    assert cfg["judges"]["gigaam"]["identity"] == {"device_type": "cpu", "effective_precision": "fake",
                                                   "model_sha256": "f" * 64, "files_sha256": None}

    def other_device(name):
        j = factory({})(name)
        j.device = "cuda:0"
        return j

    with pytest.raises(EvalError, match="now runs as"):
        SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out, judge_factory=other_device)
    st = (wavs / "u5.wav").stat()
    os.utime(wavs / "u5.wav", ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    with pytest.raises(SC.AudioChanged):
        SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out, judge_factory=factory({}))


def test_strict_form_rows_and_summary(tmp_path):
    wavs = write_wavs(tmp_path / "wavs", LEN)
    s = SC.score(wavs=wavs, refs=REFS, judges=list(J.PREREG_JUDGES), out=tmp_path / "o", judge_factory=factory({}))
    rows = rows_by(tmp_path / "o")
    r = rows[("navai", "u4")]                                          # "5 ta olma bor." from the Whisper stand-in
    assert r["char_errors"] == 0 and r["strict"]["hyp"] == "5 ta olma bor" and r["strict"]["char_errors"] > 0
    assert rows[("gigaam", "u1")]["strict"]["char_errors"] == 0
    assert s["judges"]["navai"]["strict"]["cer"] > s["judges"]["navai"]["cer"] == 0.0
    assert set(s["macro"]["strict"]) == {"cer", "wer", "syler", "failure_rate"}


def test_clips_too_long_for_a_judge_get_an_empty_hypothesis(tmp_path):
    wavs = write_wavs(tmp_path / "wavs", LEN)

    def short_judge(name):
        j = factory({})(name)
        j.max_seconds = (LEN["u3"] - 1) / 16000                         # u3, u4, u5 are longer
        return j

    s = SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=tmp_path / "o", judge_factory=short_judge)
    rows = rows_by(tmp_path / "o")
    assert rows[("gigaam", "u4")]["judge_flags"] == ["too_long_for_judge"] and rows[("gigaam", "u4")]["cer"] == 1.0
    assert rows[("gigaam", "u1")]["judge_flags"] == [] and s["judges"]["gigaam"]["judge_flags"] == {
        "too_long_for_judge": 3}


def test_summary_is_rebuilt_from_config_and_rows(tmp_path):
    wavs = write_wavs(tmp_path / "wavs", LEN)
    out = tmp_path / "o"
    SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out, judge_factory=factory({}))
    (out / SC.SUMMARY).unlink()
    made: dict = {}
    s = SC.score(wavs=wavs, refs=REFS, judges=["gigaam"], out=out, judge_factory=factory(made))
    assert made == {} and s["judges"]["gigaam"]["complete"]
    assert s["judges_info"]["gigaam"]["identity"]["model_sha256"] == "f" * 64


def test_reference_field_is_required(tmp_path):
    from eval.common import read_refs

    refs = tmp_path / "refs.jsonl"
    refs.write_text(json.dumps({"id": "u1", "text": "salom dunyo."}) + "\n", encoding="utf-8")
    with pytest.raises(EvalError, match="text_norm"):
        read_refs(refs)
    assert read_refs(refs, field="text") == [("u1", "salom dunyo.")]
    wavs = write_wavs(tmp_path / "wavs", {"u1": LEN["u1"]})
    make = factory({})
    import eval.judges as JJ

    orig = JJ.load_judge
    JJ.load_judge = lambda name, **kw: make(name)
    try:
        assert SC.main(["--wavs", str(wavs), "--refs", str(refs), "--judges", "gigaam", "--out",
                        str(tmp_path / "o")]) == 1
        assert SC.main(["--wavs", str(wavs), "--refs", str(refs), "--judges", "gigaam", "--out",
                        str(tmp_path / "o"), "--ref-field", "text"]) == 0
    finally:
        JJ.load_judge = orig
    assert json.loads((tmp_path / "o" / SC.CONFIG).read_text(encoding="utf-8"))["ref_field"] == "text"
