"""eval.metrics54 with fake models: rows, failures, resume, refusals, the scores cross-check, the reference run,
duration maths, rate-ref, seeds, the spawn path, the lock, the summary rebuild, the CLI and import lightness.

The fakes (eval/metrics54_testing.py) answer from simple signal statistics, so every test knows what each unit
"measured". Sentences are our own; audio is synthetic.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import metrics54 as M  # noqa: E402
from eval.common import EvalError, JsonlAppender  # noqa: E402
from eval.metrics54_models import utmos_seed  # noqa: E402
from eval.metrics54_testing import fake_embed, fake_factories  # noqa: E402
from eval.score import AudioChanged, audio_fingerprint  # noqa: E402

REFS = [("u1", "salom, dunyo."), ("u2", "o'zbek tili go'zal."), ("u3", "ota-ona keldi."), ("u4", "beshta olma bor."),
        ("u5", "kitob o'qidim.")]
TEXTS = [t for _, t in REFS]
LEN = {uid: 8000 + 1600 * k for k, (uid, _) in enumerate(REFS)}
GT_LEN = {uid: 9600 + 1200 * k for k, (uid, _) in enumerate(REFS)}


def saw(n: int, f: float = 200.0, amp: float = 0.3, lead: int = 0) -> np.ndarray:
    t = np.arange(n) / 16000.0
    x = amp * (2.0 * ((f * t) % 1.0) - 1.0)
    if lead:
        x[:lead] = 0.0
    return x.astype(np.float32)


def write_wavs(d: Path, lens: dict[str, int], f: float = 200.0, amp: float = 0.3, lead: int = 3200) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for k, (uid, n) in enumerate(sorted(lens.items())):
        sf.write(str(d / f"{uid}.wav"), saw(n, f + 7 * k, amp, lead), 16000, subtype="PCM_16")
    return d


@pytest.fixture()
def system(tmp_path):
    wavs = write_wavs(tmp_path / "sys_s1" / "eval" / "feruza_test", LEN)
    gt = write_wavs(tmp_path / "gt", GT_LEN, f=190.0, amp=0.25)
    return {"wavs": wavs, "gt": gt, "out": wavs.parent / "feruza_test_metrics54", "tmp": tmp_path}


def go(sysd, made=None, *, out=None, utmos=None, **kw):
    args = dict(set_name="feruza_test", wavs=sysd["wavs"], refs=REFS, out=out or sysd["out"], system="sys_s1",
                gt_wavs=sysd["gt"], scores="none", workers=0, folds=(0, 1),
                factories=fake_factories(made if made is not None else {}, utmos=utmos))
    args.update(kw)
    return M.run(**args)


def rows_by(out: Path) -> dict:
    return {(r["metric"], r["id"]): r for r in JsonlAppender(out / M.ROWS).load()}


def all_text(out: Path) -> str:
    return "".join(p.read_text(encoding="utf-8") for p in sorted(out.iterdir()) if p.is_file())


def test_every_unit_writes_rows_and_no_reference_text(system):
    made: dict = {}
    s = go(system, made)
    rows = rows_by(system["out"])
    assert {m for m, _ in rows} == {"dur", "world", "ecapa", "utmos_f0", "utmos_f1"} and len(rows) == 25
    r = rows[("dur", "u2")]
    assert r["ref_chars"] == len("o'zbek tili go'zal") and r["duration_s"] == round(LEN["u2"] / 16000, 4)
    assert r["gt_duration_s"] == round(GT_LEN["u2"] / 16000, 4) and r["trim_span"][0] > 0
    assert rows[("utmos_f1", "u3")]["seeds"] == [utmos_seed(1, 0, "u3")]
    assert rows[("ecapa", "u1")]["flags"] == [] and rows[("world", "u1")]["mcd_db"] is not None
    text = all_text(system["out"])
    assert not any(t in text for t in TEXTS) and "salom" not in text and "kitob" not in text
    assert s["utmos"]["complete"] and s["world"]["complete"] and s["ecapa"]["complete"]
    assert s["duration"]["ratio_gt"]["n"] == 5 and s["duration"]["ratio_rate_chars"] is None
    assert made["utmos"][0].loaded == [0, 1] and made["utmos"][0].forwards == 10 and made["utmos"][0].closed
    assert made["ecapa"][0].calls == 10                     # 5 ground-truth + 5 system embeddings
    cfg = json.loads((system["out"] / M.CONFIG).read_text())
    assert cfg["units"]["utmos"]["identity"]["device_type"] == "cpu" and cfg["is_reference"] is False
    assert set(cfg["code_files_sha256"]) == set(M.METRICS54_CODE_FILES)
    assert not (system["out"] / M.LOCK).exists()


def test_resume_gives_the_rows_of_an_uninterrupted_run(system):
    clean = system["tmp"] / "clean"
    go(system, out=clean)
    with pytest.raises(RuntimeError, match="killed"):
        go(system, utmos={"fail_after": 6})
    part = rows_by(system["out"])
    assert sum(1 for m, _ in part if m.startswith("utmos")) < 10
    made: dict = {}
    go(system, made)
    assert made["utmos"][0].forwards == 10 - sum(1 for m, _ in part if m.startswith("utmos"))
    assert "ecapa" not in made                               # done units load nothing
    assert rows_by(system["out"]) == rows_by(clean)


def test_a_unit_with_nothing_pending_loads_no_model(system):
    go(system)
    made: dict = {}
    s = go(system, made)
    assert made == {} and s["utmos"]["complete"]


def _nan_pcm(n: int) -> np.ndarray:
    x = saw(n)
    x[2000:2300] = -1.0                                  # the libsndfile trace of NaN samples in PCM16
    return x


def test_failures_are_counted_never_measured(system):
    w = system["wavs"]
    (w / "u2.wav").unlink()
    (w / "synth.json").write_text(json.dumps({"failures": [{"id": "u2", "reason": "nonfinite: text here"}]}))
    sf.write(str(w / "u3.wav"), np.zeros(0, dtype=np.float32), 16000, subtype="PCM_16")
    sf.write(str(w / "u4.wav"), np.full(8000, np.nan, dtype=np.float32), 16000, subtype="FLOAT")
    sf.write(str(w / "u5.wav"), _nan_pcm(9000), 16000, subtype="PCM_16")
    made: dict = {}
    s = go(system, made)
    rows = rows_by(system["out"])
    want = {"u2": "synth_failed", "u3": "empty", "u4": "nonfinite", "u5": "nonfinite_pcm"}
    for uid, label in want.items():
        for m in ("dur", "world", "ecapa", "utmos_f0", "utmos_f1"):
            r = rows[(m, uid)]
            assert r["audio_failure"] == label
            for k in ("duration_s", "mcd_db", "cos_same", "mos", "reps"):
                assert r.get(k) is None
    assert rows[("dur", "u2")]["audio_flags"] == ["synth_reason=nonfinite"]
    assert s["audio"]["failures"] == {"synth_failed": 1, "empty": 1, "nonfinite": 1, "nonfinite_pcm": 1}
    assert s["audio"]["synth_declared_failures"] == 1
    assert s["utmos"]["n_valid"] == 1 and s["utmos"]["n_failed"] == 4 and made["utmos"][0].forwards == 2
    assert s["world"]["n_failed"] == 4 and s["ecapa"]["n_valid"] == 1 and s["duration"]["n_failed"] == 4
    assert "text here" not in all_text(system["out"])
    # F5 dict form, and an undeclared missing wav
    out2 = system["tmp"] / "o2"
    (w / "synth.json").write_text(json.dumps({"failures": {"u2": "too_long"}}))
    go(system, out=out2, units=["dur"])
    assert rows_by(out2)[("dur", "u2")]["audio_flags"] == ["synth_reason=too_long"]
    (w / "synth.json").unlink()
    with pytest.raises(EvalError, match="missing"):
        go(system, out=system["tmp"] / "o3", units=["dur"])
    go(system, out=system["tmp"] / "o4", units=["dur"], missing="fail")
    assert rows_by(system["tmp"] / "o4")[("dur", "u2")]["audio_failure"] == "missing"


def test_a_silent_output_is_measured(system):
    sf.write(str(system["wavs"] / "u1.wav"), np.zeros(8000, dtype=np.float32), 16000, subtype="PCM_16")
    s = go(system, units=["dur", "utmos"])
    r = rows_by(system["out"])[("dur", "u1")]
    assert r["audio_failure"] is None and "silent" in r["audio_flags"]
    assert r["duration_trim_s"] == 0.0 and r["trim_span"] is None and r["duration_s"] == 0.5
    assert s["duration"]["n_silent"] == 1 and s["duration"]["ratio_gt"]["n_zero"] == 1
    assert rows_by(system["out"])[("utmos_f0", "u1")]["mos"] is not None


def test_refusals_on_changed_audio_settings_and_identity(system):
    go(system, units=["dur", "utmos"])
    with pytest.raises(EvalError, match="lufs"):
        go(system, units=["dur"], lufs=-23.0)
    with pytest.raises(EvalError, match="missing"):
        go(system, units=["dur"], missing="fail")
    with pytest.raises(EvalError, match="reps"):
        go(system, units=["utmos"], reps=2)
    with pytest.raises(EvalError, match="outside the recorded folds"):
        go(system, units=["utmos"], folds=(0, 3))
    go(system, units=["utmos"], folds=(1,))                 # a subset of the recorded folds is fine
    sf.write(str(system["wavs"] / "u3.wav"), saw(LEN["u3"] + 160), 16000, subtype="PCM_16")
    with pytest.raises(AudioChanged):
        go(system, units=["dur"])
    out2 = system["tmp"] / "o2"
    with pytest.raises(RuntimeError, match="killed"):
        go(system, out=out2, units=["utmos"], utmos={"fail_after": 3})
    with pytest.raises(EvalError, match="now runs as"):
        go(system, out=out2, units=["utmos"], device="cuda")
    out3 = system["tmp"] / "o3"
    go(system, out=out3, units=["dur"])
    s = go(system, out=out3, units=["dur", "ecapa"])           # a new unit is merged into the config
    assert s["ecapa"]["complete"] and set(json.loads((out3 / M.CONFIG).read_text())["units"]) == {"dur", "ecapa"}


def _scores_dir(sysd, **over) -> Path:
    paths = {u: sysd["wavs"] / f"{u}.wav" for u, _ in REFS}
    cfg = {"refs_sha256": M.refs_sha256(REFS), "lufs": None, "audio_fingerprint": audio_fingerprint(paths, {})}
    cfg.update(over)
    d = sysd["wavs"].parent / "feruza_test_scores"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def test_scores_cross_check(system):
    with pytest.raises(EvalError, match="no eval.score config.json"):
        go(system, units=["dur"], scores="auto")
    _scores_dir(system)
    s = go(system, units=["dur"], scores="auto")
    assert s["config"]["scores_check"]["ok"] and s["config"]["scores_check"]["dir"].endswith("feruza_test_scores")
    for key, val in (("audio_fingerprint", "0" * 64), ("lufs", -23.0), ("refs_sha256", "1" * 64)):
        d = _scores_dir(system, **{key: val})
        with pytest.raises(EvalError, match=key):
            go(system, out=system["tmp"] / f"o_{key}", units=["dur"], scores=d)
    assert go(system, out=system["tmp"] / "o_none", units=["dur"], scores="none")["config"]["scores_check"] is None


def test_reference_run(system):
    gt = system["gt"]
    out = system["tmp"] / "reference_audio" / "feruza_test_metrics54"
    with pytest.raises(EvalError, match="world is refused"):
        go(system, wavs=gt, out=out, units=["world"], system="ground_truth")
    s = go(system, wavs=gt, out=out, system="ground_truth", units=None)
    rows = rows_by(out)
    assert {m for m, _ in rows} == {"dur", "ecapa", "utmos_f0", "utmos_f1"}
    ids = [u for u, _ in REFS]
    G = {u: fake_embed(sf.read(str(gt / f"{u}.wav"), dtype="float32")[0]) for u in ids}
    hat = {u: G[u] / np.linalg.norm(G[u]) for u in ids}
    for k, u in enumerate(ids):
        r = rows[("ecapa", u)]
        assert r["cos_same"] == 1.0 and r["flags"] == ["self"]
        nxt = G[ids[(k + 1) % 5]]
        assert r["cos_cyclic"] == pytest.approx(G[u] @ nxt / np.linalg.norm(G[u]) / np.linalg.norm(nxt), abs=1e-12)
        cen = (sum(hat.values()) - hat[u]) / 4
        assert r["cos_centroid_loo"] == pytest.approx(G[u] @ cen / np.linalg.norm(G[u]) / np.linalg.norm(cen),
                                                      abs=1e-12)
    assert s["duration"]["ratio_gt"] is None and s["config"]["is_reference"] is True


def test_duration_maths_and_rate_ref(system, tmp_path):
    st = M.ratio_stats([1.0, 2.0, 0.0, 3.0], [1.0, 1.0, 1.0, 2.0])
    assert st["corpus"] == pytest.approx(1.2) and st["geomean"] == pytest.approx(3.0 ** (1 / 3))
    r = np.array([1.0, 2.0, 0.0, 1.5])
    assert st["median"] == pytest.approx(1.25)
    assert st["p05"] == pytest.approx(np.quantile(r, 0.05)) and st["p95"] == pytest.approx(np.quantile(r, 0.95))
    assert st["outlier_share"] == pytest.approx(0.75) and st["n_zero"] == 1 and st["n"] == 4
    assert M.ratio_stats([], []) is None
    rr_path = tmp_path / "rate.json"
    rr_path.write_text(json.dumps({"chars_per_s": 12.5, "syls_per_s": 5.0}))
    s = go(system, units=["dur"], rate_ref=rr_path)
    rows = [r for (m, _), r in rows_by(system["out"]).items() if m == "dur"]
    d = sum(r["duration_trim_s"] for r in rows)
    assert s["duration"]["ratio_rate_chars"]["corpus"] == pytest.approx(12.5 * d / sum(r["ref_chars"] for r in rows))
    assert s["duration"]["ratio_rate_syls"]["corpus"] == pytest.approx(5.0 * d / sum(r["ref_syls"] for r in rows))
    assert s["duration"]["rate_ref"]["chars_per_s"] == 12.5
    assert s["duration"]["ratio_gt"]["corpus"] == pytest.approx(d / sum(r["gt_duration_trim_s"] for r in rows))
    s2 = go(system, units=["dur"], rate_ref=tmp_path / "absent.json")
    assert s2["duration"]["ratio_rate_chars"] is None and "rate_ref_note" in s2["duration"]


def test_rate_ref_sums_numbers_only_and_refuses_another_manifest(tmp_path):
    wavs = write_wavs(tmp_path / "wav16k", LEN)
    man = tmp_path / "train.jsonl"
    man.write_text("".join(json.dumps({"id": u, "text_norm": t, "audio_16k": str(wavs / f"{u}.wav"),
                                       "duration": LEN[u] / 16000}) + "\n" for u, t in REFS), encoding="utf-8")
    out = tmp_path / "rate.json"
    r = M.rate_ref(man, out)
    from eval.metrics import ref_counts
    from eval.textnorm import score_norm

    chars = sum(ref_counts(score_norm(t))["ref_chars"] for t in TEXTS)
    assert r["n"] == 5 and r["chars"] == chars and r["duration_raw_s"] == pytest.approx(sum(LEN.values()) / 16000)
    assert r["chars_per_s"] == pytest.approx(chars / r["duration_trim_s"])
    assert r["duration_trim_s"] < r["duration_raw_s"]
    text = out.read_text(encoding="utf-8")
    assert not any(t in text for t in TEXTS)
    assert M.rate_ref(man, out)["created_at"] == r["created_at"]         # same manifest and code: kept
    man.write_text(man.read_text(encoding="utf-8").replace('"u5"', '"u6"'), encoding="utf-8")
    with pytest.raises(EvalError, match="another manifest"):
        M.rate_ref(man, out)
    assert M.rate_ref(man, out, force=True)["manifest_sha256"] != r["manifest_sha256"]


def test_seed_rule_and_order_independence(system):
    assert utmos_seed(0, 0, "fz_test_001-01_0") == 3644624367
    assert utmos_seed(0, 0, "u1") != utmos_seed(1, 0, "u1") != utmos_seed(0, 1, "u1")
    go(system, units=["utmos"], folds=(1,), out=system["tmp"] / "only1")
    go(system, units=["utmos"], folds=(0, 1))
    a = {k: v for k, v in rows_by(system["tmp"] / "only1").items()}
    b = {k: v for k, v in rows_by(system["out"]).items() if k[0] == "utmos_f1"}
    assert a == b                                     # fold 1 values do not depend on what ran before them


def test_spawned_workers_give_the_rows_of_the_single_process_run(system):
    one = system["tmp"] / "w0"
    go(system, out=one, units=["dur", "world", "utmos"], folds=(0,), workers=0)
    two = system["tmp"] / "w2"
    go(system, out=two, units=["dur", "world", "utmos"], folds=(0,), workers=2, threads_per_worker=1)
    assert rows_by(one) == rows_by(two)
    assert json.loads((two / M.SUMMARY).read_text())["sessions"][-1]["workers"] == 2


def test_lock_refuses_a_live_writer_and_takes_over_a_dead_one(system):
    out = system["out"]
    out.mkdir(parents=True, exist_ok=True)
    (out / M.LOCK).write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "started_at": "x"}))
    with pytest.raises(EvalError, match="one lane only"):
        go(system, units=["dur"])
    p = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead = int(p.stdout.strip())
    (out / M.LOCK).write_text(json.dumps({"host": socket.gethostname(), "pid": dead, "started_at": "x"}))
    go(system, units=["dur"])
    assert not (out / M.LOCK).exists()
    (out / M.LOCK).write_text(json.dumps({"host": "another-host", "pid": dead, "started_at": "x"}))
    with pytest.raises(EvalError, match="one lane only"):
        go(system, units=["dur"])


def test_summary_is_rebuilt_from_config_and_rows(system):
    s1 = go(system)
    (system["out"] / M.SUMMARY).unlink()
    made: dict = {}
    s2 = go(system, made)
    assert made == {}
    for key in ("duration", "utmos", "world", "ecapa", "audio"):
        assert s2[key] == s1[key], key
    cfg = json.loads((system["out"] / M.CONFIG).read_text())
    rebuilt = M.summarize(cfg, JsonlAppender(system["out"] / M.ROWS).load(), [u for u, _ in REFS])
    assert rebuilt["utmos"] == s1["utmos"]


def test_cli_with_patched_factories_and_the_queue_line_forms(system, monkeypatch):
    monkeypatch.setattr(M, "FACTORIES", fake_factories({}))
    refs = system["tmp"] / "refs.jsonl"
    refs.write_text("".join(json.dumps({"id": u, "text_norm": t}) + "\n" for u, t in REFS), encoding="utf-8")
    base = ["run", "--set", "feruza_test", "--wavs", str(system["wavs"]), "--refs", str(refs), "--gt-wavs",
            str(system["gt"]), "--system", "sys_s1", "--scores", "none", "--workers", "0", "--utmos-folds", "0"]
    assert M.main(base + ["--out", str(system["out"])]) == 0
    assert {m for m, _ in rows_by(system["out"])} == {"dur", "world", "ecapa", "utmos_f0"}
    assert M.main(base + ["--out", str(system["tmp"] / "bad"), "--metrics", "world", "--set", "tts_eval"]) == 1
    (system["wavs"] / "u1.wav").unlink()
    assert M.main(base + ["--out", str(system["tmp"] / "o2")]) == 1          # undeclared missing wav
    ap = M.build_parser()
    for line in (
        "run --device cuda --set tts_eval --wavs experiments/m4_matcha_B_full_s1/eval/tts_eval --refs "
        "data/tts_eval/tts_eval_v1.jsonl --out experiments/m4_matcha_B_full_s1/eval/tts_eval_metrics54 --system "
        "m4_matcha_B_full_s1",
        "run --device cuda --set feruza_test --wavs experiments/m4_matcha_B_full_s1/eval/feruza_test --refs "
        "data/manifests/feruza_test.jsonl --gt-wavs data/processed/feruza/wav16k --out "
        "experiments/m4_matcha_B_full_s1/eval/feruza_test_metrics54 --system m4_matcha_B_full_s1",
        "run --device cuda --workers 6 --set feruza_test --wavs data/processed/feruza/wav16k --refs "
        "data/manifests/feruza_test.jsonl --gt-wavs data/processed/feruza/wav16k --out "
        "experiments/reference_audio/feruza_test_metrics54 --system ground_truth",
        "rate-ref --manifest data/manifests/feruza_train.jsonl --out "
        "experiments/metrics54/speaking_rate_feruza_train.json",
        "smoke --device cuda --n 8 --workers 6 --out experiments/metrics54_smoke/smoke.json",
        "check-env --write envs/metrics/check_env.json",
    ):
        a = ap.parse_args(line.split())
        assert a.fn in (M.cmd_run, M.cmd_rate_ref, M.cmd_smoke, M.cmd_check_env)
    a = ap.parse_args(base[:1] + ["--set", "tts_eval", "--wavs", "w", "--refs", "r", "--out", "o", "--system", "s"])
    assert a.workers == 6 and a.threads_per_worker == 2 and a.utmos_folds == [0, 1, 2, 3, 4] and a.utmos_reps == 1
    assert a.scores == "auto" and a.missing == "error" and a.metrics is None


def test_smoke_with_fakes_writes_numbers_only(system, monkeypatch):
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DISABLE_SAFETENSORS_CONVERSION", "HF_HUB_CACHE",
              "UTMOSV2_CHACHE", "NUMBA_NUM_THREADS", "NUMBA_CACHE_DIR"):
        monkeypatch.setenv(k, "restored-after-test")
    man = system["tmp"] / "test.jsonl"
    man.write_text("".join(json.dumps({"id": u, "text_norm": t}) + "\n" for u, t in REFS), encoding="utf-8")
    out = system["tmp"] / "smoke.json"
    rep = M.smoke(device=None, n=3, workers=0, threads_per_worker=1, out=out, manifest=man, gt_wavs=system["gt"],
                  factories=fake_factories({}))
    assert rep["ok"] and rep["checks"]["utmos_fidelity"] and rep["utmos"]["fidelity_max_abs_diff"] == 0.0
    assert rep["utmos"]["upstream_predict_flag_true_minus_false"]["max_abs"] == 0.0
    assert rep["n_clips"] == 3 and rep["world"]["mcd_self_db"] == 0.0 and rep["utmos"]["workers0_fold0"]["items"] == 3
    assert rep["utmos"]["workers0_all_folds"]["items"] == 15
    assert rep["checks"]["utmos_workers_match"]
    assert rep["utmos"]["workers0_all_folds"]["fold0_max_abs_diff_vs_fidelity_loop"] == 0.0
    assert not any(t in out.read_text(encoding="utf-8") for t in TEXTS)


def test_check_env_reports_instead_of_raising(tmp_path):
    rep = M.check_env(tmp_path / "check_env.json")
    assert rep["import eval.metrics54"] == "ok" and rep["import eval.metrics54_table"] == "ok"
    assert isinstance(rep["ok"], bool) and json.loads((tmp_path / "check_env.json").read_text())["ok"] == rep["ok"]


def test_importing_the_modules_does_not_import_torch():
    code = ("import sys; import eval.metrics54, eval.metrics54_world, eval.metrics54_table, eval.metrics54_models, "
            "eval.metrics54_download; heavy = [m for m in ('torch', 'utmosv2', 'speechbrain', 'pyworld', 'pysptk', "
            "'librosa', 'transformers') if m in sys.modules]; print(heavy); sys.exit(1 if heavy else 0)")
    p = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
