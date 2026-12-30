"""eval.metrics54_table on folders written by eval.metrics54 with fake models: per-system numbers, base means, the
common ids, comparability refusals, deterministic contrasts with seed pairing, per-category tables, no text."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import metrics54 as M  # noqa: E402
from eval import metrics54_table as T  # noqa: E402
from eval.common import EvalError  # noqa: E402
from eval.decision import JUDGES  # noqa: E402
from eval.metrics54_testing import fake_factories  # noqa: E402

REFS = [("u1", "salom, dunyo."), ("u2", "o'zbek tili go'zal."), ("u3", "ota-ona keldi."), ("u4", "beshta olma bor."),
        ("u5", "kitob o'qidim.")]
TEXTS = [t for _, t in REFS]
CATS = {"u1": "numbers", "u2": "names", "u3": "names", "u4": "long", "u5": "long"}
B = 200
RATE = {"chars_per_s": 14.0, "syls_per_s": 5.0}


def saw(n: int, f: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(n) / 16000.0
    x = amp * (2.0 * ((f * t) % 1.0) - 1.0)
    x[:3200] = 0.0
    return x.astype(np.float32)


def lengths(sys_k: int, seed: int) -> dict[str, int]:
    return {u: 8000 + 1600 * i + 400 * sys_k + 80 * seed for i, (u, _) in enumerate(REFS)}


def write_scores(sdir: Path, lens: dict[str, int], failed: set[str], k: int) -> None:
    sdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (u, t) in enumerate(REFS):
        for j, judge in enumerate(JUDGES):
            rc = len(t)
            ce = rc if u in failed else (i + j + k) % 3
            rows.append({"id": u, "judge": judge, "char_errors": ce, "ref_chars": rc,
                         "duration_s": 0.0 if u in failed else round(lens[u] / 16000, 4)})
    (sdir / "utterances.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    per = {}
    for judge in JUDGES:
        rj = [r for r in rows if r["judge"] == judge]
        cer = sum(r["char_errors"] for r in rj) / sum(r["ref_chars"] for r in rj)
        per[judge] = {"cer": cer, "wer": 2 * cer, "syler": 1.5 * cer, "failure_rate": len(failed) / 5}
    macro = {k2: float(np.mean([per[j][k2] for j in JUDGES])) for k2 in ("cer", "wer", "syler", "failure_rate")}
    (sdir / "summary.json").write_text(json.dumps({"judges": per, "macro": {**macro, "complete": True,
                                                                            "strict": {"cer": macro["cer"]}}}))


def make(root: Path, name: str, set_name: str, sys_k: int, seed: int, failed: set[str] | None = None) -> Path:
    failed = failed or set()
    wavs = root / "experiments" / name / "eval" / set_name
    wavs.mkdir(parents=True, exist_ok=True)
    lens = lengths(sys_k, seed)
    for i, (u, _) in enumerate(REFS):
        if u not in failed:
            sf.write(str(wavs / f"{u}.wav"), saw(lens[u], 180.0 + 10 * i + sys_k), 16000, subtype="PCM_16")
    if failed:
        (wavs / "synth.json").write_text(json.dumps({"failures": {u: "too_long" for u in failed}}))
    write_scores(wavs.parent / f"{set_name}_scores", lens, failed, sys_k + seed)
    gt = root / "data" / "gt" if set_name == "feruza_test" else None
    M.run(set_name=set_name, wavs=wavs, refs=REFS, out=wavs.parent / f"{set_name}_metrics54", system=name,
          gt_wavs=gt, scores="none", workers=0, folds=(0,), factories=fake_factories({}))
    return wavs.parent / f"{set_name}_metrics54"


def make_gt(root: Path) -> Path:
    gt = root / "data" / "gt"
    gt.mkdir(parents=True, exist_ok=True)
    lens = {u: 9600 + 1200 * i for i, (u, _) in enumerate(REFS)}
    for i, (u, _) in enumerate(REFS):
        sf.write(str(gt / f"{u}.wav"), saw(lens[u], 175.0 + 10 * i, 0.25), 16000, subtype="PCM_16")
    return gt


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("table")
    gt = make_gt(root)
    for k, v in enumerate(("A", "B", "C")):
        for seed in (1, 2, 3):
            make(root, f"m4_matcha_{v}_full_s{seed}", "feruza_test", k, seed)
            if v in ("B", "C"):
                make(root, f"m4_matcha_{v}_full_s{seed}", "tts_eval", k, seed)
    make(root, "m6_f5_A_s1", "feruza_test", 5, 1)
    make(root, "m6_f5_Asyl_s1", "feruza_test", 6, 1)
    make(root, "m6_f5_A_s1", "tts_eval", 5, 1, failed={"u5"})
    ref = root / "experiments" / "reference_audio"
    write_scores(ref / "feruza_test_scores", {u: 9600 + 1200 * i for i, (u, _) in enumerate(REFS)}, set(), 0)
    M.run(set_name="feruza_test", wavs=gt, refs=REFS, out=ref / "feruza_test_metrics54", system="ground_truth",
          gt_wavs=gt, scores="none", workers=0, folds=(0,), factories=fake_factories({}))
    rr = root / "experiments" / "metrics54" / "speaking_rate_feruza_train.json"
    rr.parent.mkdir(parents=True, exist_ok=True)
    rr.write_text(json.dumps(RATE))
    tts = root / "data" / "tts_eval.jsonl"
    tts.write_text("".join(json.dumps({"id": u, "category": CATS[u], "text": t, "text_norm": t}) + "\n"
                           for u, t in REFS), encoding="utf-8")
    return {"root": root, "rate_ref": rr, "tts": tts}


def _rows(folder: Path) -> dict:
    out = {}
    for line in (folder / "rows.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[(r["metric"], r["id"])] = r
    return out


def test_parse_system_names():
    assert T.parse_system("m4_matcha_B_2h_s2_init-usc") == ("m4_matcha_B_2h_init-usc", 2)
    assert T.parse_system("m6_f5_A_s1") == ("m6_f5_A", 1)
    assert T.parse_system("trackc_mms_zeroshot") == ("trackc_mms_zeroshot", None)
    assert T.parse_system("ground_truth") == ("ground_truth", None)


def test_per_system_numbers_bases_and_common_ids(world):
    t = T.build_table(world["root"], rate_ref=world["rate_ref"], tts_eval=world["tts"], categories=True, B=B)
    ft = t["sets"]["feruza_test"]
    assert set(ft["systems"]) == {f"m4_matcha_{v}_full_s{k}" for v in "ABC" for k in (1, 2, 3)} | {
        "m6_f5_A_s1", "m6_f5_Asyl_s1", "ground_truth"}
    folder = world["root"] / "experiments" / "m4_matcha_B_full_s2" / "eval" / "feruza_test_metrics54"
    rows = _rows(folder)
    mos = [rows[("utmos_f0", u)]["mos"] for u, _ in REFS]
    st = ft["systems"]["m4_matcha_B_full_s2"]
    assert st["utmos"]["mean"] == pytest.approx(np.mean(mos)) and st["base"] == "m4_matcha_B_full" and st["seed"] == 2
    d = sum(rows[("dur", u)]["duration_trim_s"] for u, _ in REFS)
    chars = sum(rows[("dur", u)]["ref_chars"] for u, _ in REFS)
    gtd = sum(rows[("dur", u)]["gt_duration_trim_s"] for u, _ in REFS)
    assert st["duration"]["ratio_rate_chars"]["corpus"] == pytest.approx(RATE["chars_per_s"] * d / chars)
    assert st["duration"]["ratio_gt"]["corpus"] == pytest.approx(d / gtd)
    mcd = [rows[("world", u)]["mcd_db"] for u, _ in REFS]
    assert st["world"]["mcd_db"]["mean"] == pytest.approx(np.mean(mcd))
    ci = st["ci"]["utmos"]
    assert ci["point"] == pytest.approx(np.mean(mos)) and ci["ci95"][0] <= ci["point"] <= ci["ci95"][1]
    assert ci["rng_key"] == "metrics54|ci|feruza_test|utmos|m4_matcha_B_full_s2"
    assert st["scores"]["macro"]["cer"] is not None and set(st["scores"]["judges"]) == set(JUDGES)
    base = ft["bases"]["m4_matcha_B_full"]
    assert base["seeds"] == [1, 2, 3]
    assert base["mean"]["utmos_mean"] == pytest.approx(np.mean(
        [ft["systems"][f"m4_matcha_B_full_s{k}"]["utmos"]["mean"] for k in (1, 2, 3)]))
    assert ft["bases"]["ground_truth"]["seeds"] == [None]
    assert ft["systems"]["ground_truth"]["duration"]["ratio_gt"] is None
    assert ft["systems"]["ground_truth"]["ecapa"]["cos_same"]["mean"] == 1.0
    tt = t["sets"]["tts_eval"]
    assert tt["common_ids"]["n"] == 4 and tt["systems"]["m6_f5_A_s1"]["failures"] == {"synth_failed": 1}
    assert ft["common_ids"]["n"] == 5
    assert t["checks"]["duration_mismatch"] == 0 and t["checks"]["duration_mismatch_feruza_test"]["rows_checked"] > 0
    assert list(t["comparability"]["feruza_test"]["lufs_groups"]) == ["null"]
    assert set(t["comparability"]["feruza_test"]["lufs_groups"]["null"]) == set(ft["systems"])
    cat = tt["per_category"]["m4_matcha_B_full_s1"]
    assert set(cat) == {"numbers", "names", "long"} and cat["names"]["n"] == 2
    sdir = world["root"] / "experiments" / "m4_matcha_B_full_s1" / "eval" / "tts_eval_scores"
    srows = [json.loads(x) for x in (sdir / "utterances.jsonl").read_text(encoding="utf-8").splitlines()]
    per_j = [sum(r["char_errors"] for r in srows if r["judge"] == j and r["id"] in ("u2", "u3"))
             / sum(r["ref_chars"] for r in srows if r["judge"] == j and r["id"] in ("u2", "u3")) for j in JUDGES]
    assert cat["names"]["cer_macro"] == pytest.approx(np.mean(per_j))
    assert tt["per_category"]["m6_f5_A_s1"]["long"]["n_utmos"] == 1
    text = json.dumps(t, ensure_ascii=False)
    assert not any(x in text for x in TEXTS)


def test_contrasts_are_deterministic_and_pair_seeds(world):
    a = T.build_table(world["root"], rate_ref=world["rate_ref"], B=B)
    b = T.build_table(world["root"], rate_ref=world["rate_ref"], B=B)
    a.pop("generated_at")
    b.pop("generated_at")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = a["sets"]["feruza_test"]["contrasts"]["rq3"]["utmos"]
    sy = a["sets"]["feruza_test"]["systems"]
    per = {k: sy[f"m4_matcha_C_full_s{k}"]["utmos"]["mean"] - sy[f"m4_matcha_B_full_s{k}"]["utmos"]["mean"]
           for k in (1, 2, 3)}
    assert c["level"] == "two_level" and c["seeds"] == [1, 2, 3] and c["n"] == 5
    assert {k: v["delta"] for k, v in c["per_seed"].items()} == pytest.approx({str(k): v for k, v in per.items()})
    assert c["delta"] == pytest.approx(np.mean(list(per.values())))
    assert c["rng_key"] == "metrics54|rq3|feruza_test|utmos|m4_matcha_C_full-m4_matcha_B_full"
    assert c["ci95"][0] <= c["ci95"][1] and 0 < c["p_two"] <= 1
    f5 = a["sets"]["feruza_test"]["contrasts"]["h3f5"]["mcd_db"]
    assert f5["level"] == "sentence" and f5["seeds"] == [1]
    assert "skipped" in a["sets"]["feruza_test"]["contrasts"]["h4"]["utmos"]
    assert "skipped" in a["sets"]["tts_eval"]["contrasts"]["h3a"]["utmos"]          # no A on TTS-Eval here
    assert set(a["sets"]["feruza_test"]["contrasts"]["rq3"]) == set(T.METRICS["feruza_test"])


def _copy_pair(world, dst: Path) -> Path:
    for name in ("m4_matcha_B_full_s1", "m4_matcha_C_full_s1"):
        src = world["root"] / "experiments" / name
        shutil.copytree(src, dst / "experiments" / name)
    return dst


def _edit_cfg(folder: Path, fn) -> None:
    cfg = json.loads((folder / "config.json").read_text())
    fn(cfg)
    (folder / "config.json").write_text(json.dumps(cfg))


def test_comparability_refusals(world, tmp_path):
    root = _copy_pair(world, tmp_path / "r")
    f = root / "experiments" / "m4_matcha_C_full_s1" / "eval" / "feruza_test_metrics54"
    T.build_table(root, B=B, contrasts=False)
    orig = (f / "config.json").read_text()
    edits = {"code_files_sha256": lambda c: c["code_files_sha256"].update({"eval/metrics54.py": "0" * 64}),
             "settings": lambda c: c["units"]["utmos"]["settings"].update({"reps": 2}),
             "identity": lambda c: c["units"]["ecapa"]["identity"].update({"device_type": "cuda"}),
             "gt_audio_fingerprint": lambda c: c.update({"gt_audio_fingerprint": "0" * 64})}
    for what, fn in edits.items():
        _edit_cfg(f, fn)
        with pytest.raises(EvalError, match=what):
            T.build_table(root, B=B, contrasts=False)
        (f / "config.json").write_text(orig)
    lines = (f / "rows.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (f / "rows.jsonl").write_text("".join(x for x in lines if '"utmos_f0"' not in x or '"u3"' not in x),
                                  encoding="utf-8")
    with pytest.raises(EvalError, match="incomplete"):
        T.build_table(root, B=B, contrasts=False)
    t = T.build_table(root, B=B, contrasts=False, allow_incomplete=True)
    comp = t["comparability"]["feruza_test"]
    assert comp["allow_incomplete"] and {"system": "m4_matcha_C_full_s1", "unit": "utmos"} in comp["incomplete"]
    assert t["options"]["allow_incomplete"] is True
    assert t["sets"]["feruza_test"]["systems"]["m4_matcha_C_full_s1"]["utmos"]["n_valid"] == 4


def test_cli_writes_the_table(world, tmp_path):
    out = tmp_path / "table.json"
    assert T.main(["--root", str(world["root"]), "--out", str(out), "--B", "100", "--no-contrasts",
                   "--systems", "m4_matcha_B_full_s1", "ground_truth"]) == 0
    t = json.loads(out.read_text(encoding="utf-8"))
    assert set(t["sets"]["feruza_test"]["systems"]) == {"m4_matcha_B_full_s1", "ground_truth"}
    assert "contrasts" not in t["sets"]["feruza_test"] and t["rate_ref"]["chars_per_s"] == RATE["chars_per_s"]
    assert T.main(["--root", str(tmp_path / "empty"), "--out", str(tmp_path / "x.json")]) == 1
