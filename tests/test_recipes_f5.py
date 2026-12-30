"""Unit tests of recipes/m6_f5 that need neither F5-TTS nor `datasets` (they run in the laptop venv).

The real F5 code is exercised by tests/test_recipes_f5_integration.py (envs/f5). Sentences are our own examples,
never FeruzaSpeech text; audio is synthetic.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.m4_matcha.common import StepTimer  # noqa: E402
from recipes.m6_f5 import common as C  # noqa: E402
from recipes.m6_f5 import download as DL  # noqa: E402
from recipes.m6_f5 import prepare as PR  # noqa: E402
from recipes.m6_f5 import run as RUN  # noqa: E402
from recipes.m6_f5 import synth as SY  # noqa: E402
from recipes.m6_f5 import testing as TT  # noqa: E402
from recipes.m6_f5 import text as TX  # noqa: E402

DOT = TX.SYL_SEP

# (text_norm, A+·): tutuq, o'/g', digraphs, word-internal vs word-final ng, hyphens, every punctuation mark,
# one-syllable words and a vowelless abbreviation (one "syllable" per letter, as variant C).
GOLDEN = [
    ("salom, dunyo.", "sa·lom, dun·yo."),
    ("ma'no va san'at muhim.", "ma'·no va san'·at mu·him."),
    ("mas'uliyat bilan ishla.", "mas'·u·li·yat bi·lan ish·la."),
    ("jur'at — a'lo.", "jur'·at — a'·lo."),
    ("o'g'il bola keldi.", "o'·g'il bo·la kel·di."),
    ("bog'cha, o'rik.", "bog'·cha, o'·rik."),
    ("ertaga yomg'ir yog'adimi?", "er·ta·ga yom·g'ir yo·g'a·di·mi?"),
    ("g'alaba!", "g'a·la·ba!"),
    ("o'qituvchi choynakni yuvdi.", "o'·qi·tuv·chi choy·nak·ni yuv·di."),
    ("shaharcha", "sha·har·cha"),
    ("ota-ona singlim bilan keldi.", "o·ta-o·na sing·lim bi·lan kel·di."),
    ("ta'lim-tarbiya yaxshi.", "ta'·lim-tar·bi·ya yax·shi."),
    ("tong otdi; qushlar sayradi?", "tong ot·di; qush·lar say·ra·di?"),
    ("sha'r — g'alaba!", "sha'r — g'a·la·ba!"),
    ("u keldi: kg.", "u kel·di: k·g."),
]
SMOKE_KEYS = TT.SMOKE_KEYS


# --------------------------------------------------------------------------------------------- strings

@pytest.mark.parametrize("text,expected", GOLDEN)
def test_golden_syllable_insertion(text, expected):
    assert TX.syllabified(text) == expected
    assert TX.f5_strings(text) == {"A": text, "Asyl": expected}


@pytest.mark.parametrize("text", [g[0] for g in GOLDEN] + list(TT.EXAMPLE_SENTENCES))
def test_asyl_minus_dot_is_a_and_dots_sit_inside_words(text):
    from frontend.syllables import analyze

    s = TX.f5_strings(text)
    assert s["A"] == text
    assert s["Asyl"].replace(DOT, "") == s["A"]
    assert not s["Asyl"].startswith(DOT) and not s["Asyl"].endswith(DOT)
    for i, ch in enumerate(s["Asyl"]):
        if ch == DOT:  # between two word characters only: never next to a space, a hyphen, punctuation or a dot
            assert s["Asyl"][i - 1] in TX._WORD_CHARS and s["Asyl"][i + 1] in TX._WORD_CHARS
    n_dots = sum(len(it["syllables"]) - 1 for it in analyze(text) if "word" in it)
    assert s["Asyl"].count(DOT) == n_dots
    assert TX.f5_strings(text) == s  # deterministic


@pytest.mark.parametrize("bad", ["Salom", "salom  dunyo", " salom", "salom ", "salom 5", "sa" + DOT + "lom",
                                 "salom’", "...", "", "salom\tdunyo"])
def test_non_canonical_text_is_refused(bad):
    with pytest.raises(TX.SafeTextError) as e:
        TX.f5_strings(bad)
    assert "salom" not in str(e.value)  # code points only: messages may be stored in export.json


def test_error_detail_never_leaks_foreign_messages():
    assert TX.error_detail(TX.SafeTextError("characters outside the F5 inventory: ['U+0035']")).startswith("char")
    assert TX.error_detail(ValueError("unexpected characters in word 'secret'")) == "ValueError"


def test_constants_match_the_frontend():
    TX._frontend_check()
    assert len(TX.F5_INVENTORY) == len(set(TX.F5_INVENTORY)) == 37
    assert TX.F5_INVENTORY[-1] == DOT == "·"
    assert set(TX.PUNCT) <= set(TX.INVENTORY) and "-" in TX.INVENTORY and "'" in TX.INVENTORY


# --------------------------------------------------------------------------------------------- vocab

def test_vocab_reading_like_get_tokenizer(tmp_path):
    crlf = TT.write_base_vocab(tmp_path / "crlf.txt", crlf=True)
    lf = TT.write_base_vocab(tmp_path / "lf.txt", crlf=False)
    assert TX.read_vocab(tmp_path / "crlf.txt") == TX.read_vocab(tmp_path / "lf.txt") == crlf == lf
    (tmp_path / "dup.txt").write_text(" \na\na\n", encoding="utf-8")
    (tmp_path / "nonl.txt").write_text(" \na\nb", encoding="utf-8")
    (tmp_path / "nospace.txt").write_text("a\n \n", encoding="utf-8")
    (tmp_path / "empty.txt").write_text(" \n\na\n", encoding="utf-8")
    for name in ("dup", "nonl", "nospace", "empty"):
        with pytest.raises(C.RecipeError):
            TX.read_vocab(tmp_path / f"{name}.txt")


def test_vocab_extension_order_and_prefix():
    base = [" ", "x1", "a", "b"]
    vocab, added = TX.extend_vocab(base, ["a", "—", DOT, "—"])
    assert vocab[:4] == base and added == ["—", DOT] and vocab == base + added
    assert TX.extend_vocab(vocab, TX.F5_INVENTORY)[1] == [c for c in TX.F5_INVENTORY if c not in vocab]
    with pytest.raises(C.RecipeError):
        TX.extend_vocab(base, ["ab"])
    cmap = TX.char_map(vocab)
    TX.check_in_vocab("ab " + DOT, cmap)
    with pytest.raises(TX.SafeTextError):
        TX.check_in_vocab("abc", cmap)  # F5 itself would silently map 'c' to the space id


def _prepare(root: Path, **kw):
    kw.setdefault("base_vocab", root / "models" / "f5" / "F5TTS_v1_Base" / "vocab.txt")
    kw.setdefault("base_vocab_sha256", None)
    kw.setdefault("writer", TT.fake_arrow_writer)
    return PR.prepare(root, **kw)


def test_vocab_extension_is_identical_for_both_variants(tmp_path):
    TT.make_repo(tmp_path)
    base = TT.write_base_vocab(tmp_path / "models/f5/F5TTS_v1_Base/vocab.txt", missing=("—", DOT))
    summ = _prepare(tmp_path)
    shared = (tmp_path / "data/processed/f5/vocab.txt").read_bytes()
    for v in C.VARIANTS:
        assert (tmp_path / f"data/processed/f5/{v}/vocab.txt").read_bytes() == shared
    assert summ["vocab"]["added"] == ["U+2014", "U+00B7"]
    vocab = TX.read_vocab(tmp_path / "data/processed/f5/vocab.txt")
    assert vocab == base + ["—", DOT] and summ["vocab"]["size"] == len(base) + 2
    assert len(set(summ["vocab"]["copies"].values())) == 1
    assert summ["vocab"]["ids"]["U+00B7"] == len(base) + 1


def test_nothing_is_added_when_the_base_vocab_covers_the_inventory(tmp_path):
    TT.make_repo(tmp_path)
    base = TT.write_base_vocab(tmp_path / "models/f5/F5TTS_v1_Base/vocab.txt")
    summ = _prepare(tmp_path)
    assert summ["vocab"]["added"] == [] and TX.read_vocab(tmp_path / "data/processed/f5/vocab.txt") == base
    with pytest.raises(C.RecipeError):  # the real run pins the pretrained vocab's sha256
        _prepare(tmp_path, base_vocab_sha256=PR.BASE_VOCAB_SHA256)


# --------------------------------------------------------------------------------------------- prepare

def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_prepare_tiny_manifest(tmp_path):
    TT.make_repo(tmp_path, n_train=6, n_val=2)
    TT.write_base_vocab(tmp_path / "models/f5/F5TTS_v1_Base/vocab.txt")
    summ = _prepare(tmp_path)
    out = tmp_path / "data/processed/f5"
    a, s = _rows(out / "A/train/raw.arrow"), _rows(out / "Asyl/train/raw.arrow")
    assert len(a) == len(s) == 6 and summ["splits"]["train"]["n_items"] == 6
    man = [json.loads(x) for x in (tmp_path / "data/manifests/feruza_train.jsonl").read_text("utf-8").splitlines()]
    for ra, rs, rec in zip(a, s, man):
        assert ra["audio_path"] == rs["audio_path"] == rec["audio_24k"]  # repo-relative
        assert ra["duration"] == rs["duration"] and abs(ra["duration"] - rec["duration"]) < 0.01
        assert ra["text"] == list(rec["text_norm"]) and "".join(rs["text"]) == TX.syllabified(rec["text_norm"])
        assert all(len(c) == 1 for c in rs["text"])
    for split in ("train", "val"):
        assert (out / f"A/{split}/duration.json").read_bytes() == (out / f"Asyl/{split}/duration.json").read_bytes()
        assert json.loads((out / f"A/{split}/duration.json").read_text())["duration"] == \
            [r["duration"] for r in _rows(out / f"A/{split}/raw.arrow")]
    rep = json.loads((out / "Asyl/export.json").read_text(encoding="utf-8"))
    assert rep["splits"]["train"]["n_syl_sep"] == sum(r["text"].count(DOT) for r in s) > 0
    assert rep["splits"]["train"]["ids_sha256"] == json.loads((out / "A/export.json").read_text())["splits"][
        "train"]["ids_sha256"]
    ref = json.loads((out / "reference.json").read_text(encoding="utf-8"))
    assert ref["id"] == "fz_train_000-01_0" and ref["n_candidates"] == 1
    # no transcript text in any summary file
    for f in (out / "export.json", out / "A/export.json", out / "Asyl/export.json", out / "reference.json"):
        blob = f.read_text(encoding="utf-8")
        for sent in TT.EXAMPLE_SENTENCES:
            for word in sent.replace(",", "").replace(".", "").split():
                assert len(word) < 5 or word not in blob, (f.name, word)
    # idempotent; a changed manifest is refused without --force
    again = _prepare(tmp_path)
    assert again["variants"] == summ["variants"]
    p = tmp_path / "data/manifests/feruza_train.jsonl"
    p.write_text(p.read_text(encoding="utf-8").replace("salom, dunyo.", "salom dunyo."), encoding="utf-8")
    with pytest.raises(C.RecipeError, match="different content"):
        _prepare(tmp_path)
    _prepare(tmp_path, force=True)


def test_prepare_skips_both_variants_together(tmp_path):
    bad = {"id": "fz_train_900-01_0", "audio_24k": "data/processed/feruza/wav24k/fz_train_001-01_0.wav",
           "duration": 1.3, "text_norm": "raqam 5 bor."}
    TT.make_repo(tmp_path, n_train=4, extra_train=[bad])
    TT.write_base_vocab(tmp_path / "models/f5/F5TTS_v1_Base/vocab.txt")
    with pytest.raises(C.RecipeError, match="cannot be exported"):
        _prepare(tmp_path)
    summ = _prepare(tmp_path, max_skip_frac=0.5)
    assert summ["splits"]["train"]["n_items"] == 4
    for v in C.VARIANTS:
        rep = json.loads((tmp_path / f"data/processed/f5/{v}/export.json").read_text(encoding="utf-8"))
        assert rep["splits"]["train"]["skipped"] == [
            {"id": bad["id"], "reason": "text", "detail": "characters outside the F5 inventory: ['U+0035']"}]


def test_prepare_refuses_wrong_audio(tmp_path):
    TT.make_repo(tmp_path, n_train=3)
    TT.write_wav(tmp_path / "data/processed/feruza/wav24k/fz_train_001-01_0.wav", 1.2, sr=22050)
    TT.write_base_vocab(tmp_path / "models/f5/F5TTS_v1_Base/vocab.txt")
    with pytest.raises(C.RecipeError, match="audio_format_22050Hz"):
        _prepare(tmp_path)


def test_reference_rule_picks_the_median_rate_and_ties_by_id(tmp_path):
    def row(rid, samples, text):
        return {"id": rid, "audio_path": "x.wav", "duration": samples / 24000, "samples": samples,
                "strings": TX.f5_strings(text)}

    t = "bugun havo juda yaxshi."
    rows = [row("b", 24000 * 5, t), row("a", 24000 * 5, t), row("c", 24000 * 7, t), row("d", 24000 * 2, t)]
    good = {"text_norm": t, "asr_cer": 0.0, "clip_frac": 0.0, "snr_db": 35.0, "resegmented": False,
            "text_flags": [], "flags": []}
    recs = [{**good, "id": "a"}, {**good, "id": "b"}, {**good, "id": "c"}, {**good, "id": "d"}]
    (tmp_path / "x.wav").write_bytes(b"0")
    ref = PR.pick_reference(recs, rows, tmp_path)
    assert ref["id"] == "a"  # median rate is the 5 s clips'; tie between a and b -> smallest id
    recs[0]["asr_cer"] = 0.02
    recs[1]["resegmented"] = True
    assert PR.pick_reference(recs, rows, tmp_path)["id"] == "c"  # d is outside 4-8 s
    for r in recs:
        r["snr_db"] = 10.0
    with pytest.raises(C.RecipeError):
        PR.pick_reference(recs, rows, tmp_path)


# --------------------------------------------------------------------------------------------- durations

def test_upstream_reference_text_rule():
    assert TX.upstream_ref_text("salom dunyo.") == "salom dunyo.  "
    assert TX.upstream_ref_text("salom dunyo") == "salom dunyo.  "
    assert TX.upstream_ref_text("salom dunyo. ") == "salom dunyo.  "
    assert TX.upstream_ref_text("sa" + DOT + "lom.") == "sa" + DOT + "lom.  "


def test_fixed_total_frames_is_the_upstream_formula():
    ref, gen = "salom dunyo.  ", "bugun havo juda yaxshi."
    d = TX.fixed_total_frames(120000, ref, gen)
    ref_frames = 120000 // 256
    assert d["ref_frames"] == ref_frames == 468
    assert d["total_frames"] == ref_frames + int(ref_frames / len(ref.encode()) * len(gen.encode()) / 1.0)
    short = TX.fixed_total_frames(120000, ref, "ha.")  # < 10 bytes: speed * 0.3 (upstream issue #1331)
    assert short["local_speed"] == pytest.approx(0.3)
    assert short["total_frames"] == ref_frames + int(ref_frames / 14 * 3 / 0.3)
    with pytest.raises(C.RecipeError):
        TX.fixed_total_frames(0, ref, gen)


def test_asyl_gets_the_duration_of_a(tmp_path):
    ref = {"id": "r", "samples": 24000 * 5, "audio_sha256": "x", "text_norm": "salom dunyo."}
    items = [(f"u{i}", s) for i, s in enumerate(TT.EXAMPLE_SENTENCES)]
    plan = SY.plan_durations(items, ref)
    refs = SY.ref_strings(ref)
    for uid, text in items:
        a_rule = TX.fixed_total_frames(ref["samples"], refs["A"], TX.f5_string(text, "A"))
        assert plan["items"][uid] == a_rule
        # what F5's byte rule would give A+· with its own reference string (which holds `·` too): a different,
        # sentence-dependent length (a few % either way); the plan never uses it
        own = TX.fixed_total_frames(ref["samples"], refs["Asyl"], TX.f5_string(text, "Asyl"))["total_frames"]
        if DOT in TX.f5_string(text, "Asyl"):
            assert own != a_rule["total_frames"] and 0.8 < own / a_rule["total_frames"] < 1.25
    assert plan["sha256"] == TX.durations_sha256(plan["items"]) and plan["text_errors"] == {}
    assert "salom" not in json.dumps(plan)  # ids and numbers only
    # the same file drives both variants: frames are taken exactly as given
    f = tmp_path / "durations.json"
    f.write_text(json.dumps(plan), encoding="utf-8")
    assert SY.use_durations(f, plan)["items"] == plan["items"]
    bad = json.loads(json.dumps(plan))
    bad["items"]["u0"]["total_frames"] += 1
    f.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(C.RecipeError, match="differ"):
        SY.use_durations(f, plan)
    bad["rule"] = "ground truth"
    f.write_text(json.dumps(bad), encoding="utf-8")
    assert SY.use_durations(f, plan)["items"]["u0"]["total_frames"] == plan["items"]["u0"]["total_frames"] + 1
    other = json.loads(json.dumps(plan))
    other["ref"]["id"] = "another"
    f.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(C.RecipeError, match="reference"):
        SY.use_durations(f, plan)


def test_item_checks_guard_the_fixed_duration():
    refs = {"A": "salom dunyo.  ", "Asyl": "sa·lom dun·yo.  "}
    cmap = TX.char_map([" ", *TX.F5_INVENTORY[1:]])
    ok, err = SY._check_item("u", "kel·di".replace(DOT, ""), "Asyl", refs, {"total_frames": 900}, cmap, 30.0, 469)
    assert err is None and "".join(ok) == refs["Asyl"] + "kel" + DOT + "di"
    assert SY._check_item("u", "keldi", "A", refs, {"total_frames": 3000}, cmap, 30.0, 469)[1] == "too_long"
    # CFM.sample would raise a duration below max(len(text), cond_frames) + 1: refused, never changed
    assert SY._check_item("u", "keldi", "A", refs, {"total_frames": 469}, cmap, 30.0, 469)[1] == "duration_clamped"
    assert TX.effective_duration(900, 40, 469) == 900 and TX.effective_duration(400, 40, 469) == 470
    assert SY._check_item("u", "Keldi", "A", refs, {"total_frames": 900}, cmap, 30.0, 469)[1].startswith("text")
    assert SY._check_item("u", "keldi", "A", refs, None, cmap, 30.0, 469)[1] == "text"


def test_read_items_filters_selection_ids(tmp_path):
    texts = tmp_path / "val.jsonl"
    texts.write_text("".join(json.dumps({"id": f"v{i}", "text_norm": s}) + "\n"
                             for i, s in enumerate(TT.EXAMPLE_SENTENCES)), encoding="utf-8")
    ids = tmp_path / "ids.txt"
    ids.write_text("# selection\nv3\nv1\n\n", encoding="utf-8")
    assert [u for u, _ in SY.read_items(texts, ids)] == ["v1", "v3"]  # manifest order
    assert len(SY.read_items(texts)) == len(TT.EXAMPLE_SENTENCES)
    ids.write_text("v1\nmissing\n", encoding="utf-8")
    with pytest.raises(C.RecipeError, match="not in"):
        SY.read_items(texts, ids)


def test_durations_cli_once_for_both_variants(tmp_path, monkeypatch):
    TT.make_repo(tmp_path)
    TT.write_base_vocab(tmp_path / "models/f5/F5TTS_v1_Base/vocab.txt")
    _prepare(tmp_path)
    monkeypatch.setattr(RUN, "REPO_ROOT", tmp_path)
    texts = tmp_path / "eval.jsonl"
    texts.write_text("".join(json.dumps({"id": f"e{i}", "text_norm": s}) + "\n"
                             for i, s in enumerate(TT.EXAMPLE_SENTENCES)), encoding="utf-8")
    assert RUN.main(["durations", "--texts", str(texts), "--out", str(tmp_path / "d.json")]) == 0
    d = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    ref = SY.load_reference(tmp_path)
    assert d["ref"]["id"] == ref["id"] == "fz_train_000-01_0" and d["ref"]["samples"] == 4.5 * 24000
    assert d["items"] == SY.plan_durations(SY.read_items(texts), ref)["items"]
    assert SY.use_durations(tmp_path / "d.json", SY.plan_durations(SY.read_items(texts), ref))["sha256"] == d["sha256"]
    with pytest.raises(C.RecipeError, match="train"):
        SY.load_reference(tmp_path, "fz_dev_000-01_0")  # a reference must come from train


def test_utterance_seed_matches_matcha():
    from recipes.m4_matcha.synth import utterance_seed

    for uid in ("fz_test_001-01_0", "tts_eval_0001"):
        assert C.utterance_seed(1234, uid) == utterance_seed(1234, uid)


# --------------------------------------------------------------------------------------------- batching, budget

def test_dynamic_batches_pack_like_upstream():
    durs = [1.0, 4.0, 2.0, 4.0, 3.0, 0.5, 30.0]
    frames = {i: d * 24000 / 256 for i, d in enumerate(durs)}
    b = C.dynamic_batches(durs, frames_threshold=700, max_samples=3)
    # sorted by length: 5,0,2,4,1,3 (6 is 2812 frames > 700: dropped)
    assert b == [[5, 0, 2], [4, 1], [3]]
    assert all(sum(frames[i] for i in x) <= 700 for x in b) and all(len(x) <= 3 for x in b)
    # the over-long last item flushes [3] before the loop ends, so there is no residual batch to drop
    assert C.dynamic_batches(durs, 700, 3, drop_residual=True) == b
    assert C.dynamic_batches(durs[:-1], 700, 3, drop_residual=True) == [[5, 0, 2], [4, 1]]


def _smoke(variant: str, sec: float, frames: int = 30000, frames_full: float = 30000.0) -> dict:
    t = [0.0]
    timer = C.FrameStepTimer(warmup=2, clock=lambda: t[0])
    timer.fit_start()
    t[0] += 30.0
    for _ in range(6):
        timer.epoch_start()
        t[0] += 2.0
        for _ in range(5):
            timer.batch_start(40, frames=frames)
            t[0] += sec
            timer.batch_end()
    timer.fit_end()
    return {"kind": "smoke", "model": "f5tts_v1_base", "variant": variant, **timer.summary(),
            "save_snapshot_s": 20.0, "save_last_s": 40.0, "steps_per_epoch_full": 350,
            "padded_frames_per_batch_full": frames_full}


def test_budget_uses_the_slowest_variant():
    smokes = {"A": _smoke("A", 0.50), "Asyl": _smoke("Asyl", 0.52)}
    row = C.budget_row(smokes["A"], ckpt_every=5000, last_every=2000)
    assert row["sec_per_step"] == pytest.approx(0.5)
    assert row["epoch_overhead_s"] == pytest.approx(2.0)
    assert row["sec_per_step_effective"] == pytest.approx(0.5 + 2.0 / 350 + 20 / 5000 + 40 / 2000)
    plan = C.plan_budget(smokes, hours=15, ckpt_every=5000, last_every=2000)
    assert plan["slowest"] == "Asyl" and plan["max_steps"] % 5000 == 0 and plan["max_steps"] > 0
    eff = plan["slowest_sec_per_step_effective"]
    assert plan["max_steps"] == C.steps_for_budget(1 / eff, 15, 5000, 0.85, fixed_s=smokes["Asyl"]["startup_s"])
    assert plan["predicted_gpu_hours"] <= 15 * 0.85 + 1e-6
    with pytest.raises(C.RecipeError):
        C.budget_row({**smokes["A"], "model": "matcha"}, ckpt_every=5000, last_every=2000)
    with pytest.raises(C.RecipeError, match="batches per epoch"):
        C.budget_row({**smokes["A"], "steps_per_epoch_full": None}, ckpt_every=5000, last_every=2000)


def test_budget_cli_and_smoke_schema(tmp_path, capsys):
    paths = []
    for v, sec in (("A", 0.5), ("Asyl", 0.6)):
        s = {**_smoke(v, sec), "status": "completed", "steps_requested": 30, "steps_done": 30,
             "subset_minutes": 30, "subset_items": 120, "subset_seed": 20261126, "batch_frames": 38400,
             "max_samples": 64, "num_workers": 8, "precision": "bf16", "warmup": 100, "train_items_full": 15000,
             "loss_first10_mean": 1.0, "loss_last10_mean": 0.9, "finished_at": C.utc_now(), "skipped_updates": 0,
             "lane_memory": {"peak_vmdata_gib": 12.5, "limit_gib": C.LANE_COMMIT_LIMIT_GIB}}
        assert set(SMOKE_KEYS) <= set(s)
        p = tmp_path / f"smoke_{v}.json"
        p.write_text(json.dumps(s), encoding="utf-8")
        paths.append(str(p))
    assert RUN.main(["budget", "--smoke", *paths, "--hours", "15"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["slowest"].endswith("smoke_Asyl.json") and plan["max_steps"] % 5000 == 0
    assert set(plan["lane_vmdata_gib"].values()) == {12.5} and plan["lane_commit_limit_gib"] == 25.0


def test_frame_step_timer_times_the_same_batches_as_step_timer():
    """Frame batching: varying padded frames per batch; the frame fields cover exactly StepTimer's intervals."""
    sizes = [(64, 20000), (10, 38000), (20, 36000), (5, 30000)]  # (items, padded frames) per batch
    t = [0.0]
    base, ft = StepTimer(warmup=2, clock=lambda: t[0]), C.FrameStepTimer(warmup=2, clock=lambda: t[0])
    for timer in (base, ft):
        t[0] = 0.0
        timer.fit_start()
        for _ in range(3):
            timer.epoch_start()
            t[0] += 1.0
            for items, frames in sizes:
                if timer is ft:
                    timer.batch_start(items, frames=frames)
                else:
                    timer.batch_start(items)
                t[0] += frames * 1e-5  # compute proportional to padded frames
                timer.batch_end()
                t[0] += 0.01  # a fixed wait (data) between batches
        timer.fit_end()
    sb, sf = base.summary(), ft.summary()
    assert {k: sf[k] for k in sb} == sb  # the StepTimer fields are unchanged
    # StepTimer times compute only on the 64-item batch, the lightest one: not the step of a frame batch
    assert sb["compute_sec_per_step"] == pytest.approx(0.2)
    assert sf["compute_sec_per_frame"] == pytest.approx(1e-5)
    # intervals: each covers batch k-1 (compute + wait); the epoch's last batch is never in one
    timed = [36000] + [20000, 38000, 36000] * 2  # the first two global steps are the warmup
    assert sf["mean_padded_frames_timed"] == pytest.approx(sum(timed) / len(timed))
    assert sf["sec_per_frame"] == pytest.approx(sum(f * 1e-5 + 0.01 for f in timed) / sum(timed))
    assert sf["sec_per_frame"] > sf["compute_sec_per_frame"]  # the data wait shows frame-normalised


def test_padded_frames_per_batch():
    durs = [1.0, 4.0, 2.0, 4.0, 3.0, 0.5]
    batches = C.dynamic_batches(durs, 700, 3)
    assert batches == [[5, 0, 2], [4, 1], [3]]
    want = (3 * C.mel_frames(2.0) + 2 * C.mel_frames(4.0) + 1 * C.mel_frames(4.0)) / 3
    assert C.padded_frames_per_batch(durs, 700, 3) == pytest.approx(want)
    assert C.mel_frames(1.0) == 24000 // 256 + 1 and C.padded_frames_per_batch([], 700, 3) is None


def test_budget_scales_to_full_set_frames_and_charges_a_slow_loader():
    plain = C.budget_row(_smoke("A", 0.5), ckpt_every=5000, last_every=2000)
    assert plain["sec_per_step"] == pytest.approx(0.5) and plain["sec_per_step_basis"].startswith("sec_per_frame")
    # the subset's batches carry fewer padded frames than the full set's: the step is scaled up
    scaled = C.budget_row(_smoke("A", 0.5, frames=30000, frames_full=36000.0), ckpt_every=5000, last_every=2000)
    assert scaled["sec_per_step"] == pytest.approx(0.5 * 36000 / 30000)
    assert scaled["sec_per_step_subset"] == pytest.approx(0.5)
    assert scaled["sec_per_step_effective"] == pytest.approx(0.6 + 2.0 / 350 + 20 / 5000 + 40 / 2000)
    # workers slower than the GPU: the loader's rate is charged (the subset cannot show it)
    slow = {**_smoke("A", 0.5), "loader_probe": {"sec_per_batch": 0.8}}
    row = C.budget_row(slow, ckpt_every=5000, last_every=2000)
    assert row["sec_per_step"] == pytest.approx(0.8) and any("DATA-BOUND" in n for n in row["notes"])
    fast = C.budget_row({**_smoke("A", 0.5), "loader_probe": {"sec_per_batch": 0.1}}, ckpt_every=5000,
                        last_every=2000)
    assert fast["sec_per_step"] == pytest.approx(0.5) and not any("DATA-BOUND" in n for n in fast["notes"])
    # an older smoke.json without frame timing: unscaled, noted
    old = {k: v for k, v in _smoke("A", 0.5).items() if k not in ("sec_per_frame", "padded_frames_per_batch_full")}
    row = C.budget_row(old, ckpt_every=5000, last_every=2000)
    assert row["sec_per_step"] == pytest.approx(0.5) and any("unscaled" in n for n in row["notes"])
    over = C.budget_row({**_smoke("A", 0.5), "lane_memory": {"peak_vmdata_gib": 31.0}}, ckpt_every=5000,
                        last_every=2000)
    assert over["lane_vmdata_gib"] == 31.0 and any("D-023" in n for n in over["notes"])


def _fake_proc(root: Path, procs: dict[int, tuple[int, int, int]]) -> Path:
    """{pid: (ppid, VmData kB, VmRSS kB)} as /proc/<pid>/{stat,status}."""
    for pid, (ppid, data, rss) in procs.items():
        d = root / str(pid)
        d.mkdir(parents=True)
        (d / "stat").write_text(f"{pid} (py thon (x)) S {ppid} {pid} 0 0\n", encoding="ascii")
        (d / "status").write_text(f"Name:\tpython\nVmPeak:\t 99 kB\nVmData:\t {data} kB\nVmRSS:\t {rss} kB\n",
                                  encoding="ascii")
    (root / "self").mkdir()
    (root / "meminfo").write_text("Committed_AS: 1 kB\n", encoding="ascii")
    return root


def test_lane_memory_sums_the_process_tree(tmp_path):
    gib = 1024 ** 2
    proc = _fake_proc(tmp_path / "proc", {
        100: (1, 3 * gib, 2 * gib),                                      # the training process
        101: (100, gib // 2, gib // 4), 102: (100, gib // 2, gib // 4),  # two spawned workers
        103: (101, gib // 4, 0),                                         # a grandchild (e.g. a resource tracker)
        200: (1, 50 * gib, 50 * gib),                                    # another user's process: not this lane
    })
    m = C.lane_memory(100, proc=proc)
    assert m["n_processes"] == 4 and m["vmdata_gib"] == pytest.approx(4.25)
    assert m["main_vmdata_gib"] == pytest.approx(3.0) and m["max_child_vmdata_gib"] == pytest.approx(0.5)
    assert m["vmrss_gib"] == pytest.approx(2.5)
    assert C.lane_memory(999, proc=proc) == {} and C.lane_memory(100, proc=tmp_path / "none") == {}


def test_a_sentence_failing_in_one_variant_fails_in_both(tmp_path, monkeypatch):
    bad = "ha\u2014yo'q"  # clean text_norm for A, but the syllabifier refuses the dash inside the word
    TX.f5_string(bad, "A")
    with pytest.raises(ValueError):
        TX.f5_string(bad, "Asyl")
    ref = {"id": "r", "samples": 24000 * 5, "audio_sha256": "x", "text_norm": "salom dunyo."}
    items = [("ok", "salom dunyo."), ("bad", bad)]
    plan = SY.plan_durations(items, ref)
    assert set(plan["items"]) == {"ok"} and set(plan["text_errors"]) == {"bad"}
    # an A-only file (older rule) that gives `bad` a duration is refused
    old = json.loads(json.dumps(plan))
    old["items"]["bad"] = {"total_frames": 900}
    f = tmp_path / "old.json"
    f.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(C.RecipeError, match="fails in a variant"):
        SY.use_durations(f, plan)
    # the CLI writes the file but exits 1 unless the text errors are accepted
    TT.make_repo(tmp_path / "r")
    TT.write_base_vocab(tmp_path / "r/models/f5/F5TTS_v1_Base/vocab.txt")
    _prepare(tmp_path / "r")
    monkeypatch.setattr(RUN, "REPO_ROOT", tmp_path / "r")
    texts = tmp_path / "eval.jsonl"
    texts.write_text("".join(json.dumps({"id": u, "text_norm": t}) + "\n" for u, t in items), encoding="utf-8")
    out = tmp_path / "d.json"
    assert RUN.main(["durations", "--texts", str(texts), "--out", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["text_errors"] == {"bad": "ValueError"}
    assert RUN.main(["durations", "--texts", str(texts), "--out", str(out), "--allow-text-errors"]) == 0


def test_weights_have_no_default():
    ap = RUN.build_parser()
    for argv in (["synth", "--ckpt", "c.pt", "--texts", "t.jsonl", "--out", "o"], ["valloss", "--out", "o"]):
        with pytest.raises(SystemExit):
            ap.parse_args(argv)
        assert ap.parse_args([*argv, "--weights", "online"]).weights == "online"
        assert ap.parse_args([*argv, "--weights", "ema"]).weights == "ema"
    import inspect

    from recipes.m6_f5 import train as TR

    for fn in (SY.synthesize, TR.run_val_loss):
        assert inspect.signature(fn).parameters["weights"].default is inspect.Parameter.empty


# --------------------------------------------------------------------------------------------- run ids, loaders

def test_run_ids():
    assert C.run_id("A", 1) == "m6_f5_A_s1" and C.run_id("Asyl", 1) == "m6_f5_Asyl_s1"
    assert C.parse_run_id("m6_f5_Asyl_s1") == {"variant": "Asyl", "seed": 1}
    assert C.parse_run_id("m4_matcha_C_full_s1") is None
    for bad in (("B", 1), ("A", -1), ("A", True)):
        with pytest.raises(C.RecipeError):
            C.run_id(*bad)


def test_dataloader_rules_d023():
    assert C.loader_mp_kwargs(8) == {"multiprocessing_context": "spawn", "persistent_workers": True}
    assert C.loader_mp_kwargs(0) == {}
    assert C.check_workers(8) == 8 and C.check_workers(2, val=True) == 2
    for n, val in ((9, False), (3, True), (-1, False)):
        with pytest.raises(C.RecipeError):
            C.check_workers(n, val=val)
    assert C.DEFAULT_WORKERS <= C.MAX_WORKERS == 8 and C.MAX_VAL_WORKERS == 2


def test_warmup_rule():
    assert C.warmup_updates(100) == 100 and C.warmup_updates(15000) == 750


# --------------------------------------------------------------------------------------------- training pieces

def test_lr_schedule_is_planned_from_max_steps():
    import torch

    from recipes.m6_f5 import train as TR

    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-5)
    sch = TR.build_schedule(opt, warmup=10, total=50)
    lrs = []
    for _ in range(50):
        opt.step()
        sch.step()
        lrs.append(sch.get_last_lr()[0])
    assert lrs[9] == pytest.approx(1e-5) and lrs[4] == pytest.approx(5e-6, rel=1e-6)
    assert lrs[-1] == pytest.approx(1e-13, abs=1e-15) and all(a >= b for a, b in zip(lrs[9:], lrs[10:]))
    # resuming continues the same schedule, provided the optimizer state (its current lr) is restored first, as
    # train() and upstream Trainer.load_checkpoint do: the chainable LinearLR scales the optimizer's lr
    opt2 = torch.optim.AdamW([p], lr=1e-5)
    sch2 = TR.build_schedule(opt2, warmup=10, total=50)
    opt3 = torch.optim.AdamW([p], lr=1e-5)
    sch3 = TR.build_schedule(opt3, warmup=10, total=50)
    for _ in range(20):
        opt2.step()
        sch2.step()
    opt3.load_state_dict(opt2.state_dict())
    sch3.load_state_dict(sch2.state_dict())
    for _ in range(5):
        opt2.step()
        sch2.step()
        opt3.step()
        sch3.step()
    assert sch3.get_last_lr() == sch2.get_last_lr()
    with pytest.raises(C.RecipeError):
        TR.build_schedule(opt, warmup=50, total=50)


def test_config_hash_ignores_workers_and_intervals(tmp_path):
    from recipes.m6_f5 import train as TR

    cfg = TR.TrainConfig(out=tmp_path, variant="A", seed=1, max_steps=1000, train_dir=tmp_path, vocab_path=tmp_path)
    h = C.config_hash(TR.run_config(cfg, 100, 100), TR.CONFIG_HASH_EXCLUDE)
    for change in ({"num_workers": 2}, {"ckpt_every": 7}, {"last_every": 3}, {"log_every": 9}):
        cfg2 = TR.TrainConfig(**{**cfg.__dict__, **change})
        assert C.config_hash(TR.run_config(cfg2, 100, 100), TR.CONFIG_HASH_EXCLUDE) == h
    for change in ({"learning_rate": 2e-5}, {"max_steps": 2000}, {"precision": "fp16"}, {"batch_frames": 1000}):
        cfg2 = TR.TrainConfig(**{**cfg.__dict__, **change})
        assert C.config_hash(TR.run_config(cfg2, 100, 100), TR.CONFIG_HASH_EXCLUDE) != h
    assert set(TR.RESUME_KEYS) >= {"variant", "seed", "config_hash", "vocab_sha256", "pretrained_sha256"}


def test_run_json_facts_and_sessions(tmp_path):
    from recipes.m6_f5 import train as TR

    TT.make_repo(tmp_path)
    TT.write_base_vocab(tmp_path / "models/f5/F5TTS_v1_Base/vocab.txt")
    _prepare(tmp_path)
    tdir = PR.split_dir(tmp_path, "Asyl", "train")
    durations = json.loads((tdir / "duration.json").read_text(encoding="utf-8"))["duration"]
    out = tmp_path / "experiments/m6_f5_Asyl_s1"
    cfg = TR.TrainConfig(out=out, variant="Asyl", seed=1, max_steps=1000, train_dir=tdir, root=tmp_path,
                         vocab_path=PR.export_root(tmp_path) / "vocab.txt", pretrained=tmp_path / "pre.safetensors")
    conf = TR.run_config(cfg, len(durations), 100)
    chash = C.config_hash(conf, TR.CONFIG_HASH_EXCLUDE)
    facts = TR.static_facts(cfg, out=out, info={"f5_commit": C.F5_COMMIT, "f5_commit_verified": True},
                            durations=durations, conf=conf, chash=chash,
                            vocab_sha=C.sha256_file(cfg.vocab_path), pre_sha=None)
    rj = C.RunJson(out)
    rj.start_session(facts, {"start_step": 0, "resumed_from": None, "max_steps": 1000, "num_workers": 8})
    rj.finish_session("completed", end_step=1000, wall_s=1.0)
    data = json.loads((out / "run.json").read_text(encoding="utf-8"))
    for key in ("run_id", "model", "variant", "seed", "max_steps", "ckpt_every", "last_every", "config",
                "config_hash", "deviations_from_upstream", "train_dir", "train_arrow_sha256", "duration_sha256",
                "train_items", "train_hours", "vocab", "vocab_sha256", "pretrained", "pretrained_sha256", "f5",
                "git", "env_lock_sha256", "torch", "sessions", "gpu_hours", "steps", "status"):
        assert key in data, key
    assert data["run_id"] == "m6_f5_Asyl_s1" and data["train_items"] == 8 and data["steps"] == 1000
    assert data["train_dir"] == "data/processed/f5/Asyl/train" and data["status"] == "completed"
    assert data["env_lock_sha256"] == C.sha256_file(ROOT / "envs/f5/requirements.lock")
    assert data["license"] == C.DERIVED_LICENSE and "CC-BY-NC-4.0" in data["license"]
    assert "FeruzaSpeech" in data["license"] and "non-commercial" in data["license"]
    blob = json.dumps(data, ensure_ascii=False)
    assert "dunyo" not in blob and "maktabga" not in blob  # no transcript text
    changed = {**facts, "vocab_sha256": "0" * 64}
    assert C.check_resume_consistency(data, changed, TR.RESUME_KEYS) == ["vocab_sha256"]
    assert C.check_resume_consistency(data, {**facts, "num_workers": 2}, TR.RESUME_KEYS) == []


def test_resume_needs_model_last(tmp_path):
    from recipes.m6_f5 import train as TR

    d = tmp_path / "checkpoints"
    d.mkdir()
    assert TR.find_resume(d) is None
    (d / C.snapshot_name(5000)).write_bytes(b"x")
    with pytest.raises(C.RecipeError, match="no model_last.pt"):
        TR.find_resume(d)
    (d / C.LAST_CKPT).write_bytes(b"x")
    assert TR.find_resume(d).name == C.LAST_CKPT
    assert C.snapshot_checkpoints(d) == [(5000, d / "step=00005000.pt")]


# --------------------------------------------------------------------------------------------- CLI, download, env

def test_train_dry_run_reads_only_the_export(tmp_path, monkeypatch, capsys):
    TT.make_repo(tmp_path)
    TT.write_base_vocab(tmp_path / "models/f5/F5TTS_v1_Base/vocab.txt")
    monkeypatch.setattr(RUN, "REPO_ROOT", tmp_path)
    assert RUN.main(["train", "--variant", "Asyl", "--seed", "1", "--max-steps", "10", "--out",
                     str(tmp_path / "experiments/m6_f5_Asyl_s1"), "--dry-run"]) == 1  # not exported yet
    _prepare(tmp_path)
    before = sorted(p.as_posix() for p in tmp_path.rglob("*"))
    assert RUN.main(["train", "--variant", "Asyl", "--seed", "1", "--max-steps", "10", "--out",
                     str(tmp_path / "experiments/m6_f5_Asyl_s1"), "--dry-run"]) == 0
    assert sorted(p.as_posix() for p in tmp_path.rglob("*")) == before  # nothing written
    with pytest.raises(SystemExit):
        RUN.build_parser().parse_args(["train", "--variant", "C", "--seed", "1", "--max-steps", "1", "--out", "x"])


def test_dry_run_output(tmp_path, monkeypatch, capsys):
    TT.make_repo(tmp_path)
    TT.write_base_vocab(tmp_path / "models/f5/F5TTS_v1_Base/vocab.txt")
    _prepare(tmp_path)
    monkeypatch.setattr(RUN, "REPO_ROOT", tmp_path)
    capsys.readouterr()
    assert RUN.main(["train", "--variant", "A", "--seed", "1", "--max-steps", "10", "--out",
                     str(tmp_path / "experiments/m6_f5_A_s1"), "--dry-run"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["train_items"] == 8 and info["batches_per_epoch"] == 1 and info["resume_from"] is None
    assert info["warmup"] == 100 and info["run_id"] == "m6_f5_A_s1"


def test_download_verifies_pinned_files(tmp_path, monkeypatch):
    blob = b"pretend weights"
    import hashlib

    spec = {"fake": {"repo": "o/r", "revision": "0" * 40, "local_dir": "sub", "license": "MIT",
                     "files": {"d/w.bin": {"sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob)}}}}
    monkeypatch.setattr(DL, "WEIGHTS", spec)
    calls = []

    def good(repo, filename, revision, local_dir):
        calls.append((repo, filename, revision))
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
        return p

    if sys.platform == "win32":
        with pytest.raises(C.RecipeError, match="login node"):
            DL.download(tmp_path, downloader=good)
    rec = DL.download(tmp_path, downloader=good, allow_windows=True)
    assert calls == [("o/r", "d/w.bin", "0" * 40)] and rec["groups"]["fake"]["files"]["d/w.bin"]["verified"]
    DL.download(tmp_path, downloader=good, allow_windows=True)  # existing verified file: no second download
    assert len(calls) == 1
    (tmp_path / "sub/d/w.bin").write_bytes(b"tampered")
    with pytest.raises(C.RecipeError, match="remove it"):
        DL.download(tmp_path, downloader=good, allow_windows=True)
    (tmp_path / "sub/d/w.bin").unlink()

    def bad(repo, filename, revision, local_dir):
        p = Path(local_dir) / filename
        p.write_bytes(b"truncated")
        return p

    with pytest.raises(C.RecipeError, match="pinned"):
        DL.download(tmp_path, downloader=bad, allow_windows=True)
    assert not (tmp_path / "sub/d/w.bin").exists()


def test_pins_are_consistent():
    assert C.WEIGHTS["f5tts_v1_base"]["revision"] == "84e5a410d9cead4de2f847e7c9369a6440bdfaca"
    assert C.WEIGHTS["vocos_mel_24khz"]["revision"] == "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"
    assert PR.BASE_VOCAB_SHA256 == C.UPSTREAM_SHA256["data/Emilia_ZH_EN_pinyin/vocab.txt"]
    lines = C.F5_SHA_LIST.read_text(encoding="ascii").splitlines()
    table = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in lines}
    assert len(table) == len(lines) == 97
    for rel, sha in C.UPSTREAM_SHA256.items():
        assert table[rel] == sha, rel
    assert C.sha256_file(ROOT / "recipes/m6_f5/LICENSE.F5-TTS") == C.UPSTREAM_SHA256["LICENSE"]
    script = (ROOT / "envs/f5/setup_env.sh").read_text(encoding="utf-8")
    assert C.F5_COMMIT in script and "f5tts_e37d184.sha256" in script and "--no-deps" in script
    assert "multiprocessing_context" not in script


def test_setup_env_script_parses():
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash not found")
    r = subprocess.run([bash, "-n", str(ROOT / "envs/f5/setup_env.sh")], capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 0, r.stderr
