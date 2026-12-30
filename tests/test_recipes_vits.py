"""Tests of recipes/m3m5_vits and third_party/finetune_hf_vits that need no transformers, no GPU, no weights.

Text path (lat2cyr coverage against the MMS vocab), dataset preparation from a tiny synthetic manifest, config
identity between the two inits, checkpoint / resume detection, run.json facts, smoke.json -> budget, the MAS port,
the DataLoader rules of D-023, provenance of the copied files and the environment pins. The real model is exercised
by tests/test_recipes_vits_integration.py (envs/vits). Sentences are our own, never FeruzaSpeech text.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.m3m5_vits import budget as B  # noqa: E402
from recipes.m3m5_vits import checkpoints as CK  # noqa: E402
from recipes.m3m5_vits import mas  # noqa: E402
from recipes.m3m5_vits import pins  # noqa: E402
from recipes.m3m5_vits import plan as PL  # noqa: E402
from recipes.m3m5_vits import prepare as PR  # noqa: E402
from recipes.m3m5_vits import text as TX  # noqa: E402
from recipes.m3m5_vits.testing import TINY_TRAIN, make_repo, write_wav16k  # noqa: E402
from recipes.m4_matcha import common as C  # noqa: E402
from recipes.m4_matcha.testing import EXAMPLE_SENTENCES  # noqa: E402

FT = ROOT / "third_party" / "finetune_hf_vits"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------------------------- pins / vocab fixture

def test_embedded_mms_files_are_byte_identical_to_the_pinned_ones():
    for name, obj in pins.TOKENIZER_FILES.items():
        data = pins.hf_json_bytes(obj)
        assert (len(data), sha(data)) == pins.MMS_HF_FILES[name], name
    data = pins.hf_json_bytes(pins.MMS_CONFIG)
    assert (len(data), sha(data)) == pins.MMS_HF_FILES["config.json"]


def test_mms_vocab_fixture():
    v = pins.MMS_VOCAB
    assert len(v) == 45 and sorted(v.values()) == list(range(45)) and v["|"] == 0 and v[" "] == 44
    letters = [c for c in v if c.isalpha()]
    assert len(letters) == 34 and all(c == c.lower() for c in letters)
    assert not {"ц", "щ", "ы", "'", "-", ",", ".", "?", "!", ":", ";", "7", "8", "9"} & set(v)
    assert {"\u2013", "\u2014"} <= set(v)
    # the same 45 lines, same order, as full_models/uzb-script_cyrillic/vocab.txt (pinned sha256)
    vocab_txt = "".join(c + "\n" for c, _ in sorted(v.items(), key=lambda kv: kv[1])).encode("utf-8")
    assert sha(vocab_txt) == pins.MMS_FULL_FILES[f"{pins.MMS_FULL_SUBDIR}/vocab.txt"][1]


def test_run_ids_and_init_dirs():
    assert pins.run_id("mms", 1) == "m5_mms_ft_s1" and pins.run_id("scratch", 1) == "m3_vits_scratch_s1"
    assert pins.init_dir("mms", 3) == Path("models/m3m5_vits/init_mms")
    assert pins.init_dir("scratch", 3) == Path("models/m3m5_vits/init_scratch_s3")
    with pytest.raises(ValueError):
        pins.run_id("other", 1)


# --------------------------------------------------------------------------------------------- text path

@pytest.mark.parametrize("latin,cyr", [
    ("salom, dunyo.", "салом дунё"),
    ("ota-ona farzandini sevadi.", "ота она фарзандини севади"),
    ("ma'no — bilan", "маъно — билан"),
    ("yo'l bo'ldi", "йўл бўлди"),
    ("ertaga yomg'ir yog'adimi?", "эртага ёмғир ёғадими"),
    ("s'hob tsex obyekt", "сҳоб тсех обьект"),
    ("choy issiq: non; yangi!", "чой иссиқ нон янги"),
])
def test_mms_text(latin, cyr):
    res = TX.check(latin)
    assert res.ok and res.text == cyr and TX.mms_text(latin) == cyr
    assert len(res.ids) == 2 * len(cyr) + 1 and res.ids[::2] == [0] * (len(cyr) + 1)
    assert all(0 <= i < 45 for i in res.ids) and TX.decode(res.ids) == cyr


def test_hyphen_and_punctuation_are_spaces_and_counted():
    res = TX.check("ota-ona, aka-uka.")
    assert res.text == "ота она ака ука" and res.dropped == {"-": 2, ",": 1, ".": 1}


@pytest.mark.parametrize("latin,bad", [("'salom'", ["'"]), ("yil 2026", ["0", "2", "6"]), ("wi-fi ç", ["ç"])])
def test_out_of_vocab_characters_are_reported(latin, bad):
    res = TX.check(latin)
    assert not res.ok and res.bad_chars == bad and res.ids == []


def test_lat2cyr_covers_the_mms_vocab():
    """Every Latin unit of text_norm in every 3-gram context, with word edges and hyphens: lat2cyr's output is in
    the MMS vocab apart from the hyphen and punctuation (which mms_text turns into spaces) and an apostrophe at a
    word edge (a quote mark, reported)."""
    units = ["a", "b", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v",
             "x", "y", "z", "o'", "g'", "sh", "ch", "ng", "'"]
    seen = set()
    for a in units:
        for b in units:
            for c in units:
                w = a + b + c
                res = TX.check(f"{w} {w}-{w}, {w}.")
                seen.update(res.text)
                if res.bad_chars:
                    assert res.bad_chars == ["'"], (w, res.bad_chars)
                    assert w.startswith("'") or w.endswith("'") or "''" in w, w
    assert seen - {"'"} <= TX.ALLOWED
    assert {"ц", "щ", "ы"}.isdisjoint(seen)
    for s in EXAMPLE_SENTENCES:
        assert TX.check(s).ok, s


def test_text_rule_provenance():
    prov = TX.rule_provenance(ROOT)
    assert prov["rule"] == TX.TEXT_RULE and re.fullmatch(r"[0-9a-f]{64}", prov["frontend/translit.py"])


# --------------------------------------------------------------------------------------------- prepare

@pytest.fixture()
def cfg():
    return PL.load_train_config(**TINY_TRAIN)


def test_prepare_tiny_manifest(tmp_path, cfg):
    make_repo(tmp_path, n_train=5, n_val=2)
    info = PR.prepare(tmp_path, cfg)
    out = tmp_path / pins.PREP_DIR
    rows = PR.read_index(out / "train.jsonl")
    assert info["train_items"] == 5 and info["val_items"] == 2 and len(rows) == 5
    r = rows[0]
    assert set(r) == {"id", "audio", "n_samples", "duration", "n_ids", "input_ids"}
    assert r["audio"].endswith(f"wav16k/{r['id']}.wav") and r["n_samples"] == round(1.2 * 16000)
    assert r["input_ids"] == TX.check(EXAMPLE_SENTENCES[0]).ids and r["n_ids"] == len(r["input_ids"])
    assert info["train_index_sha256"] == C.sha256_file(out / "train.jsonl")
    assert info["manifests"]["train"]["sha256"] == C.sha256_file(tmp_path / "data/manifests/feruza_train.jsonl")
    # no transcript text anywhere in the outputs (only ids)
    blob = (out / "prepare.json").read_text(encoding="utf-8") + (out / "train.jsonl").read_text(encoding="utf-8")
    for s in EXAMPLE_SENTENCES[:5]:
        for w in s.split():
            assert w.strip(",.?") not in blob and TX.mms_text(w) not in blob
    # rerun: unchanged files are not rewritten; load_prepared detects tampering
    mtime = (out / "train.jsonl").stat().st_mtime_ns
    PR.prepare(tmp_path, cfg)
    assert (out / "train.jsonl").stat().st_mtime_ns == mtime
    assert PR.load_prepared(tmp_path)["train_items"] == 5
    (out / "val.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(C.RecipeError, match="differs from prepare.json"):
        PR.load_prepared(tmp_path)


def test_prepare_refuses_out_of_vocab_text_unless_allowed(tmp_path, cfg):
    bad = {"id": "fz_train_900-01_0", "audio_16k": "data/processed/feruza/wav16k/x.wav", "duration": 1.2,
           "text_norm": "yil 2026 'salom'"}
    write_wav16k(tmp_path / bad["audio_16k"], 1.2)
    make_repo(tmp_path, n_train=9, n_val=2, extra_train=[bad])
    with pytest.raises(C.RecipeError, match="outside the MMS vocab") as e:
        PR.prepare(tmp_path, cfg)
    assert "fz_train_900-01_0" in str(e.value) and "U+0027" in str(e.value)
    info = PR.prepare(tmp_path, cfg, max_reject_frac=0.2)
    assert info["train_items"] == 9 and info["reports"]["train"]["rejected"] == {"oov": ["fz_train_900-01_0"]}
    assert info["reports"]["train"]["oov_char_counts"] == {"U+0027 '": 2, "U+0030 0": 1, "U+0032 2": 2,
                                                           "U+0036 6": 1}


def test_prepare_filters_and_audio_checks(tmp_path, cfg):
    def rec(rid, seconds, text="salom dunyo.", **wav):
        rel = f"data/processed/feruza/wav16k/{rid}.wav"
        write_wav16k(tmp_path / rel, seconds, **wav)
        return {"id": rid, "audio_16k": rel, "duration": seconds, "text_norm": text}

    extra = [rec("short", 0.5), rec("long", 21.0), rec("toolong_text", 2.0, " ".join(["salom dunyo"] * 60)),
             rec("sr22k", 1.2, sr=22050), rec("stereo", 1.2, channels=2),
             {"id": "missing", "audio_16k": "data/processed/feruza/wav16k/missing.wav", "duration": 1.0,
              "text_norm": "salom"}]
    make_repo(tmp_path, n_train=3, n_val=2, extra_train=extra)
    with pytest.raises(C.RecipeError, match="rejected"):
        PR.prepare(tmp_path, cfg)
    info = PR.prepare(tmp_path, cfg, max_reject_frac=0.5)
    rep = info["reports"]["train"]
    assert rep["dropped"] == {"too_short": ["short"], "too_long": ["long"], "too_many_tokens": ["toolong_text"]}
    assert rep["rejected"] == {"audio_missing": ["missing"], "audio_format": ["sr22k", "stereo"]}
    assert info["train_items"] == 3 and info["filters"]["max_tokens"] == cfg.max_tokens


def test_ensure_prepared_rebuilds_when_filters_change(tmp_path, cfg):
    make_repo(tmp_path, n_train=3, n_val=2)
    a = PR.ensure_prepared(tmp_path, cfg)
    assert PR.ensure_prepared(tmp_path, cfg)["created_at"] == a["created_at"]
    b = PR.ensure_prepared(tmp_path, PL.load_train_config(**{**TINY_TRAIN, "max_tokens": 900}))
    assert b["filters"]["max_tokens"] == 900
    assert not (tmp_path / pins.PREP_DIR / ".prepare.lock").exists()


def test_dir_lock_waits_and_times_out(tmp_path):
    lock = tmp_path / ".x.lock"
    with PR.dir_lock(lock):
        assert lock.is_dir()
        with pytest.raises(C.RecipeError, match="timed out"):
            with PR.dir_lock(lock, timeout_s=0.2, poll_s=0.05):
                pass
    assert not lock.exists()


# --------------------------------------------------------------------------------------------- config identity

def _plans(tmp_path, **kw):
    mcfg, tcfg = PL.load_model_config(), PL.load_train_config()
    return [PL.RunPlan(init=init, seed=1, max_steps=1000, out=tmp_path / pins.run_id(init, 1), train=tcfg,
                       model_config=mcfg, **kw) for init in pins.INITS]


def test_the_two_runs_differ_only_in_the_init(tmp_path):
    prep = {"train_index_sha256": "a" * 64, "val_index_sha256": "b" * 64, "train_items": 10, "train_hours": 1.0}
    facts = []
    for p in _plans(tmp_path):
        facts.append(PL.static_facts(p, prep=prep, init_info={"weights_sha256": f"w-{p.init}", "init": p.init}))
    a, b = facts
    differ = {k for k in a if a[k] != b[k]}
    assert differ == {"run_id", "track", "init", "init_dir", "init_weights_sha256", "init_info"}
    assert a["config_hash"] == b["config_hash"] and a["model_config_sha256"] == b["model_config_sha256"]
    assert set(PL.RESUME_KEYS) <= set(a)


def test_model_config_is_the_mms_config_plus_training_fields():
    m = PL.load_model_config()
    arch = {k: v for k, v in pins.MMS_CONFIG.items() if k not in pins.CONFIG_META_KEYS}
    assert {k for k in arch if arch[k] != m[k]} == {"layerdrop"} and m["layerdrop"] == 0.0
    extra = set(m) - set(arch)
    assert extra == {"discriminator_kernel_size", "discriminator_stride", "discriminator_periods",
                     "discriminator_period_channels", "discriminator_scale_channels", "segment_size", "hop_length"}
    assert m["segment_size"] == 8192 and m["hop_length"] == 256 and m["sampling_rate"] == 16000
    # the finetune-hf-vits VitsConfig defaults of the training fields (configuration_vits.py)
    src = (FT / "configuration_vits.py").read_text(encoding="utf-8")
    for key in sorted(extra):
        assert re.search(rf"\b{key}={re.escape(json.dumps(m[key]).replace(' ', ''))}".replace("\\,", ","),
                         src.replace(" ", "")), key


def test_train_config_values_and_hash():
    t = PL.load_train_config()
    assert (t.learning_rate, t.adam_beta1, t.adam_beta2, t.adam_epsilon, t.lr_decay, t.batch_size, t.fp16) == \
        (2e-4, 0.8, 0.99, 1e-9, 0.999875, 64, True)
    assert (t.weight_mel, t.weight_kl, t.weight_disc, t.weight_gen, t.weight_fmaps, t.weight_duration) == \
        (45.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    assert t.max_grad_norm is None and t.max_tokens == 1000 and t.max_duration_s == 20.5
    mcfg = PL.load_model_config()
    base = PL.RunPlan(init="mms", seed=1, max_steps=10, out=Path("x"), train=t, model_config=mcfg)
    budget = PL.RunPlan(init="scratch", seed=1, max_steps=99999, out=Path("y"), train=t, model_config=mcfg,
                        ckpt_every=10000, num_workers=8, keep_full=5)
    assert PL.config_hash(base) == PL.config_hash(budget)  # paths, budget, workers and init are not in the hash
    bs32 = PL.RunPlan(init="mms", seed=1, max_steps=10, out=Path("x"), train=PL.load_train_config(batch_size=32),
                      model_config=mcfg, cli_overrides={"batch_size": 32})
    assert PL.config_hash(bs32) != PL.config_hash(base)
    assert any("batch_size=32" in d for d in PL.deviations(bs32))
    with pytest.raises(C.RecipeError, match="unknown keys"):
        bad = Path(__file__).with_name("_bad_cfg.json")
        try:
            bad.write_text(json.dumps({"learning_rate": 1e-3, "warmup": 3}), encoding="utf-8")
            PL.load_train_config(bad)
        finally:
            bad.unlink()


def test_step_grid_and_ckpt_every_resume_key(tmp_path):
    t, m = PL.load_train_config(), PL.load_model_config()

    def plan(max_steps, ckpt_every):
        return PL.RunPlan(init="scratch", seed=1, max_steps=max_steps, out=tmp_path / "r", train=t, model_config=m,
                          ckpt_every=ckpt_every)

    PL.check_step_grid(plan(200_000, 2500))
    with pytest.raises(C.RecipeError, match="not a multiple of --ckpt-every"):
        PL.check_step_grid(plan(200_001, 2500))
    # the checkpoint grid is the PREREG 4 candidate set: a resumed job may not change it
    assert "ckpt_every" in PL.RESUME_KEYS
    prep = {"train_index_sha256": "a" * 64, "val_index_sha256": "b" * 64}
    a = PL.static_facts(plan(10000, 2500), prep=prep, init_info={"weights_sha256": "w"})
    b = PL.static_facts(plan(10000, 5000), prep=prep, init_info={"weights_sha256": "w"})
    assert C.check_resume_consistency(a, b, PL.RESUME_KEYS) == ["ckpt_every"]
    assert a["config_hash"] == b["config_hash"]


def test_worker_limits_of_d023(tmp_path):
    t, m = PL.load_train_config(), PL.load_model_config()
    with pytest.raises(C.RecipeError, match="D-023"):
        PL.RunPlan(init="mms", seed=1, max_steps=1, out=tmp_path, train=t, model_config=m, num_workers=9)
    with pytest.raises(C.RecipeError, match="D-023"):
        PL.RunPlan(init="mms", seed=1, max_steps=1, out=tmp_path, train=t, model_config=m, val_workers=3)
    assert PL.RunPlan(init="mms", seed=1, max_steps=1, out=tmp_path, train=t, model_config=m).num_workers == 4


# --------------------------------------------------------------------------------------------- checkpoints / resume

def _ckpt(d: Path, step: int, *, resumable=True, complete=True, extra_missing=False, on_interval=None):
    tmp = d / f".checkpoint-{step}.tmp1"
    tmp.mkdir(parents=True)
    for name in CK.WEIGHTS + CK.SIDE_FILES + (CK.RESUME_ONLY if resumable else ()):
        (tmp / name).write_bytes(b"x" * 10)
    state = {"global_step": step, "resumable": resumable}
    if on_interval is not None:
        state["on_interval"] = on_interval
    final = CK.finalize(tmp, d / CK.ckpt_name(step), state)
    if not complete:
        (final / CK.STATE).unlink()
    if extra_missing:
        (final / "optimizer.pt").unlink()
    return final


def test_resume_detection(tmp_path):
    d = tmp_path / "checkpoints"
    assert CK.resume_point(d) is None
    _ckpt(d, 5000)
    _ckpt(d, 10000)
    _ckpt(d, 15000, complete=False)       # torn: no state.json
    _ckpt(d, 20000, extra_missing=True)   # a listed file is gone
    (d / ".checkpoint-25000.tmp77").mkdir()
    assert CK.resume_point(d) == (10000, d / "checkpoint-10000")
    assert [s for s, _ in CK.synthesizable(d)] == [5000, 10000]
    assert CK.clean_tmp(d) == [".checkpoint-25000.tmp77"]
    (d / "checkpoint-10000" / "model.safetensors").write_bytes(b"short")  # size changed
    assert CK.resume_point(d) == (5000, d / "checkpoint-5000")


def test_prune_keeps_weights_of_every_checkpoint(tmp_path):
    d = tmp_path / "checkpoints"
    for s in (2, 4, 6, 8):
        _ckpt(d, s)
    assert CK.prune(d, 2) == ["checkpoint-2", "checkpoint-4"]
    assert CK.resume_point(d)[0] == 8
    assert [s for s, _ in CK.synthesizable(d)] == [2, 4, 6, 8]
    st = CK.read_state(d / "checkpoint-2")
    assert st["pruned"] and not st["resumable"] and not (d / "checkpoint-2" / "optimizer.pt").exists()
    assert (d / "checkpoint-2" / "model.safetensors").exists() and (d / "checkpoint-2" / "config.json").exists()
    assert CK.prune(d, 2) == []


def test_off_grid_stop_checkpoints_are_resume_points_only(tmp_path):
    """PREREG 4 selects among checkpoints at fixed step intervals: a SIGTERM checkpoint between two grid steps must
    not become a candidate (eval/select.py's vits layout and `synth --run` both read `synthesizable`)."""
    d = tmp_path / "checkpoints"
    _ckpt(d, 2500, on_interval=True)
    _ckpt(d, 3100, on_interval=False)     # job killed at step 3100
    assert CK.resume_point(d)[0] == 3100
    assert [s for s, _ in CK.synthesizable(d)] == [2500]
    assert [s for s, _ in CK.synthesizable(d, include_off_interval=True)] == [2500, 3100]
    assert CK.prune(d, 2) == []
    _ckpt(d, 5000, on_interval=True)
    assert CK.prune(d, 2) == ["checkpoint-2500"]          # grid folder: weights kept
    _ckpt(d, 7500, on_interval=True)
    assert CK.prune(d, 2) == ["checkpoint-3100"]          # superseded off-grid folder: deleted
    assert not (d / "checkpoint-3100").exists() and not list(d.glob(".checkpoint-*"))
    assert [s for s, _ in CK.synthesizable(d, include_off_interval=True)] == [2500, 5000, 7500]
    assert CK.resume_point(d)[0] == 7500


def test_prune_rewrites_state_before_deleting(tmp_path, monkeypatch):
    """A crash in the middle of pruning leaves extra files, never a state.json that lists missing ones (that
    folder would silently drop out of the selection candidates)."""
    d = tmp_path / "checkpoints"
    for s in (2, 4, 6):
        _ckpt(d, s)
    real_unlink = Path.unlink

    def crash(self, missing_ok=False):
        if self.name == "optimizer.pt":
            raise OSError("killed while pruning")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", crash)
    with pytest.raises(OSError, match="killed"):
        CK.prune(d, 2)
    st = CK.read_state(d / "checkpoint-2")
    assert st["pruned"] and not st["resumable"] and CK.is_complete(d / "checkpoint-2", st)
    assert [s for s, _ in CK.synthesizable(d)] == [2, 4, 6]


def test_run_json_sessions_and_resume_keys(tmp_path):
    prep = {"train_index_sha256": "a" * 64, "val_index_sha256": "b" * 64}
    p_mms, _ = _plans(tmp_path)
    facts = PL.static_facts(p_mms, prep=prep, init_info={"weights_sha256": "w"})
    rj = C.RunJson(tmp_path / "run")
    rj.start_session(facts, {"start_step": 0})
    rj.finish_session("interrupted", end_step=500)
    rj2 = C.RunJson(tmp_path / "run")
    assert C.check_resume_consistency(rj2.data, facts, PL.RESUME_KEYS) == []
    changed = {**facts, "train_index_sha256": "c" * 64, "init_weights_sha256": "v"}
    assert C.check_resume_consistency(rj2.data, changed, PL.RESUME_KEYS) == ["train_index_sha256",
                                                                            "init_weights_sha256"]
    data = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert data["steps"] == 500 and data["sessions"][0]["status"] == "interrupted" and data["model"] == "vits"
    assert data["deviations_from_upstream"] and data["rq"] == "RQ2"


# --------------------------------------------------------------------------------------------- smoke.json / budget

def _smoke(**kw):
    s = {"model": "vits", "init": "mms", "sec_per_step": 0.5, "step_intervals_timed": 300, "epoch_overhead_s": 4.0,
         "val_sec_per_item": 0.2, "startup_s": 60.0, "batch_size": 64, "train_items_full": 15000,
         "val_items_full": 25, "val_every_steps_full": 2000}
    s.update(kw)
    return s


def test_budget_row_math():
    row = B.vits_budget_row(_smoke())
    spe = -(-15000 // 64)
    assert row["steps_per_epoch"] == spe == 235
    assert row["sec_per_step_effective"] == pytest.approx(0.5 + 4.0 / spe + 0.2 * 25 / 2000)
    res = B.budget({"a": _smoke(), "b": _smoke(sec_per_step=0.6, init="scratch")}, hours=8, ckpt_every=5000)
    assert res["slowest"] == "b"
    eff = res["slowest_sec_per_step_effective"]
    assert res["max_steps"] == C.steps_for_budget(1 / eff, 8, 5000, 0.85, fixed_s=60.0)
    assert res["max_steps"] % 5000 == 0
    assert res["predicted_gpu_hours"] <= 8


def test_budget_counts_checkpoint_validations_and_the_loader():
    assert B.val_interval(2000, None) == 2000 and B.val_interval(2500, 2500) == 2500
    assert B.val_interval(2000, 2500) == pytest.approx(1 / (1 / 2000 + 1 / 2500 - 1 / 10000))  # 2000, 2500, 4000, ...
    row = B.vits_budget_row(_smoke(), ckpt_every=2500)
    assert row["sec_per_step_effective"] == pytest.approx(0.5 + 4.0 / 235 + 0.2 * 25 / B.val_interval(2000, 2500))
    assert any("no DataLoader probe" in n for n in row["notes"])
    fast = B.vits_budget_row(_smoke(loader_probe={"ok": True, "sec_per_batch": 0.1}), ckpt_every=2500)
    assert fast["sec_per_step_used"] == 0.5 and fast["loader_sec_per_batch"] == 0.1
    slow = B.vits_budget_row(_smoke(loader_probe={"ok": True, "sec_per_batch": 0.8}), ckpt_every=2500)
    assert slow["sec_per_step_used"] == 0.8 and any("data-loading bound" in n for n in slow["notes"])
    assert slow["sec_per_step_effective"] == pytest.approx(row["sec_per_step_effective"] + 0.3)
    failed = B.vits_budget_row(_smoke(loader_probe={"ok": False, "error": "x"}), ckpt_every=2500)
    assert failed["sec_per_step_used"] == 0.5


def test_budget_rejects_other_smokes():
    with pytest.raises(C.RecipeError, match="not a VITS"):
        B.vits_budget_row({"model": "matcha", "sec_per_step": 1.0, "step_intervals_timed": 3})
    with pytest.raises(C.RecipeError, match="timing model"):
        B.vits_budget_row(_smoke(sec_per_step=None))
    with pytest.raises(C.RecipeError, match="training items"):
        B.vits_budget_row(_smoke(train_items_full=None))


def test_smoke_summary_schema_from_a_step_timer():
    """smoke.json as train.smoke_summary assembles it from a StepTimer run (torch-free parts)."""
    from recipes.m3m5_vits import train as TR

    clk = [0.0]
    timer = C.StepTimer(warmup=2, clock=lambda: clk[0])
    timer.fit_start()
    for e in range(6):
        timer.epoch_start()
        clk[0] += 1.0
        for k in range(3):
            timer.batch_start(64 if k < 2 else 10)
            clk[0] += 0.5
            timer.batch_end()
        if e % 2:
            timer.validation(seconds=2.0, items=25)
            clk[0] += 2.0
    timer.fit_end()
    plan = _plans(Path("."))[0]
    steps_log = [{"step": k + 1, "loss_mel": 1.0, "loss_kl": 4.0 - k / 9, "loss_disc": 2.0, "grad_norm_g": 3.0}
                 for k in range(18)]
    steps_log[17] = {**steps_log[17], "grad_norm_g": float("inf")}
    s = TR.smoke_summary(init="mms", timing=timer.summary(), plan=plan, res={"status": "completed", "steps": 18},
                         subset={"subset_items": 190}, prep={"train_items": 15000}, steps_log=steps_log)
    for key in ("sec_per_step", "step_intervals_timed", "epoch_overhead_s", "val_sec_per_item", "startup_s",
                "train_items_full", "val_items_full", "val_every_steps_full", "batch_size", "model",
                "loss_kl_first10_mean", "loss_kl_last10_mean", "loss_trajectory"):
        assert key in s, key
    assert s["loss_kl_first10_mean"] > s["loss_kl_last10_mean"]
    traj = s["loss_trajectory"]
    assert len(traj) == 18 and traj[0]["step_first"] == 1 and traj[-1]["grad_norm_g_nonfinite"] == 1
    assert len(TR.loss_trajectory(steps_log * 10, points=20)) == 20
    assert s["sec_per_step"] == pytest.approx(0.5) and s["val_sec_per_item"] == pytest.approx(0.08)
    row = B.vits_budget_row(s)
    assert row["sec_per_step_effective"] > 0.5 and s["steps_per_epoch_full"] == 235


def test_budget_cli(tmp_path, capsys):
    from recipes.m3m5_vits import run

    p = tmp_path / "smoke.json"
    p.write_text(json.dumps(_smoke()), encoding="utf-8")
    assert run.main(["budget", "--smoke", str(p), "--hours", "55", "--ckpt-every", "5000"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["max_steps"] % 5000 == 0 and out["hours"] == 55


# --------------------------------------------------------------------------------------------- MAS

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_numpy_mas_equals_vits_core_port(seed):
    assert mas.self_check("numpy", cases=60, seed=seed)["mas_self_check"] == "60/60 identical to the core.pyx port"


def test_maximum_path_wrapper_layout():
    torch = pytest.importorskip("torch")
    name, fn = mas.select("numpy", timed=True)
    neg = torch.randn(2, 12, 5)
    mask = torch.ones(2, 12, 5)
    mask[1, 9:, :] = 0
    mask[1, :, 4:] = 0
    path = fn(neg, mask)
    assert name == "numpy" and path.shape == neg.shape and path.dtype == neg.dtype
    assert torch.equal(path[0].sum(1), torch.ones(12))          # every frame aligned to one token
    assert torch.equal(path[1, :9].sum(1), torch.ones(9)) and path[1, 9:].sum() == 0 and path[1, :, 4:].sum() == 0
    assert (path[0].sum(0) >= 1).all()                          # every token gets a frame
    assert fn.summary()["mas_calls"] == 1


# --------------------------------------------------------------------------------------------- data (torch only)

def test_epoch_sampler_is_seeded_and_skips():
    pytest.importorskip("torch")
    from recipes.m3m5_vits import data as D

    s = D.EpochBatchSampler(10, 4, seed=1)
    s.set_epoch(0)
    e0 = list(s)
    assert [len(b) for b in e0] == [4, 4, 2] and sorted(sum(e0, [])) == list(range(10)) and len(s) == 3
    s.set_epoch(1)
    e1 = list(s)
    assert e1 != e0
    s.set_epoch(1, skip=2)
    assert list(s) == e1[2:] and len(s) == 1
    s2 = D.EpochBatchSampler(10, 4, seed=1)
    s2.set_epoch(1)
    assert list(s2) == e1
    with pytest.raises(ValueError):
        s.set_epoch(0, skip=3)


def test_loader_settings_follow_d023(monkeypatch):
    pytest.importorskip("torch")
    from recipes.m3m5_vits import data as D

    assert D.loader_mp_kwargs(0) == {}
    assert D.loader_mp_kwargs(4) == {"multiprocessing_context": "spawn", "persistent_workers": True}
    monkeypatch.setenv("UZTTS_LOADER_MP", "fork")
    assert D.loader_mp_kwargs(4) == {}


def test_dataset_and_collate(tmp_path, cfg):
    torch = pytest.importorskip("torch")
    from recipes.m3m5_vits import data as D
    from recipes.m4_matcha.testing import slaney_mel

    make_repo(tmp_path, n_train=3, n_val=2)
    PR.prepare(tmp_path, cfg)
    rows = PR.read_index(tmp_path / pins.PREP_DIR / "train.jsonl")
    mel = slaney_mel(sr=16000, n_fft=1024, n_mels=80).T  # [513, 80] like VitsFeatureExtractor.mel_filters
    ds = D.VitsIndexDataset(rows, tmp_path, mel)
    items = [ds[i] for i in range(3)]
    frames = [r["n_samples"] // 256 for r in rows]
    assert items[0]["labels"].shape == (513, frames[0])
    assert items[0]["mel_scaled_input_features"].shape == (80, frames[0])
    b = D.collate(items)
    n_ids = [r["n_ids"] for r in rows]
    assert b["input_ids"].shape == (3, max(n_ids)) and b["input_ids"].dtype == torch.int64
    assert b["attention_mask"].sum(1).tolist() == n_ids
    assert b["waveform"].shape == (3, max(r["n_samples"] for r in rows), 1)
    assert b["labels"].shape == (3, 513, max(frames)) and b["labels_attention_mask"].dtype == torch.int32
    assert b["labels_attention_mask"].sum(1).tolist() == frames and b["speaker_id"] is None
    assert torch.equal(b["labels"][0, :, :frames[0]], items[0]["labels"])
    assert b["labels"][0, :, frames[0]:].abs().sum() == 0


def test_loader_probe_times_spawned_workers_and_shuts_them_down(tmp_path, cfg):
    """The smoke's DataLoader probe (train.probe_loader): real loader settings (spawn, persistent; D-023), rate from
    the batches after the start-up wave, and no worker left behind before the trainer starts its own."""
    pytest.importorskip("torch")
    import multiprocessing

    from recipes.m3m5_vits import train as TR
    from recipes.m4_matcha.testing import slaney_mel

    make_repo(tmp_path, n_train=6, n_val=2)
    PR.prepare(tmp_path, cfg)
    rows = PR.read_index(tmp_path / pins.PREP_DIR / "train.jsonl")
    mel = slaney_mel(sr=16000, n_fft=1024, n_mels=80).T
    res = TR.probe_loader(rows, root=tmp_path, mel_filters=mel, n_fft=1024, hop_length=256, batch_size=1,
                          num_workers=1, seed=1, pin_memory=False, n_batches=4)
    assert res["ok"] and res["batches"] == 4 and res["items"] == 4 and res["rate_from_batch"] == 2
    assert res["sec_per_batch"] > 0 and res["first_batch_s"] >= 0
    assert multiprocessing.active_children() == []
    few = TR.probe_loader(rows, root=tmp_path, mel_filters=mel, n_fft=1024, hop_length=256, batch_size=6,
                          num_workers=0, seed=1, pin_memory=False)
    assert not few["ok"] and "too few batches" in few["error"]


def test_weight_norm_facts_behind_the_vits_scratch_rule():
    """models.apply_vits_init: (1) a zero conv under torch weight_norm (which training puts on flow.conv_post) is
    NaN, so the rule uses N(0, FLOW_POST_STD) there instead of VITS' exact zero; (2) VITS / HiFi-GAN call
    `init_weights` (N(0, 0.01)) after `weight_norm`, which writes into a recomputed tensor and has no effect, so the
    effective VITS init of those convs is PyTorch's default, which is what the rule gives them."""
    torch = pytest.importorskip("torch")
    from torch.nn.utils import weight_norm

    from recipes.m3m5_vits import models as M

    zero = torch.nn.Conv1d(8, 4, 1)
    torch.nn.init.zeros_(zero.weight)
    weight_norm(zero)
    assert torch.isnan(zero(torch.randn(1, 8, 3))).all()
    small = torch.nn.Conv1d(8, 4, 1)
    torch.nn.init.normal_(small.weight, 0.0, M.FLOW_POST_STD)
    weight_norm(small)
    assert torch.isfinite(small(torch.randn(1, 8, 3))).all()
    torch.manual_seed(0)
    conv = weight_norm(torch.nn.Conv1d(64, 64, 3))
    v = conv.weight_v.detach().clone()
    conv.weight.data.normal_(0.0, 0.01)          # commons.init_weights of VITS / HiFi-GAN
    conv(torch.randn(1, 64, 8))
    assert torch.equal(conv.weight_v, v)
    assert float(conv.weight.std()) == pytest.approx((3 * 64 * 3) ** -0.5, rel=0.05)  # PyTorch default, not 0.01


def test_worker_side_modules_do_not_import_transformers():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import recipes.m3m5_vits.data, recipes.m3m5_vits.run, "
            "recipes.m3m5_vits.train, recipes.m3m5_vits.synth; print('transformers' in sys.modules, "
            "'torch' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code, str(ROOT)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["False", "True"]  # data imports torch; nothing imports transformers


# --------------------------------------------------------------------------------------------- synth helpers / download

def test_read_texts_with_ids_and_seed_rule(tmp_path):
    from recipes.m3m5_vits import synth as S
    from recipes.m4_matcha.synth import utterance_seed

    p = tmp_path / "t.jsonl"
    p.write_text("".join(json.dumps({"id": f"u{i}", "text_norm": s}) + "\n" for i, s in enumerate(EXAMPLE_SENTENCES)),
                 encoding="utf-8")
    ids = tmp_path / "ids.txt"
    ids.write_text("u3\nu1\n", encoding="utf-8")
    assert [u for u, _ in S.read_texts(p, ids)] == ["u3", "u1"]
    ids.write_text("u3\nnope\n", encoding="utf-8")
    with pytest.raises(C.RecipeError, match="not in"):
        S.read_texts(p, ids)
    assert S.utterance_seed(1234, "u1") == utterance_seed(1234, "u1")
    assert S.text_ids("salom 2026", "drop")[1] == {"oov_dropped": ["0", "2", "6"]}
    with pytest.raises(C.RecipeError, match="outside the MMS vocab"):
        S.text_ids("salom 2026", "error")


def test_download_refuses_on_the_laptop_and_offline(monkeypatch, tmp_path):
    from recipes.m3m5_vits import download as DL

    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(C.RecipeError, match="login node only"):
        DL.download(tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(C.RecipeError, match="HF_HUB_OFFLINE"):
        DL.download(tmp_path)
    assert not (tmp_path / "models").exists()


def test_download_pins_cover_the_needed_files():
    assert set(pins.MMS_HF_FILES) == {"config.json", "vocab.json", "tokenizer_config.json",
                                      "special_tokens_map.json", "README.md", "model.safetensors"}
    assert pins.MMS_FULL_FILES[f"{pins.MMS_FULL_SUBDIR}/D_100000.pth"][0] == 561_078_509
    for table in (pins.MMS_HF_FILES, pins.MMS_FULL_FILES, pins.MMS_FULL_OPTIONAL):
        for size, digest in table.values():
            assert size > 0 and re.fullmatch(r"[0-9a-f]{64}", digest)
    assert re.fullmatch(r"[0-9a-f]{40}", pins.MMS_HF_REVISION) and re.fullmatch(r"[0-9a-f]{40}", pins.MMS_FULL_REVISION)


# --------------------------------------------------------------------------------------------- CLI

def test_cli_run_id_and_dry_run(tmp_path, capsys, monkeypatch):
    from recipes.m3m5_vits import run

    assert run.main(["run-id", "--init", "scratch", "--seed", "2"]) == 0
    assert capsys.readouterr().out.strip() == "m3_vits_scratch_s2"
    before = sorted(p.name for p in (ROOT / "experiments").iterdir()) if (ROOT / "experiments").is_dir() else []
    assert run.main(["train", "--init", "mms", "--seed", "1", "--max-steps", "100", "--ckpt-every", "50", "--out",
                     str(tmp_path / "m5_mms_ft_s1"), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["init"] == "mms" and out["start_step"] == 0 and out["resume"] is None and out["deviations"]
    assert out["ckpt_every"] == 50 and out["max_steps"] == 100
    assert not (tmp_path / "m5_mms_ft_s1").exists()
    after = sorted(p.name for p in (ROOT / "experiments").iterdir()) if (ROOT / "experiments").is_dir() else []
    assert before == after
    # the checkpoint grid must be explicit and --max-steps must lie on it (PREREG 4)
    assert run.main(["train", "--init", "mms", "--seed", "1", "--max-steps", "100", "--ckpt-every", "30", "--out",
                     str(tmp_path / "m5_mms_ft_s1"), "--dry-run"]) == 1
    for argv in (["train", "--init", "mms", "--seed", "1", "--max-steps", "100", "--out", "x", "--dry-run"],
                 ["budget", "--smoke", "x.json", "--hours", "8"],
                 ["train", "--init", "mms", "--seed", "1", "--max-steps", "1", "--ckpt-every", "1", "--out", "x",
                  "--workers", "x"]):
        with pytest.raises(SystemExit):
            run.main(argv)


# --------------------------------------------------------------------------------------------- provenance / env

VERBATIM = {
    "configuration_vits.py": "69ef4d682c3ccdd1dd6fbcd971725e1c6af381916e50b06f2002027b6eba8882",
    "feature_extraction_vits.py": "8a9d74251ad5a84420e09b8faf1489ee5b0b669a16e1a490e91b75cea05e25cf",
    "modeling_vits_training.py": "c1c4c131fa939fdc8c4a38d2073f9e85542629f25887a1b7a44799ffbb737d0e",
    "monotonic_align/core.pyx": "d00477e6efbf3e65373cc31069ad3da63d14f634c8251f63ce8d1f036440b1d1",
}
MARK = b"# --- end of provenance header ---\n"


@pytest.mark.parametrize("name", sorted(VERBATIM))
def test_vendored_files_are_verbatim(name):
    raw = (FT / name).read_bytes()
    head, body = raw.split(MARK, 1)
    assert pins.FTVITS_COMMIT.encode() in head and VERBATIM[name].encode() in head
    assert sha(body) == VERBATIM[name]


def test_vendored_excerpt_and_licences():
    raw = (FT / "run_vits_parts.py").read_bytes()
    body = raw.split(b"# --- verbatim source lines 296-436 follow ---\n", 1)[1]
    assert sha(body) == "8779a49101008474fef2d23f1e8b091c1dc4405901f659d52d4ae6bd1adb3c04"
    assert b"c694bb3ea8960e8f3e0e79a7696586ce63672c4f2a1880adefaefed92b5626c7" in raw
    assert sha((FT / "LICENSE").read_bytes()) == "8fbdfa3fd712d5a759dba2fd25f749874530b07e68348684804c6c58b8c8ba1d"
    assert b"Apache License" in (FT / "LICENSE-Apache-2.0").read_bytes()
    patches = (FT / "PATCHES.md").read_text(encoding="utf-8")
    for name in list(VERBATIM) + ["run_vits_parts.py", "LICENSE", "LICENSE-Apache-2.0"]:
        assert f"`{name}`" in patches, name
    for digest in VERBATIM.values():
        assert digest in patches


def test_recipe_copies_have_provenance_headers():
    copies = {"train.py": "c694bb3ea8960e8f3e0e79a7696586ce63672c4f2a1880adefaefed92b5626c7",
              "data.py": "8a9d74251ad5a84420e09b8faf1489ee5b0b669a16e1a490e91b75cea05e25cf",
              "models.py": "c9d2f1d262492fb4158592da4b079fff42f7a9dd4e17d7726f6aa37648ff20f1",
              "mas.py": "e48740383d59ed496831be9dffd35116c5e83488c443787d9af39287f02d3b79"}
    for name, digest in copies.items():
        rel = f"recipes/m3m5_vits/{name}"
        head = (ROOT / rel).read_text(encoding="utf-8")[:2500]
        assert digest in head, rel
    assert pins.FTVITS_COMMIT in (ROOT / "recipes/m3m5_vits/train.py").read_text(encoding="utf-8")[:2500]


def test_requirements_and_setup_script():
    req = (ROOT / "envs/vits/requirements.in").read_text(encoding="utf-8")
    for pin in ("transformers==4.46.3", "tokenizers==0.20.3", "huggingface-hub==0.36.2", "safetensors==0.8.0",
                "numpy==1.26.4", "soundfile==0.13.1", "tensorboard==2.20.0", "pillow==13.0.0", "cython==0.29.35",
                "setuptools==78.1.0",
                "pytest==8.4.2"):
        assert re.search(rf"^{re.escape(pin)}\b", req, re.M), pin
    assert not re.search(r"^(torch|torchaudio|wandb|accelerate|datasets)\b", req, re.M)
    sh = (ROOT / "envs/vits/setup_env.sh").read_text(encoding="utf-8")
    assert "\r" not in sh
    for needle in ('"torch==2.14.1+cu132"', "https://download.pytorch.org/whl/cu132", "-p 3.11", "--managed-python",
                   "requirements.lock", "uv pip freeze", "--index-strategy unsafe-best-match", "UV_CACHE_DIR",
                   "third_party/finetune_hf_vits/monotonic_align/core.pyx", "uztts_vits_mas", "uztts_glow_mas",
                   "ed09fde55a5f9771d336bf2b7bd0542f5758e0689895073d083df0235a7d7696", "check-env",
                   "tests/test_recipes_vits.py", "tests/test_recipes_vits_integration.py", "Python.h"):
        assert needle in sh, needle


def test_setup_script_parses():
    cands = [r"C:\Program Files\Git\bin\bash.exe"] if sys.platform == "win32" else []
    cands.append(shutil.which("bash") or "")
    bash = next((c for c in cands if c and Path(c).exists()), None)
    if bash is None:
        pytest.skip("bash not available")
    r = subprocess.run([bash, "-n", str(ROOT / "envs/vits/setup_env.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_frozen_files_untouched():
    assert C.sha256_file(ROOT / "frontend" / "bogin_ajratish.py") == \
        "51ec03e9f65ca4277d858944a70bf7094ec637762491291b1e6318b162b1f078"
