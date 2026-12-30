"""recipes/trackc/common.py and card.py: seeds, output audio, the resumable synthesis folder, failure entries that
eval.score reads, the P1 reference, and the no-text guard of the system card. Sentences are our own."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.audio import safe_reason  # noqa: E402
from eval.score import synth_failures  # noqa: E402
from recipes.m3m5_vits.synth import utterance_seed as vits_seed  # noqa: E402
from recipes.m4_matcha.common import RecipeError  # noqa: E402
from recipes.m4_matcha.synth import utterance_seed as matcha_seed  # noqa: E402
from recipes.m6_f5.common import utterance_seed as f5_seed  # noqa: E402
from recipes.trackc import card as CARD  # noqa: E402
from recipes.trackc import common as C  # noqa: E402
from recipes.trackc import pins  # noqa: E402
from recipes.trackc.testing import make_reference_repo  # noqa: E402

SENTINEL = "qzsentinelqz"


def _texts(path: Path, items) -> Path:
    path.write_text("".join(json.dumps({"id": u, "text_norm": t}, ensure_ascii=False) + "\n" for u, t in items),
                    encoding="utf-8")
    return path


def _base(**kw):
    b = {"kind": "synth", "system": "trackc_omnivoice_design", "model_files_sha256": {"model.safetensors": "a" * 64},
         "params": {"seed": 1234}, "texts_sha256": "b" * 64, "ids_sha256": None}
    b.update(kw)
    return b


def test_seed_rule_is_the_benchmark_rule():
    for uid in ("u1", "fz_test_001-002_0", "tts_eval_0999"):
        for seed in (0, 1, 1234):
            s = C.utterance_seed(seed, uid)
            assert s == matcha_seed(seed, uid) == vits_seed(seed, uid) == f5_seed(seed, uid)
            assert 0 <= s <= 0x7FFFFFFF
    torch = pytest.importorskip("torch")
    C.seed_all(C.utterance_seed(1234, "u1"))
    a, b = torch.rand(4), np.random.rand(3)
    C.seed_all(C.utterance_seed(1234, "u1"))
    assert torch.equal(a, torch.rand(4)) and np.array_equal(b, np.random.rand(3))


def test_to_out_resamples_to_16k_pcm16_within_range(tmp_path):
    t = np.arange(24000) / 24000.0
    sine = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    y, peak, clipped = C.to_out(sine, 24000)
    assert abs(len(y) - 16000) <= 1 and y.dtype == np.float32
    assert clipped == 0.0 and peak == pytest.approx(0.5, abs=0.01)
    C.write_wav_atomic(tmp_path / "a.wav", y, 16000)
    info = sf.info(str(tmp_path / "a.wav"))
    assert (info.samplerate, info.subtype, info.channels) == (16000, "PCM_16", 1)
    back, _ = sf.read(str(tmp_path / "a.wav"), dtype="float32")
    assert np.abs(back).max() <= 1.0 and not list(tmp_path.glob("*.tmp*"))
    loud, peak2, clipped2 = C.to_out(3.0 * sine, 24000)            # amplitude 1.5
    assert peak2 > 1.0 and 0 < clipped2 < 1 and np.abs(loud).max() <= 1.0


def test_failure_labels_never_hold_text():
    assert C.failure_reason(np.zeros(0)) == "empty"
    assert C.failure_reason(np.array([0.0, np.nan])) == "non-finite output"
    assert C.failure_reason(np.zeros(5)) is None
    e = ValueError(f"bad input {SENTINEL}")
    assert C.safe_label(e) == "error_valueerror" and SENTINEL not in C.safe_label(e)
    assert C.is_device_error(RuntimeError("CUDA error: out of memory")) and not C.is_device_error(ValueError("x"))
    assert not C.is_device_error(RuntimeError("shape mismatch"))


def test_failures_are_read_by_eval_score(tmp_path):
    order = ["u1", "u2", "u3"]
    sd = C.SynthDir(tmp_path / "o", base=_base(), order=order).open()
    sd.add_failure("u1", "empty")
    sd.add_failure("u2", "non-finite output")
    sd.add_failure("u3", C.safe_label(ValueError(SENTINEL)))
    sd.close("done")
    got = synth_failures(tmp_path / "o" / "synth.json")
    assert got == {"u1": "empty", "u2": "non_finite_output", "u3": "error_valueerror"}
    assert all(v == safe_reason(v) for v in got.values())
    rec = json.loads((tmp_path / "o" / "synth.json").read_text(encoding="utf-8"))
    assert rec["failures"] == [{"id": "u1", "reason": "empty"}, {"id": "u2", "reason": "non-finite output"},
                               {"id": "u3", "reason": "error_valueerror"}]
    assert SENTINEL not in json.dumps(rec)


def _write(sd: C.SynthDir, uid: str, n: int = 1600):
    C.write_wav_atomic(sd.wav(uid), np.zeros(n, dtype=np.float32), 16000)
    sd.add_row({"id": uid, "duration_s": n / 16000})


def test_resume_refusals_orphans_and_temp_files(tmp_path):
    out = tmp_path / "o"
    order = ["u1", "u2", "u3"]
    sd = C.SynthDir(out, base=_base(), order=order).open()
    assert json.loads((out / "synth.json").read_text(encoding="utf-8"))["status"] == "running"
    _write(sd, "u1")
    sd.close("stopped")
    (out / "u2.tmp999.wav").write_bytes(b"partial")
    sd2 = C.SynthDir(out, base=_base(), order=order).open()
    assert not (out / "u2.tmp999.wav").exists()                        # stale temp files are removed
    assert set(sd2.rows) == {"u1"} and sd2.wav("u1").is_file()
    _write(sd2, "u2")
    _write(sd2, "u3")
    rec = sd2.close("done")
    assert rec["n_written"] == 3 and rec["n_written_session"] == 2 and len(rec["sessions"]) == 2
    assert [r["id"] for r in rec["utterances"]] == order
    for key, value in (("params", {"seed": 1}), ("model_files_sha256", {"model.safetensors": "c" * 64}),
                       ("texts_sha256", "d" * 64), ("ids_sha256", "e" * 64)):
        with pytest.raises(RecipeError, match=key):
            C.SynthDir(out, base=_base(**{key: value}), order=order).open()
    C.SynthDir(out, base=_base(params={"seed": 1}), order=order, overwrite=True).open()
    assert not any(out.glob("u*.wav"))                                  # --overwrite regenerates every item
    orphan = tmp_path / "orphan"
    orphan.mkdir()
    sf.write(str(orphan / "u1.wav"), np.zeros(10, dtype=np.float32), 16000, subtype="PCM_16")
    with pytest.raises(RecipeError, match="no synth.json"):
        C.SynthDir(orphan, base=_base(), order=order).open()


def test_rows_are_rebuilt_for_wavs_without_a_row(tmp_path):
    out = tmp_path / "o"
    sd = C.SynthDir(out, base=_base(), order=["u1", "u2"], flush_every=100).open()
    _write(sd, "u1")
    C.write_wav_atomic(sd.wav("u2"), np.zeros(800, dtype=np.float32), 16000)    # killed before its row was saved
    sd2 = C.SynthDir(out, base=_base(), order=["u1", "u2"]).open()
    rec = sd2.close("done")
    rows = {r["id"]: r for r in rec["utterances"]}
    assert rows["u2"]["rebuilt_from_wav"] and rows["u2"]["duration_s"] == pytest.approx(0.05)


def test_ids_file_restricts_items(tmp_path):
    texts = _texts(tmp_path / "t.jsonl", [("a", "salom dunyo."), ("b", "kitob o'qidim."), ("c", "ota-ona keldi.")])
    ids = tmp_path / "ids.txt"
    ids.write_text("# chosen\nc\na\n", encoding="utf-8")
    assert C.read_items(texts, ids) == [("a", "salom dunyo."), ("c", "ota-ona keldi.")]   # texts-file order
    ids.write_text("a\nz\n", encoding="utf-8")
    with pytest.raises(RecipeError, match="not in"):
        C.read_items(texts, ids)
    ids.write_text("a\na\n", encoding="utf-8")
    with pytest.raises(RecipeError, match="duplicate"):
        C.read_items(texts, ids)


def test_f5_reference_is_checked_and_its_text_never_recorded(tmp_path, monkeypatch):
    root, sha = make_reference_repo(tmp_path / "r", f"salom {SENTINEL} dunyo.")
    monkeypatch.setattr(pins, "F5_REF_SHA_PREFIX", sha[:8])
    ref = C.load_f5_reference(root)
    assert ref["id"] == pins.F5_REF_ID and ref["audio_sha256"] == sha and ref["samples"] == 36000
    assert ref["audio"].dtype == np.float32 and ref["text"] == f"salom {SENTINEL} dunyo."
    prov = C.provenance(ref)
    assert set(prov) == {"id", "audio_sha256", "samples", "text_sha256", "source"} and SENTINEL not in json.dumps(prov)
    bad, _ = make_reference_repo(tmp_path / "bad", "salom.", sha_override=sha[:8] + "0" * 56)
    with pytest.raises(RecipeError, match="sha256"):
        C.load_f5_reference(bad)
    val, sha_v = make_reference_repo(tmp_path / "val", "salom.", split_manifest="feruza_val.jsonl")
    monkeypatch.setattr(pins, "F5_REF_SHA_PREFIX", sha_v[:8])
    with pytest.raises(RecipeError, match="train"):
        C.load_f5_reference(val)
    low, sha_l = make_reference_repo(tmp_path / "low", "salom.", sr=16000)
    monkeypatch.setattr(pins, "F5_REF_SHA_PREFIX", sha_l[:8])
    with pytest.raises(RecipeError, match="24000"):
        C.load_f5_reference(low)
    monkeypatch.setattr(pins, "F5_REF_SHA_PREFIX", "42d3dcc7")
    with pytest.raises(RecipeError, match="D-F5-6"):
        C.load_f5_reference(root)                     # the synthetic clip is not the pinned one


def _fake_downloads(root: Path) -> None:
    for model in ("omnivoice", "f5uz"):
        spec = pins.model_spec(model)
        rec = {"repo": spec["repo"], "revision": spec["revision"], "licence": spec["licence"],
               "licence_evidence": spec["licence_evidence"],
               "files": {n: {"size": s, "sha256": h, "source": "test"} for n, (s, h) in spec["files"].items()}}
        p = root / spec["download_json"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec), encoding="utf-8")
    mms = {"files": {f"hf/{n}": {"size": s, "sha256": h} for n, (s, h) in
                     {"model.safetensors": (145_232_888, pins.MMS["weights_sha256"])}.items()}}
    p = root / pins.MMS_DOWNLOAD_JSON
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(mms), encoding="utf-8")


def test_system_cards_hold_no_text(tmp_path, monkeypatch):
    root, sha = make_reference_repo(tmp_path / "r", f"salom {SENTINEL} dunyo.")
    monkeypatch.setattr(pins, "F5_REF_SHA_PREFIX", sha[:8])
    _fake_downloads(root)
    check = {"kind": "trackc_text_check", "model": "mms", "texts": pins.SETS["tts_eval"], "items_with_oov": 0,
             "n_items": 3, "ids_file": None}
    d = root / pins.TEXT_CHECK_DIR
    d.mkdir(parents=True)
    (d / "mms_tts_eval.json").write_text(json.dumps(check), encoding="utf-8")
    for system in pins.SYSTEMS:
        rec = CARD.card(system, root)
        text = (root / "experiments" / system / "trackc.json").read_text(encoding="utf-8")
        assert SENTINEL not in text and rec["system"] == system and rec["decision"] == "D-04x"
        assert rec["training_data"] and rec["licence"] == pins.SYSTEMS[system]["licence"]
        assert set(rec["commands"]) == set(pins.SETS)
        if pins.SYSTEMS[system]["prompt"].startswith("P1"):
            assert rec["prompt"]["ref"]["audio_sha256"] == sha and "text" not in rec["prompt"]["ref"]
        else:
            assert rec["prompt"]["ref"] is None
    mms = json.loads((root / "experiments" / "trackc_mms_zeroshot" / "trackc.json").read_text(encoding="utf-8"))
    assert mms["text"]["oov_decision"] is None                      # feruza_test not checked yet
    assert mms["model_files"]["files"]["model.safetensors"]["sha256"] == pins.MMS["weights_sha256"]
    omni = json.loads((root / "experiments" / "trackc_omnivoice_design" / "trackc.json").read_text(encoding="utf-8"))
    assert omni["model_files"]["headers_match_pins"] is False          # no weights here: headers not readable
    assert omni["inference"]["gen"] == pins.OMNIVOICE_GEN
    assert not any("--oov" in c["synth"] for c in mms["commands"].values())
    (d / "mms_feruza_test.json").write_text(json.dumps({**check, "texts": pins.SETS["feruza_test"],
                                                        "items_with_oov": 2}), encoding="utf-8")
    mms = CARD.card("trackc_mms_zeroshot", root)                    # D5 "drop": the card shows the queue's command
    assert mms["text"]["oov_decision"] == "drop"
    assert all(c["synth"].endswith(" --oov drop") for c in mms["commands"].values())
    (root / pins.DOWNLOAD_JSON["f5uz"]).unlink()
    with pytest.raises(RecipeError, match="download"):
        CARD.card("trackc_f5uz_fzref", root)


def test_safetensors_header_summary(tmp_path):
    import struct

    hdr = {"ema_model.transformer.text_embed.text_embed.weight": {"dtype": "F32", "shape": [7, 3],
                                                                  "data_offsets": [0, 84]},
           "ema_model.b": {"dtype": "F32", "shape": [2], "data_offsets": [84, 92]}, "__metadata__": {"format": "pt"}}
    raw = json.dumps(hdr).encode("utf-8")
    p = tmp_path / "m.safetensors"
    p.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 92)
    s = CARD.safetensors_summary(p)
    assert s == {"tensors": 2, "elements": 23, "dtypes": ["F32"], "key_prefix": "ema_model.", "text_embed_rows": 7}
