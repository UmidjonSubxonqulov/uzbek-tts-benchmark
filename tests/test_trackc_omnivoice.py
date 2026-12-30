"""recipes/trackc/omnivoice_synth.py with a fake OmniVoice (recipes/trackc/testing.py): the calls the adapter makes,
offline loading and its refusals, seeds and order independence, the exception and abort policy, the no-text guard,
the smoke, and an end-to-end run of eval.score (fake judges) on the adapter's output. omnivoice is never imported.
Sentences are our own; markers such as "xboomx" trigger the fake's failure paths."""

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
from recipes.m4_matcha.common import RecipeError  # noqa: E402
from recipes.trackc import common as C  # noqa: E402
from recipes.trackc import omnivoice_synth as OS  # noqa: E402
from recipes.trackc import pins  # noqa: E402
from recipes.trackc import run as R  # noqa: E402
from recipes.trackc.testing import FakeGenConfig, FakeOmniVoice, make_model_dir, make_reference_repo  # noqa: E402

SENTINEL = "qzsentinelqz"
SENTENCES = ["salom dunyo.", "kitob o'qidim.", "ota-ona keldi.", "bugun havo yaxshi.", "choy issiq, non yangi.",
             "men maktabga boraman."]
INFO = {"model_files_sha256": {"model.safetensors": "a" * 64}, "sampling_rate": 24000, "params_llm": 5007}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HOME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(OS, "_api", lambda: (FakeOmniVoice, FakeGenConfig))
    FakeOmniVoice.loads = []
    import huggingface_hub

    def no_network(*a, **k):
        raise AssertionError("the hub must never be called")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_network)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_network)


def texts_file(path: Path, sentences, prefix: str = "u") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": f"{prefix}{i}", "text_norm": t}, ensure_ascii=False) + "\n"
                            for i, t in enumerate(sentences, 1)), encoding="utf-8")
    return path


def run_synth(tmp: Path, sentences, system="trackc_omnivoice_design", out="o", model=None, **kw):
    model = model or FakeOmniVoice()
    texts = texts_file(tmp / f"{out}.jsonl", sentences)
    rec = OS.synthesize(system, texts, tmp / out, model=model, info=INFO, root=tmp, device="cpu", **kw)
    return rec, model, texts


def test_design_mode_calls_and_output(tmp_path):
    rec, model, _ = run_synth(tmp_path, SENTENCES)
    assert rec["status"] == "done" and rec["n_written"] == len(SENTENCES) and rec["failures"] == []
    assert [c["text"] for c in model.calls] == SENTENCES                  # text_norm verbatim, file order
    for c in model.calls:
        assert c["instruct"] == "female" and c["language"] == "uz"
        assert c["voice_clone_prompt"] is None and c["ref_audio"] is None and c["ref_text"] is None
        assert c["normalize_text"] is False and c["speed"] is None and c["duration"] is None and c["kwargs"] == {}
        assert isinstance(c["generation_config"], FakeGenConfig)
        assert vars(c["generation_config"]) == pins.OMNIVOICE_GEN
    for i in range(1, len(SENTENCES) + 1):
        info = sf.info(str(tmp_path / "o" / f"u{i}.wav"))
        assert (info.samplerate, info.subtype, info.channels) == (16000, "PCM_16", 1)
    p = rec["params"]
    assert p["mode"] == "design" and p["instruct"] == "female" and p["gen"] == pins.OMNIVOICE_GEN and p["ref"] is None
    assert p["seed"] == 1234 and p["sr_out"] == 16000 and p["sr_model"] == 24000 and p["normalize_text"] is False
    row = rec["utterances"][0]
    assert set(row) == {"id", "duration_s", "rtf", "n_chars", "peak_pre_clip", "clipped_frac", "est_s", "est_long",
                        "seed"}
    assert row["n_chars"] == len(SENTENCES[0]) and row["seed"] == C.utterance_seed(1234, "u1")
    assert rec["model_repo"] == pins.OMNIVOICE_REPO and rec["model_revision"] == pins.OMNIVOICE_REVISION
    assert rec["code"]["wheel_sha256"] == pins.OMNIVOICE_CODE["wheel_sha256"]
    assert "recipes/trackc/omnivoice_synth.py" in rec["code"]["adapter_sha256"]
    assert rec["asr_pipe_loaded"] is False and rec["texts_sha256"] and rec["ids_sha256"] is None


def test_clone_mode_builds_the_prompt_once_with_its_transcript(tmp_path, monkeypatch):
    root, sha = make_reference_repo(tmp_path, f"salom {SENTINEL} dunyo.")
    monkeypatch.setattr(pins, "F5_REF_SHA_PREFIX", sha[:8])
    rec, model, _ = run_synth(root, SENTENCES[:3], system="trackc_omnivoice_fzref")
    assert len(model.prompt_calls) == 1
    pc = model.prompt_calls[0]
    assert pc["is_tensor"] and pc["shape"] == (1, 36000) and pc["sr"] == 24000 and pc["preprocess_prompt"] is True
    assert pc["ref_text"] == f"salom {SENTINEL} dunyo."                     # passed to the model only
    prompts = {id(c["voice_clone_prompt"]) for c in model.calls}
    assert len(prompts) == 1 and None not in [c["voice_clone_prompt"] for c in model.calls]
    assert all(c["instruct"] is None for c in model.calls)
    assert rec["params"]["ref"]["id"] == pins.F5_REF_ID and rec["params"]["ref"]["audio_sha256"] == sha
    assert SENTINEL not in (root / "o" / "synth.json").read_text(encoding="utf-8")
    sm = OS.smoke("trackc_omnivoice_fzref", root / "s", model=FakeOmniVoice(), info=INFO, root=root, device="cpu")
    assert sm["passed"] and sm["params"]["ref"]["audio_sha256"] == sha and sm["mode"] == "clone"
    assert SENTINEL not in (root / "s" / "smoke.json").read_text(encoding="utf-8")


def test_clone_without_reference_text_fails_before_any_model_call(tmp_path, monkeypatch):
    root, sha = make_reference_repo(tmp_path, "unused.", with_text=False)
    monkeypatch.setattr(pins, "F5_REF_SHA_PREFIX", sha[:8])
    model = FakeOmniVoice()
    with pytest.raises(RecipeError, match="transcript"):
        run_synth(root, SENTENCES[:2], system="trackc_omnivoice_fzref", model=model)
    assert model.prompt_calls == [] and model.calls == [] and model._asr_pipe is None


def test_load_is_offline_and_refuses_unverified_folders(tmp_path, monkeypatch):
    d, files = make_model_dir(tmp_path)
    model, info = OS.load(d, "cpu", files=files)
    assert isinstance(model, FakeOmniVoice) and info["model_files_sha256"] == {n: s for n, (_, s) in files.items()}
    call = FakeOmniVoice.loads[-1]
    assert call["env"] == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    assert call["path"] == str(d) and call["kwargs"]["device_map"] == "cpu"
    import torch

    assert call["kwargs"]["dtype"] is torch.float16
    assert info["params_llm"] == 5007 and info["params_audio_tokenizer"] == 1024 and info["attn_implementation"] == "sdpa"
    no_tok, files2 = make_model_dir(tmp_path / "b", with_tokenizer_dir=False)
    with pytest.raises(RecipeError, match="audio_tokenizer"):
        OS.load(no_tok, "cpu", files=files2)
    other = dict(files)
    other["config.json"] = (files["config.json"][0], "0" * 64)
    with pytest.raises(RecipeError, match="pinned size / sha256"):
        OS.load(d, "cpu", files=other)
    no_rec, files3 = make_model_dir(tmp_path / "c", record=False)
    with pytest.raises(RecipeError, match="download"):
        OS.load(no_rec, "cpu", files=files3)
    tampered, files4 = make_model_dir(tmp_path / "e", tamper="model.safetensors")
    with pytest.raises(RecipeError, match="sha256"):
        OS.load(tampered, "cpu", files=files4)
    OS.load(tampered, "cpu", files=files4, verify="size")           # sizes only: the hash is not checked
    assert len(FakeOmniVoice.loads) == 2


def test_order_independence_gives_identical_wavs(tmp_path):
    a = texts_file(tmp_path / "a.jsonl", SENTENCES)
    lines = a.read_text(encoding="utf-8").splitlines(keepends=True)
    b = tmp_path / "b.jsonl"
    b.write_text("".join(reversed(lines)), encoding="utf-8")
    OS.synthesize("trackc_omnivoice_design", a, tmp_path / "oa", model=FakeOmniVoice(), info=INFO, root=tmp_path)
    OS.synthesize("trackc_omnivoice_design", b, tmp_path / "ob", model=FakeOmniVoice(), info=INFO, root=tmp_path)
    for i in range(1, len(SENTENCES) + 1):
        assert (tmp_path / "oa" / f"u{i}.wav").read_bytes() == (tmp_path / "ob" / f"u{i}.wav").read_bytes()
    assert (tmp_path / "oa" / "u1.wav").read_bytes() != (tmp_path / "oa" / "u2.wav").read_bytes()


def test_an_exception_is_a_labelled_failure_and_no_text_is_kept(tmp_path, capsys):
    sentences = [*SENTENCES[:2], f"bu xboomx {SENTINEL} gap.", *SENTENCES[2:4], "xemptyx bo'sh.", "xnanx son."]
    rec, _, _ = run_synth(tmp_path, sentences)
    assert rec["status"] == "done" and rec["n_written"] == 4 and rec["n_failed"] == 3
    assert {f["id"]: f["reason"] for f in rec["failures"]} == {"u3": "error_valueerror", "u6": "empty",
                                                                 "u7": "non-finite output"}
    assert not (tmp_path / "o" / "u3.wav").exists() and (tmp_path / "o" / "u4.wav").exists()
    captured = capsys.readouterr()
    assert SENTINEL not in captured.out + captured.err
    for p in (tmp_path / "o").iterdir():
        assert SENTINEL.encode() not in p.read_bytes(), p.name
    assert SC.synth_failures(tmp_path / "o" / "synth.json") == {"u3": "error_valueerror", "u6": "empty",
                                                                "u7": "non_finite_output"}


def test_device_error_aborts_and_a_rerun_resumes_to_the_uninterrupted_result(tmp_path):
    sentences = [*SENTENCES[:2], "xcudax xato.", *SENTENCES[2:4]]
    rec, _, texts = run_synth(tmp_path, sentences)
    assert rec["status"] == "aborted" and rec["abort_reason"].startswith("device_error")
    assert sorted(p.name for p in (tmp_path / "o").glob("*.wav")) == ["u1.wav", "u2.wav"]
    assert rec["failures"] == []                                     # not a TTS failure

    class Healthy(FakeOmniVoice):
        def generate(self, text, **kw):
            return super().generate(text.replace("xcudax", "yaxshi"), **kw)

    rec2 = OS.synthesize("trackc_omnivoice_design", texts, tmp_path / "o", model=Healthy(), info=INFO, root=tmp_path)
    assert rec2["status"] == "done" and rec2["n_skipped"] == 2 and rec2["n_written"] == 5
    clean = OS.synthesize("trackc_omnivoice_design", texts, tmp_path / "clean", model=Healthy(), info=INFO,
                          root=tmp_path)
    for i in range(1, 6):
        assert (tmp_path / "o" / f"u{i}.wav").read_bytes() == (tmp_path / "clean" / f"u{i}.wav").read_bytes()
    assert len(rec2["sessions"]) == 2 and clean["n_written"] == 5


def test_failure_limits_abort(tmp_path):
    rec, _, _ = run_synth(tmp_path, [f"xemptyx {i}." for i in range(12)])
    assert rec["status"] == "aborted" and rec["abort_reason"] == "consecutive_failures" and rec["n_failed"] == 10
    spaced = []
    for i in range(30):
        spaced.append("xemptyx gap." if i % 3 == 0 else f"{SENTENCES[i % 4]}")
    rec2, model, _ = run_synth(tmp_path, spaced, out="o2", min_fail_abs=2)
    assert rec2["status"] == "aborted" and rec2["abort_reason"] == "too_many_failures"
    assert rec2["n_failed"] == 3 and rec2["fail_limit"] == 2 and len(model.calls) == 7


def test_an_unexpected_error_closes_synth_json_then_propagates(tmp_path, monkeypatch):
    real = C.write_wav_atomic
    calls = []

    def flaky_write(path, audio, sr):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("No space left on device")
        real(path, audio, sr)

    monkeypatch.setattr(C, "write_wav_atomic", flaky_write)
    with pytest.raises(OSError):
        run_synth(tmp_path, SENTENCES[:3])
    rec = json.loads((tmp_path / "o" / "synth.json").read_text(encoding="utf-8"))
    assert rec["status"] == "aborted" and rec["abort_reason"] == "unexpected_error_oserror"
    assert rec["n_written"] == 1 and rec["failures"] == []


def test_a_loaded_asr_pipeline_aborts(tmp_path):
    rec, _, _ = run_synth(tmp_path, [SENTENCES[0], "xasrx gap.", SENTENCES[1]])
    assert rec["status"] == "aborted" and rec["abort_reason"] == "asr_pipe_loaded" and rec["asr_pipe_loaded"]


def test_sigterm_closes_the_folder_as_stopped(tmp_path):
    class Stops(FakeOmniVoice):
        def generate(self, text, **kw):
            if "xtermx" in text:
                raise C.Terminated()
            return super().generate(text, **kw)

    rec, _, _ = run_synth(tmp_path, [SENTENCES[0], "xtermx.", SENTENCES[1]], model=Stops())
    assert rec["status"] == "stopped" and rec["n_written"] == 1
    assert json.loads((tmp_path / "o" / "synth.json").read_text(encoding="utf-8"))["status"] == "stopped"


def test_smoke_writes_numbers_only_and_records_determinism(tmp_path):
    rec = OS.smoke("trackc_omnivoice_design", tmp_path / "s", model=FakeOmniVoice(), info=INFO, root=tmp_path,
                   device="cpu")
    assert rec["passed"] and rec["problems"] == [] and len(rec["sentences"]) == len(pins.SMOKE_SENTENCES)
    assert rec["determinism"] == {"id": "smoke_01", "same_length": True, "max_abs_diff": 0.0}
    assert rec["sentences"][-1]["est_long"] is True and rec["sentences"][0]["est_long"] is False
    assert all(4 <= s["chars_per_s"] <= 30 for s in rec["sentences"]) and rec["asr_pipe_loaded"] is False
    text = (tmp_path / "s" / "smoke.json").read_text(encoding="utf-8")
    for s in pins.SMOKE_SENTENCES:
        assert s not in text
    assert sorted(p.name for p in (tmp_path / "s").glob("*.wav")) == [f"smoke_0{i}.wav" for i in range(1, 5)]

    class Slow(FakeOmniVoice):
        def generate(self, text, **kw):
            out = super().generate(text, **kw)
            return [np.concatenate([out[0]] * 10)]                    # 1.4 characters per second

    bad = OS.smoke("trackc_omnivoice_design", tmp_path / "s2", model=Slow(), info=INFO, root=tmp_path, device="cpu")
    assert not bad["passed"] and "smoke_01:chars_per_s" in bad["problems"]


def test_cli_end_to_end_with_a_fake_model_dir(tmp_path, monkeypatch, capsys):
    d, files = make_model_dir(tmp_path)
    monkeypatch.setattr(pins, "OMNIVOICE_FILES", files)
    monkeypatch.setattr(R, "REPO_ROOT", tmp_path)
    texts = texts_file(tmp_path / "t.jsonl", [*SENTENCES[:3], f"xboomx {SENTINEL}."])
    rc = R.main(["synth", "--system", "trackc_omnivoice_design", "--texts", str(texts), "--out",
                 str(tmp_path / "cli"), "--device", "cpu"])
    assert rc == 0
    rec = json.loads((tmp_path / "cli" / "synth.json").read_text(encoding="utf-8"))
    assert rec["model_files_sha256"] == {n: s for n, (_, s) in files.items()} and rec["n_written"] == 3
    rc = R.main(["synth", "--system", "trackc_omnivoice_design", "--texts", str(texts), "--out",
                 str(tmp_path / "cli"), "--device", "cpu", "--seed", "7"])
    assert rc == 1                                                    # other parameters: refused, not mixed
    texts2 = texts_file(tmp_path / "t2.jsonl", ["xcudax gap."])
    assert R.main(["synth", "--system", "trackc_omnivoice_design", "--texts", str(texts2), "--out",
                   str(tmp_path / "cli2"), "--device", "cpu"]) == 1   # aborted
    assert R.main(["smoke", "--system", "trackc_omnivoice_design", "--out", str(tmp_path / "sm"),
                   "--device", "cpu"]) == 0
    captured = capsys.readouterr()
    assert SENTINEL not in captured.out + captured.err
    assert R.main(["synth", "--system", "trackc_mms_zeroshot", "--texts", str(texts), "--out", str(tmp_path / "m")]) == 1
    out = capsys.readouterr().out
    assert "recipes.m3m5_vits.run synth --ckpt models/mms_tts_uzb_cyrillic/hf" in out and not (tmp_path / "m").exists()


class FakeJudge(J.Judge):
    def __init__(self, name: str):
        super().__init__("cpu", 1, "fake", {"model_sha256": "f" * 64})
        self.name = name

    def transcribe_waves(self, waves, batch=None):
        return ["salom dunyo" for _ in waves]


def test_eval_score_reads_the_adapter_output_raw_and_at_minus_23_lufs(tmp_path):
    sentences = [*SENTENCES[:4], "xemptyx gap."]
    _, _, texts = run_synth(tmp_path, sentences)
    refs = [(f"u{i}", t) for i, t in enumerate(sentences, 1)]
    for lufs in (None, -23.0):
        out = tmp_path / ("raw" if lufs is None else "lufs23")
        s = SC.score(wavs=tmp_path / "o", refs=refs, judges=list(J.PREREG_JUDGES), out=out,
                     judge_factory=FakeJudge, lufs=lufs, system="trackc_omnivoice_design")
        assert s["audio"]["synth_declared_failures"] == 1 and s["audio"]["failures"] == {"synth_failed": 1}
        assert json.loads((out / SC.CONFIG).read_text(encoding="utf-8"))["lufs"] == lufs
        rows = [json.loads(ln) for ln in (out / SC.ROWS).read_text(encoding="utf-8").splitlines()]
        assert {r["id"] for r in rows if r["audio_failure"] == "synth_failed"} == {"u5"}
        flags = {f for r in rows if r["id"] == "u1" for f in r["audio_flags"]}
        assert ("loudness_normalized" in flags) == (lufs is not None)
        assert s["macro"]["complete"]
