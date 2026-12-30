"""eval.judges and eval.download without any real weights.

- CORE / LARGE char: tiny randomly initialised Wav2Vec2ForCTC folders in the layout of the ASR project runs.
- GigaAM: a stand-in module with GigaAM's attribute names (the real modeling_gigaam.py is never executed here).
- navai Whisper: a tiny random WhisperForConditionalGeneration with the real transformers generate() code paths.
- download: a fake snapshot_download and a fake ASR run folder.
`UZTTS_SLOW=1` also runs the real CORE char model on the CPU from the ASR folder `$UZTTS_ASR_ROOT` (read in place).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import download as DL  # noqa: E402
from eval import judges as J  # noqa: E402
from eval.common import EvalError, sha256_file  # noqa: E402

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
CORE_VOCAB = ["<blank>", "|", *"abcdefghijklmnopqrstuvxyz", "\u02bb", "\u02bc"]
LARGE_VOCAB = ["<blank>", "|", *"abcdefghijklmnopqrstuvwxyz", "\u02bb", "\u02bc"]
ASR_ROOT = Path(os.environ.get("UZTTS_ASR_ROOT") or ROOT / "_no_asr_root")      # absent unless the variable is set
ASR_CORE = ASR_ROOT / "experiments" / "core_char_s1"
ASR_ENCODER_CONFIG = (ASR_ROOT / ".cache/huggingface/hub/models--facebook--wav2vec2-xls-r-300m/"
                                 "snapshots/1a640f32ac3e39899438a2931f9924c02f080a54/config.json")
needs_tf = pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")


def tiny_ctc_dir(tmp: Path, vocab: list[str], name: str = "run") -> Path:
    import torch
    from transformers import Wav2Vec2Config

    from third_party.asr_ctc.model import build_model_offline
    from third_party.asr_ctc.units import dir_sha256

    d = tmp / name
    (d / "tokenizer").mkdir(parents=True)
    (d / "encoder").mkdir()
    (d / "tokenizer" / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (d / "tokenizer" / "meta.json").write_text(json.dumps({"name": "char", "kind": "char", "vocab_size": len(vocab),
                                                           "blank_id": 0, "word_sep": "|"}), encoding="utf-8")
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=48,
                         conv_dim=(16,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
                         do_stable_layer_norm=True, feat_extract_norm="layer")
    cfg.to_json_file(str(d / "encoder" / "config.json"))
    settings = {"encoder": "facebook/wav2vec2-xls-r-300m", "encoder_revision": DL.CORE["encoder_revision"],
                "ctc_loss_reduction": "mean", "layerdrop": 0.0, "mask_time_prob": 0.05, "mask_feature_prob": 0.0,
                "attn_implementation": "sdpa"}
    torch.manual_seed(0)
    model = build_model_offline(d / "encoder" / "config.json", settings, len(vocab))
    torch.save(model.state_dict(), d / "best_model.pt")
    (d / "best.json").write_text(json.dumps({"step": 1, "sha256": sha256_file(d / "best_model.pt"),
                                             "size": (d / "best_model.pt").stat().st_size}), encoding="utf-8")
    manifest = {"run_id": name, "config": {"model": settings, "precision": "bf16", "normalize_audio": True},
                "tokenizer": {"sha256": dir_sha256(d / "tokenizer"), "vocab_size": len(vocab), "dir": "x/char"}}
    (d / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d


def tone(seconds: float, f0: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.1 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)


# --------------------------------------------------------------------------------------------- CTC char judges

@needs_tf
def test_core_char_judge_checks_alphabet_and_pin(tmp_path, monkeypatch):
    d = tiny_ctc_dir(tmp_path, CORE_VOCAB)
    with pytest.raises(EvalError, match="pinned CORE"):
        J.load_judge("core_char", model_dir=d, device="cpu")
    monkeypatch.setattr(J, "CORE_SHA256", sha256_file(d / "best_model.pt"))
    with pytest.raises(EvalError, match="pinned XLS-R config"):       # the tiny encoder is not XLS-R 300m
        J.load_judge("core_char", model_dir=d, device="cpu")
    monkeypatch.setattr(J, "CORE_ENCODER_CONFIG_SHA256", sha256_file(d / "encoder" / "config.json"))
    judge = J.load_judge("core_char", model_dir=d, device="cpu")
    assert judge.identity() == {"device_type": "cpu", "effective_precision": "fp32",
                                "model_sha256": sha256_file(d / "best_model.pt"), "files_sha256": None}
    assert judge.batch == 1 and judge.precision == "fp32" and judge.info()["vocab_size"] == 29
    out = judge.transcribe_waves([tone(1.0), tone(0.5, 330.0)])
    assert len(out) == 2 and all(set(t) <= set(CORE_VOCAB[2:]) | {" "} for t in out)
    assert out == judge.transcribe_waves([tone(1.0), tone(0.5, 330.0)])          # deterministic
    assert len(judge.transcribe_waves([tone(1.0), tone(0.5, 330.0)], batch=2)) == 2   # batched path runs too
    wl = tiny_ctc_dir(tmp_path, LARGE_VOCAB, "large")
    monkeypatch.setattr(J, "CORE_SHA256", sha256_file(wl / "best_model.pt"))
    monkeypatch.setattr(J, "CORE_ENCODER_CONFIG_SHA256", sha256_file(wl / "encoder" / "config.json"))
    with pytest.raises(EvalError, match="CORE char alphabet"):
        J.load_judge("core_char", model_dir=wl, device="cpu")


@needs_tf
def test_large_char_judge_loads_like_prep_and_transcribes_files(tmp_path):
    d = tiny_ctc_dir(tmp_path, LARGE_VOCAB)
    judge = J.load_judge("large_char", model_dir=d, device="cpu")
    assert judge.info()["vocab_size"] == 30
    good = tmp_path / "a.wav"
    sf.write(str(good), tone(1.2), 16000, subtype="PCM_16")
    empty = tmp_path / "e.wav"
    sf.write(str(empty), np.zeros(0, dtype=np.float32), 16000, subtype="PCM_16")
    out = judge.transcribe([good, empty, tmp_path / "missing.wav"])
    assert len(out) == 3 and out[1] == "" and out[2] == ""
    cored = tiny_ctc_dir(tmp_path, CORE_VOCAB, "core")
    with pytest.raises(EvalError):                         # prep.asr.load_model insists on the LARGE alphabet
        J.load_judge("large_char", model_dir=cored, device="cpu")
    judge.close()


def test_unknown_judge_and_no_cuda(monkeypatch):
    with pytest.raises(EvalError):
        J.load_judge("nope")
    import torch

    if not torch.cuda.is_available():
        with pytest.raises(EvalError, match="CUDA"):
            J.pick_device("cuda")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")             # a GPU lane whose CUDA does not work
        with pytest.raises(EvalError, match="CUDA_VISIBLE_DEVICES"):
            J.pick_device(None)
        assert J.pick_device("cpu").type == "cpu"                   # the CPU on purpose
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        assert J.pick_device(None).type == "cpu"


def test_core_pins_agree():
    assert J.CORE_SHA256 == DL.CORE["best_model_sha256"]
    assert J.CORE_TOKENIZER_SHA256 == DL.CORE["tokenizer_sha256"]
    assert J.CORE_ENCODER_CONFIG_SHA256 == DL.CORE["encoder_config_sha256"]
    if ASR_ENCODER_CONFIG.is_file():                                # the laptop copy of the XLS-R config
        assert sha256_file(ASR_ENCODER_CONFIG) == J.CORE_ENCODER_CONFIG_SHA256


class _PartnerJudge(J.Judge):
    """Text of clip k depends on its batch partners when `leaky` (stands in for a batch-sensitive judge)."""

    def __init__(self, leaky: bool):
        super().__init__("cpu", 16, "fp32")
        self.leaky = leaky

    def transcribe_waves(self, waves, batch=None):
        out = []
        for i in range(0, len(waves), batch or 1):
            chunk = waves[i:i + (batch or 1)]
            extra = f"+{sum(len(w) for w in chunk) % 7}" if self.leaky else ""
            out.extend(f"x{len(w)}{extra}" for w in chunk)
        return out


def test_batch_composition_check_at_the_production_batch():
    waves = [np.zeros(800 + 16 * k, dtype=np.float32) for k in range(5)]
    others = [np.zeros(3000 + 32 * k, dtype=np.float32) for k in range(5)]
    refs = ["salom dunyo"] * 5
    clean = J.batch_composition_check(_PartnerJudge(False), waves, others, refs, 4,
                                      h1=_PartnerJudge(False).transcribe_waves(waves, batch=1))
    assert clean["batch"] == 4 and clean["identical_to_batch1"] == 5
    assert clean["reversed_order_identical"] == 5 and clean["other_partners_identical"] == 5
    assert set(clean["rates"]) == {"cer", "wer", "syler", "failure_rate"}
    leaky = J.batch_composition_check(_PartnerJudge(True), waves, others, refs, 4)
    assert leaky["other_partners_identical"] < 5


@pytest.mark.skipif(os.environ.get("UZTTS_SLOW") != "1", reason="slow: set UZTTS_SLOW=1")
@pytest.mark.skipif(not (ASR_CORE / "best_model.pt").is_file() or not ASR_ENCODER_CONFIG.is_file(),
                    reason="ASR CORE char model not on this machine (set UZTTS_ASR_ROOT)")
def test_slow_real_core_char_on_cpu():
    judge = J.load_judge("core_char", model_dir=ASR_CORE, device="cpu", encoder_config=ASR_ENCODER_CONFIG)
    assert judge.info()["model_sha256"] == J.CORE_SHA256
    t = np.arange(32000) / 16000
    wave = (0.1 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
    text = judge.transcribe_waves([wave])[0]
    assert set(text) <= set(CORE_VOCAB[2:]) | {" "}


# --------------------------------------------------------------------------------------------- GigaAM (stand-in)

class _FakeDecoding:
    def __init__(self):
        self.calls = []
        self.blank_id = 70
        self.tokenizer = list(range(70))

    def decode(self, head, enc, lens):
        import torch

        assert enc.dtype == torch.float32
        self.calls.append((tuple(enc.shape), lens.tolist()))
        return [(f"len{int(n)}", [], []) for n in lens]


class _FakeGigaAM:
    """GigaAM attribute names: forward(wav, lengths) -> (enc (B, D, T'), enc_len); preprocessor; encoder; head."""

    def __init__(self):
        self.decoding = _FakeDecoding()
        self.head = object()
        self.forward_calls = []
        self.used_fp32_path = False

    def preprocessor(self, x, lens):
        self.used_fp32_path = True
        return x[:, None, :], lens

    def encoder(self, feats, lens):
        import torch

        return torch.zeros(feats.shape[0], 4, feats.shape[-1] // 160, dtype=torch.float16), lens // 160

    def forward(self, x, lens):
        import torch

        self.forward_calls.append((tuple(x.shape), lens.tolist(), x.dtype))
        return torch.zeros(x.shape[0], 4, x.shape[1] // 160, dtype=torch.float16), lens // 160


def test_gigaam_tensor_path_batch_one_and_padding():
    asr = _FakeGigaAM()
    judge = J.GigaAMJudge(asr, "cpu", "upstream", batch=1)
    out = judge.transcribe_waves([tone(1.0), tone(0.5)])
    assert out == ["len100", "len50"]
    assert [c[0] for c in asr.forward_calls] == [(1, 16000), (1, 8000)]
    assert judge.info()["encoder_output_dtypes_seen"] == ["torch.float16"]
    out = judge.transcribe_waves([tone(1.0), tone(0.5)], batch=2)        # zero-padded batch with true lengths
    assert asr.forward_calls[-1][:2] == ((2, 16000), [16000, 8000]) and out == ["len100", "len50"]
    fp32 = J.GigaAMJudge(_FakeGigaAM(), "cpu", "fp32", batch=1)
    fp32.transcribe_waves([tone(0.5)])
    assert fp32.asr.used_fp32_path and not fp32.asr.forward_calls
    with pytest.raises(EvalError):
        J.GigaAMJudge(asr, "cpu", "bf16")
    assert judge.identity()["effective_precision"] == "fp32"              # upstream autocast is CUDA only
    assert J.GigaAMJudge(asr, "cuda", "upstream").effective_precision() == "fp16_autocast_encoder"


def test_gigaam_refuses_clips_beyond_its_position_table():
    asr = _FakeGigaAM()
    judge = J.GigaAMJudge(asr, "cpu", "upstream", batch=1)
    assert judge.max_seconds == pytest.approx(J.GIGAAM_POS_FRAMES * J.GIGAAM_FRAME_S - 1.0)
    long = np.zeros(int((judge.max_seconds + 1.0) * 16000), dtype=np.float32)
    out = judge.transcribe_waves([tone(1.0), long, tone(0.5)])
    assert out == ["len100", "", "len50"] and len(asr.forward_calls) == 2
    assert judge.info()["too_long_clips_skipped"] == 1


def test_gigaam_needs_a_verified_download(tmp_path):
    with pytest.raises(EvalError, match="download.json"):
        J.download_record(tmp_path, "gigaam", verify=False)
    pin = DL.PINS["gigaam"]
    (tmp_path / "download.json").write_text(json.dumps({"repo": pin["repo"], "revision": "0" * 40}))
    with pytest.raises(EvalError, match="pinned"):
        J.download_record(tmp_path, "gigaam", verify=False)


# --------------------------------------------------------------------------------------------- navai Whisper (tiny)

class _Proc:
    def __init__(self):
        from transformers import WhisperFeatureExtractor

        self.feature_extractor = WhisperFeatureExtractor()
        self.decoded = []

    def batch_decode(self, ids, skip_special_tokens=True):
        rows = [" ".join(str(int(t)) for t in row) for row in ids]
        self.decoded.append(len(rows))
        return [r + " <|0.00|>" for r in rows]


def tiny_whisper():
    import torch
    from transformers import GenerationConfig, WhisperConfig, WhisperForConditionalGeneration

    cfg = WhisperConfig(vocab_size=51865, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=80,
                        max_source_positions=1500, max_target_positions=448, decoder_start_token_id=50258,
                        pad_token_id=50257, bos_token_id=50257, eos_token_id=50257)
    torch.manual_seed(0)
    model = WhisperForConditionalGeneration(cfg).eval()
    model.generation_config = GenerationConfig(
        decoder_start_token_id=50258, pad_token_id=50257, bos_token_id=50257, eos_token_id=50257, max_length=12,
        no_repeat_ngram_size=4, is_multilingual=True, lang_to_id={"<|uz|>": 50337, "<|en|>": 50259},
        task_to_id={"transcribe": 50359, "translate": 50358}, no_timestamps_token_id=50363,
        max_initial_timestamp_index=50, prev_sot_token_id=50361)
    return model


@needs_tf
def test_whisper_fixed_batch_and_long_form():
    model = tiny_whisper()
    calls = []
    real = model.generate

    def spy(*args, **kw):
        feats = args[0] if args else kw["input_features"]
        calls.append((tuple(feats.shape), kw.get("return_timestamps", False), kw.get("language"), kw.get("num_beams")))
        return real(*args, **kw)

    model.generate = spy
    proc = _Proc()
    judge = J.WhisperJudge(model, proc, "cpu", "fp32", batch=4)
    waves = [tone(2.0), tone(3.0, 300), tone(31.0), tone(1.0, 400), tone(2.5, 500)]
    out = judge.transcribe_waves(waves)
    assert len(out) == 5 and all(isinstance(t, str) and "<|" not in t for t in out)
    short = [c for c in calls if not c[1]]
    long = [c for c in calls if c[1]]
    assert [c[0] for c in short] == [(4, 80, 3000)]               # the 4 short clips: one full batch
    assert len(long) == 1 and long[0][0][0] == 1 and long[0][0][2] > 3000   # the 31 s clip: long-form, alone
    assert all(c[2] == "uz" and c[3] == 1 for c in calls)
    assert judge.info()["long_form_clips"] == 1
    again = judge.transcribe_waves([waves[0]])                     # alone: padded to batch 4 with copies
    assert calls[-1][0] == (4, 80, 3000) and again == [out[0]]     # same shape, same text as in the full batch


# --------------------------------------------------------------------------------------------- download

def test_download_hf_verifies_pins_and_skips_when_done(tmp_path, monkeypatch):
    files = {"config.json": b"{}", "modeling_gigaam.py": b"# code", "pytorch_model.bin": b"w" * 10,
             "README.md": b"card"}
    import hashlib

    pin = dict(DL.PINS["gigaam"], sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    monkeypatch.setitem(DL.PINS, "gigaam", pin)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    calls = []

    def fake_snapshot(repo_id, revision, local_dir, allow_patterns):
        calls.append((repo_id, revision, tuple(allow_patterns)))
        d = Path(local_dir)
        for k, v in files.items():
            (d / k).write_bytes(v)
        (d / ".cache").mkdir(exist_ok=True)
        (d / ".cache" / "meta").write_text("hub metadata")

    rec = DL.download_hf("gigaam", tmp_path, snapshot=fake_snapshot)
    assert calls == [(pin["repo"], pin["revision"], tuple(pin["allow_patterns"]))]
    assert set(rec["files"]) == set(files) and rec["pinned_sha256_ok"]
    assert json.loads((tmp_path / pin["dir"] / "download.json").read_text())["revision"] == pin["revision"]
    DL.download_hf("gigaam", tmp_path, snapshot=fake_snapshot)
    assert len(calls) == 1                                        # verified folder: no second download
    assert J.download_record(tmp_path / pin["dir"], "gigaam", verify=True)["rehashed"]
    rec_path = tmp_path / pin["dir"] / "download.json"
    rec2 = json.loads(rec_path.read_text())
    (tmp_path / pin["dir"] / "tokenizer.json").write_bytes(b"ids -> text")     # an unpinned file in the record
    rec2["files"]["tokenizer.json"] = {"sha256": sha256_file(tmp_path / pin["dir"] / "tokenizer.json"), "size": 11}
    rec_path.write_text(json.dumps(rec2))
    assert "tokenizer.json" in J.download_record(tmp_path / pin["dir"], "gigaam", verify=True)["sha256"]
    (tmp_path / pin["dir"] / "tokenizer.json").write_bytes(b"other mapping")
    with pytest.raises(EvalError, match="recorded in download.json"):
        J.download_record(tmp_path / pin["dir"], "gigaam", verify=True)
    (tmp_path / pin["dir"] / "tokenizer.json").unlink()
    with pytest.raises(EvalError, match="missing"):
        J.download_record(tmp_path / pin["dir"], "gigaam", verify=False)
    del rec2["files"]["tokenizer.json"]
    rec_path.write_text(json.dumps(rec2))
    (tmp_path / pin["dir"] / "pytorch_model.bin").write_bytes(b"tampered")
    with pytest.raises(EvalError, match="pinned"):
        J.download_record(tmp_path / pin["dir"], "gigaam", verify=True)


def test_download_hf_refuses_a_mismatch_and_offline_mode(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def bad_snapshot(repo_id, revision, local_dir, allow_patterns):
        for k in DL.PINS["gigaam"]["sha256"]:
            (Path(local_dir) / k).write_bytes(b"not the pinned bytes")

    with pytest.raises(EvalError, match="pinned sha256"):
        DL.download_hf("gigaam", tmp_path, snapshot=bad_snapshot)
    assert not (tmp_path / DL.PINS["gigaam"]["dir"] / "download.json").exists()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(EvalError, match="HF_HUB_OFFLINE"):
        DL.download_hf("navai", tmp_path, snapshot=bad_snapshot)


@needs_tf
def test_copy_core_char_from_a_fake_asr_run(tmp_path, monkeypatch):
    asr_root = tmp_path / "asr"
    src = tiny_ctc_dir(asr_root / "experiments", CORE_VOCAB, "core_char_s1")
    (src / "encoder" / "config.json").rename(tmp_path / "xlsr_config.json")
    (src / "encoder").rmdir()
    best = json.loads((src / "best.json").read_text())
    man = json.loads((src / "run_manifest.json").read_text())
    monkeypatch.setitem(DL.CORE, "best_model_sha256", best["sha256"])
    monkeypatch.setitem(DL.CORE, "tokenizer_sha256", man["tokenizer"]["sha256"])
    monkeypatch.setitem(DL.CORE, "encoder_config_sha256", sha256_file(tmp_path / "xlsr_config.json"))
    root = tmp_path / "repo"
    large = root / "models" / "asr" / "large_char_s1"
    (large / "encoder").mkdir(parents=True)
    (large / "encoder" / "config.json").write_bytes((tmp_path / "xlsr_config.json").read_bytes())
    (large / "run_manifest.json").write_text(json.dumps(man))           # same encoder revision as CORE
    rec = DL.copy_core_char(root, src, asr_hf_home=tmp_path / "no_hf_cache")
    dst = root / DL.CORE["dir"]
    assert rec["best_model_sha256"] == best["sha256"] and (dst / "tokenizer" / "vocab.json").is_file()
    assert rec["encoder_config_source"].endswith("config.json") and (dst / "encoder" / "config.json").is_file()
    assert json.loads((dst / "download.json").read_text())["tokenizer_sha256"] == man["tokenizer"]["sha256"]
    monkeypatch.setattr(J, "CORE_SHA256", best["sha256"])
    monkeypatch.setattr(J, "CORE_ENCODER_CONFIG_SHA256", DL.CORE["encoder_config_sha256"])
    judge = J.load_judge("core_char", model_dir=dst, device="cpu")       # the copy loads as a judge
    assert judge.info()["model_sha256"] == best["sha256"]
    monkeypatch.setitem(DL.CORE, "encoder_config_sha256", "0" * 64)
    (dst / "encoder" / "config.json").unlink()
    with pytest.raises(EvalError, match="config.json"):                    # an encoder config that is not pinned
        DL.copy_core_char(root, src, asr_hf_home=tmp_path / "no_hf_cache")
    monkeypatch.setitem(DL.CORE, "best_model_sha256", "0" * 64)
    with pytest.raises(EvalError, match="pinned CORE"):
        DL.copy_core_char(root, src, asr_hf_home=tmp_path / "no_hf_cache")


FAKE_MODELING = '''
"""Stand-in for GigaAM's modeling_gigaam.py (test only): same class path, same attribute names."""
import torch
from torch import nn


class FeatureExtractor(nn.Module):
    def __init__(self, sample_rate, features, **kwargs):
        super().__init__()
        self.register_buffer("window", torch.ones(4))       # a persistent buffer the checkpoint may lack

    def forward(self, x, lengths):
        return x[:, None, :].repeat(1, 2, 1), lengths


class Encoder(nn.Module):
    def __init__(self, feat_in, d_model):
        super().__init__()
        self.proj = nn.Linear(feat_in, d_model)

    def forward(self, feats, lengths):
        return self.proj(feats.transpose(1, 2)[:, ::160]).transpose(1, 2), lengths // 160


class Head(nn.Module):
    def __init__(self, feat_in, num_classes):
        super().__init__()
        self.lin = nn.Linear(feat_in, num_classes)


class Tok(list):
    pass


class Decoding:
    def __init__(self, vocabulary):
        self.tokenizer = Tok(vocabulary)
        self.blank_id = len(vocabulary)

    def decode(self, head, enc, lens):
        return [("x" * int(n), [], []) for n in lens]


class GigaAMASR(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from hydra.utils import instantiate
        self.cfg = cfg
        self.preprocessor = instantiate(cfg.preprocessor)
        self.encoder = instantiate(cfg.encoder)
        self.head = instantiate(cfg.head)
        self.decoding = instantiate(cfg.decoding)

    def forward(self, x, lengths):
        f, fl = self.preprocessor(x, lengths)
        return self.encoder(f, fl)
'''


@pytest.mark.skipif(importlib.util.find_spec("hydra") is None, reason="hydra-core not installed (envs/eval has it)")
def test_gigaam_direct_loader_with_a_stand_in_module(tmp_path, monkeypatch):
    import hashlib

    import torch

    d = tmp_path / "gigaam"
    d.mkdir()
    (d / "modeling_gigaam.py").write_text(FAKE_MODELING, encoding="utf-8")
    vocab = [" ", "'", *"abcdefghijklmnopqrstuvwxyz"] + [chr(0x430 + i) for i in range(42)]
    cfg = {"model": {"_target_": "modeling_gigaam.GigaAMASR", "cfg": {
        "preprocessor": {"_target_": "modeling_gigaam.FeatureExtractor", "sample_rate": 16000, "features": 2},
        "encoder": {"_target_": "modeling_gigaam.Encoder", "feat_in": 2, "d_model": 4},
        "head": {"_target_": "modeling_gigaam.Head", "feat_in": 4, "num_classes": 71},
        "decoding": {"_target_": "modeling_gigaam.Decoding", "vocabulary": vocab}}}}
    (d / "config.json").write_text(json.dumps({"model_type": "gigaam", "cfg": cfg}), encoding="utf-8")
    torch.manual_seed(0)
    state = {"model.encoder.proj.weight": torch.randn(4, 2), "model.encoder.proj.bias": torch.zeros(4),
             "model.head.lin.weight": torch.randn(71, 4), "model.head.lin.bias": torch.zeros(71)}
    torch.save(state, d / "pytorch_model.bin")
    (d / "README.md").write_text("card", encoding="utf-8")
    pin = dict(DL.PINS["gigaam"], sha256={f: hashlib.sha256((d / f).read_bytes()).hexdigest()
                                          for f in DL.PINS["gigaam"]["sha256"]})
    monkeypatch.setitem(DL.PINS, "gigaam", pin)
    (d / "download.json").write_text(json.dumps({"repo": pin["repo"], "revision": pin["revision"]}))
    monkeypatch.delitem(sys.modules, "modeling_gigaam", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    judge = J.load_judge("gigaam", model_dir=d, device="cpu")
    info = judge.info()
    assert info["loader"] == "direct" and info["missing_keys_recomputed"] == ["preprocessor.window"]
    assert torch.equal(judge.asr.encoder.proj.weight, state["model.encoder.proj.weight"])
    assert judge.transcribe_waves([tone(1.0), tone(0.5)]) == ["x" * 100, "x" * 50]
    judge.close()
    torch.save({**state, "model.extra.weight": torch.zeros(1)}, d / "pytorch_model.bin")
    pin["sha256"]["pytorch_model.bin"] = sha256_file(d / "pytorch_model.bin")
    monkeypatch.delitem(sys.modules, "modeling_gigaam", raising=False)
    with pytest.raises(EvalError, match="does not fit"):
        J.load_judge("gigaam", model_dir=d, device="cpu")
