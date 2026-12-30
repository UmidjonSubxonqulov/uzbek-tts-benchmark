"""ASR helpers: CER, duration batching, and the offline CHAR CTC loader (CONTRACTS 3.4).

The loader is tested with a tiny randomly initialised Wav2Vec2ForCTC written into a temporary model folder.
`UZTTS_SLOW=1` also loads the real LARGE char model on the CPU from the ASR folder `$UZTTS_ASR_ROOT` (read in place).
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prep import asr as P  # noqa: E402
from third_party.asr_ctc.units import BLANK, WORD_SEP, conv_output_frames, dir_sha256  # noqa: E402

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
VOCAB = [BLANK, WORD_SEP, *"abcdefghijklmnopqrstuvwxyz", "\u02bb", "\u02bc"]
ASR_RUN = Path(os.environ.get("UZTTS_ASR_ROOT") or "UZTTS_ASR_ROOT-not-set", "experiments", "large_char_s1")
ASR_ENCODER_CONFIG = Path(ASR_RUN.parents[1], ".cache/huggingface/hub/models--facebook--wav2vec2-xls-r-300m/"
                          "snapshots/1a640f32ac3e39899438a2931f9924c02f080a54/config.json")


def _lev(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def test_edit_distance_matches_reference():
    rng = random.Random(3)
    alphabet = "abc oʻ"
    for _ in range(300):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        b = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        assert P._edit_distance_np(a, b) == _lev(a, b)
        assert P.edit_distance(a, b) == _lev(a, b)


def test_cer_definition():
    assert P.cer("salom dunyo", "salom dunyo") == 0.0
    assert P.cer("salom dunyo", "salomdunyo") == pytest.approx(1 / 11)   # spaces count, as jiwer.cer
    assert P.cer("", "") == 0.0 and P.cer("", "a") == 1.0
    assert P.cer("ab", "") == 1.0


def test_batches_by_duration():
    durs = [5.0, 20.0, 1.0, 10.0, 10.0, 2.0, 30.0]
    batches = P.batches_by_duration(durs, budget_s=40.0)
    assert sorted(i for b in batches for i in b) == list(range(len(durs)))
    for b in batches:
        assert len(b) == 1 or max(durs[i] for i in b) * len(b) <= 40.0
    assert batches[0] == [6]                                   # 30 s alone; longest first
    assert len(P.batches_by_duration([1.0] * 100, 1000.0, max_items=64)[0]) == 64


class _Activations:
    """Stand-in for the GPU tensors a forward pass holds in its frames."""


class _OomModel:
    """Runs out of memory for batches of more than one wave and for any wave longer than 10 samples.

    Every call records whether it runs inside an exception handler and whether the activations of all earlier
    failed calls are already freed: the halving retry must run after the handler, with that memory released."""

    def __init__(self) -> None:
        import torch

        self.device = torch.device("cpu")
        self.failed: list = []
        self.calls: list[tuple[int, bool, bool]] = []

    def log_probs(self, waves):
        import weakref

        import torch

        self.calls.append((len(waves), sys.exc_info()[0] is None, all(ref() is None for ref in self.failed)))
        held = _Activations()                    # referenced only by this frame
        if len(waves) > 1 or len(waves[0]) > 10:
            self.failed.append(weakref.ref(held))
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        return [np.full((len(w), 3), float(len(w)), np.float32) for w in waves]


def test_oom_retry_runs_outside_the_handler_with_the_failed_batch_freed():
    model = _OomModel()
    lens = {"a": 4, "b": 3, "c": 20, "d": 2}
    out = list(P.run_batches(model, list(lens), lambda k: np.zeros(lens[k], np.float32),
                             [1.0, 1.0, 1.0, 1.0], budget_s=100.0))
    assert [k for k, _ in out] == ["a", "b", "c", "d"]
    got = dict(out)
    assert got["c"] is None                                     # out of memory alone -> failed, the others kept
    assert all(got[k].shape == (lens[k], 3) for k in "abd")
    assert [n for n, _, _ in model.calls] == [4, 2, 1, 1, 2, 1, 1]
    assert all(outside for _, outside, _ in model.calls)
    assert all(freed for _, _, freed in model.calls)


# --------------------------------------------------------------------------------------------- loader

def _tiny_model_dir(tmp: Path) -> Path:
    import torch
    from transformers import Wav2Vec2Config

    from third_party.asr_ctc.model import build_model_offline

    d = tmp / "run"
    (d / "tokenizer").mkdir(parents=True)
    (d / "encoder").mkdir()
    (d / "tokenizer" / "vocab.json").write_text(json.dumps(VOCAB, ensure_ascii=False), encoding="utf-8")
    (d / "tokenizer" / "meta.json").write_text(json.dumps({"name": "char", "kind": "char", "vocab_size": 30,
                                                           "blank_id": 0, "word_sep": "|"}), encoding="utf-8")
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=48,
                         conv_dim=(16,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
                         do_stable_layer_norm=True, feat_extract_norm="layer")
    cfg.to_json_file(str(d / "encoder" / "config.json"))
    settings = {"encoder": "facebook/wav2vec2-xls-r-300m", "encoder_revision": "x", "ctc_loss_reduction": "mean",
                "layerdrop": 0.0, "mask_time_prob": 0.05, "mask_feature_prob": 0.0, "attn_implementation": "sdpa"}
    torch.manual_seed(0)
    model = build_model_offline(d / "encoder" / "config.json", settings, 30)
    torch.save(model.state_dict(), d / "best_model.pt")
    from prep.common import sha256_file

    (d / "best.json").write_text(json.dumps({"step": 1, "sha256": sha256_file(d / "best_model.pt")}), encoding="utf-8")
    manifest = {"run_id": "tiny", "config": {"model": settings, "precision": "bf16", "normalize_audio": True},
                "tokenizer": {"sha256": dir_sha256(d / "tokenizer"), "vocab_size": 30}}
    (d / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
def test_offline_loader_and_batched_log_probs(tmp_path):
    d = _tiny_model_dir(tmp_path)
    m = P.load_model(d, "cpu")
    assert m.precision == "fp32" and m.tokenizer.vocab_size == 30
    rng = np.random.default_rng(0)
    waves = [rng.standard_normal(32000).astype(np.float32) * 0.1, rng.standard_normal(20000).astype(np.float32)]
    out = m.log_probs(waves)
    assert [o.shape for o in out] == [(conv_output_frames(32000), 30), (conv_output_frames(20000), 30)]
    assert np.allclose(np.exp(out[0]).sum(axis=1), 1.0, atol=1e-4)
    alone = m.log_probs([waves[1]])[0]
    assert np.max(np.abs(alone - out[1])) < 1e-3              # padding with an attention mask changes nothing
    assert isinstance(m.greedy_text(out[0]), str)
    keys = ["a", "b"]
    got = dict(P.run_batches(m, keys, {"a": waves[0], "b": waves[1]}.__getitem__, [2.0, 1.25], budget_s=100.0))
    assert set(got) == {"a", "b"} and got["b"].shape == out[1].shape


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
def test_loader_refuses_wrong_checksums(tmp_path):
    from third_party.asr_ctc.model import AsrModelError, load_char_model

    d = _tiny_model_dir(tmp_path)
    best = json.loads((d / "best.json").read_text())
    (d / "best.json").write_text(json.dumps({**best, "sha256": "0" * 64}))
    with pytest.raises(AsrModelError, match="sha256"):
        load_char_model(d)
    (d / "best.json").write_text(json.dumps(best))
    (d / "tokenizer" / "extra.txt").write_text("x")
    with pytest.raises(AsrModelError, match="tokenizer"):
        load_char_model(d)


@pytest.mark.skipif(os.environ.get("UZTTS_SLOW") != "1", reason="slow: set UZTTS_SLOW=1")
@pytest.mark.skipif(not (ASR_RUN / "best_model.pt").is_file() or not ASR_ENCODER_CONFIG.is_file(),
                    reason="ASR LARGE char model not on this machine (set UZTTS_ASR_ROOT)")
def test_slow_real_large_char_model_on_cpu():
    m = P.load_model(ASR_RUN, "cpu", encoder_config=ASR_ENCODER_CONFIG)
    assert m.tokenizer.vocab_size == 30 and m.model_sha256 == json.loads((ASR_RUN / "best.json").read_text())["sha256"]
    t = np.arange(32000) / 16000
    wave = (0.1 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
    lp = m.log_probs([wave])[0]
    assert lp.shape == (conv_output_frames(32000), 30) == (99, 30)
    assert np.isfinite(lp).all()
    text = m.greedy_text(lp)
    assert set(text) <= set("abcdefghijklmnopqrstuvwxyz\u02bb\u02bc ")


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")
def test_load_model_reports_config_problems_as_prep_errors(tmp_path):
    import torch

    from prep.common import PrepError

    d = _tiny_model_dir(tmp_path)
    if not torch.cuda.is_available():
        with pytest.raises(PrepError, match="CUDA is not available"):
            P.load_model(d, "cuda")
    (d / "best_model.pt").write_bytes(b"changed")
    with pytest.raises(PrepError, match="sha256"):
        P.load_model(d, "cpu")
