"""recipes/trackc/pins.py: pin formats, cross-recipe consistency, system definitions, generation defaults and the
smoke sentences (our own text, no 6-gram shared with TTS-Eval; only a count is computed, nothing is printed)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.m3m5_vits import pins as VP  # noqa: E402
from recipes.m6_f5.common import WEIGHTS  # noqa: E402
from recipes.m6_f5.text import check_text_norm  # noqa: E402
from recipes.trackc import envcheck as EC  # noqa: E402
from recipes.trackc import pins as P  # noqa: E402
from recipes.trackc.testing import FakeGenConfig  # noqa: E402

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
TTS_EVAL = ROOT / "data" / "tts_eval" / "tts_eval_v1.jsonl"


def test_revisions_and_hashes_have_the_right_format():
    for rev in (P.OMNIVOICE_REVISION, P.F5UZ_REVISION, P.OMNIVOICE_CODE["git_tag_commit"], P.MMS["revision"]):
        assert HEX40.match(rev), rev
    for files in (P.OMNIVOICE_FILES, P.F5UZ_FILES):
        for name, (size, sha) in files.items():
            assert isinstance(size, int) and size > 0 and HEX64.match(sha), name
    for sha in (P.OMNIVOICE_CODE["wheel_sha256"], P.OMNIVOICE_RECORD["sha256"], P.OMNIVOICE_RECORD["models/omnivoice.py"],
                P.MMS["weights_sha256"]):
        assert HEX64.match(sha)
    assert set(P.OMNIVOICE_BIG) <= set(P.OMNIVOICE_FILES) and set(P.F5UZ_BIG) <= set(P.F5UZ_FILES)
    assert set(P.OMNIVOICE_HEADERS) == set(P.OMNIVOICE_BIG) and set(P.F5UZ_HEADERS) == set(P.F5UZ_BIG)
    total = sum(s for s, _ in P.OMNIVOICE_FILES.values())
    assert 3.2e9 < total < 3.35e9                          # ~3.27 GB, as the design states
    assert not any(n.endswith(".gitattributes") or n.startswith("samples/") for n in [*P.OMNIVOICE_FILES, *P.F5UZ_FILES])


def test_f5uz_vocab_is_the_f5_base_vocab_pin():
    base = WEIGHTS["f5tts_v1_base"]["files"]["F5TTS_v1_Base/vocab.txt"]
    assert P.F5UZ_FILES["vocab.txt"] == (base["size"], base["sha256"])
    assert P.F5UZ_HEADERS["model.safetensors"]["key_prefix"] == "ema_model."
    assert P.F5UZ_HEADERS["model.safetensors"]["text_embed_rows"] == 2545 + 1   # 2545 vocab tokens + filler id


def test_mms_values_come_from_the_vits_pins():
    assert P.MMS["repo"] == VP.MMS_HF_REPO == "facebook/mms-tts-uzb-script_cyrillic"
    assert P.MMS["revision"] == VP.MMS_HF_REVISION
    assert P.MMS["weights_sha256"] == VP.MMS_HF_FILES["model.safetensors"][1]
    assert P.MMS["weights_sha256"].startswith("ef0592f8") and P.MMS["weights_sha256"].endswith("fcc7")
    assert P.SYSTEMS["trackc_mms_zeroshot"]["ckpt"] == VP.MMS_HF_DIR.as_posix()
    assert P.MMS_DOWNLOAD_JSON == VP.MMS_DIR / "download.json"


def test_every_system_is_complete():
    models = {"mms", "omnivoice", "f5uz"}
    assert set(P.SYSTEMS) == {"trackc_mms_zeroshot", "trackc_omnivoice_design", "trackc_omnivoice_fzref",
                              "trackc_f5uz_fzref"}
    for name, d in P.SYSTEMS.items():
        assert re.match(r"^trackc_[a-z0-9_]+$", name)
        assert d["model"] in models
        assert d["env"] in ("envs/vits", "envs/f5", P.ENV_OMNIVOICE.as_posix())
        assert (ROOT / d["env"]).is_dir(), d["env"]
        assert d["prompt"] in ("none", "P0") or d["prompt"].startswith("P1:")
        assert isinstance(d["licence"], str) and len(d["licence"]) > 10
        assert P.TRAINING_DATA[d["model"]]
        if d["model"] == "omnivoice":
            assert d["mode"] in ("design", "clone") and d["language"] == P.OMNIVOICE_CALL["language"] == "uz"
            assert (d["mode"] == "design") == (d["prompt"] == "P0")
            assert d.get("instruct") == ("female" if d["mode"] == "design" else None)
            assert "CC-BY-NC" in d["licence"] and "Higgs" in d["licence"] and "Apache-2.0" in d["licence"]
        else:
            assert d["recipe"].endswith(" synth") and d["ckpt"].startswith("models/")
    f5 = P.SYSTEMS["trackc_f5uz_fzref"]
    assert (f5["weights"], f5["variant"]) == ("ema", "A")
    assert f5["ckpt"] == "models/trackc/f5_uzbek/hf/model.safetensors"
    assert f5["vocab"] == "models/trackc/f5_uzbek/hf/vocab.txt"
    assert P.OMNIVOICE_SYSTEMS == ("trackc_omnivoice_design", "trackc_omnivoice_fzref")
    with pytest.raises(ValueError, match="unknown"):
        P.system("trackc_nope")


def test_generation_defaults_are_the_omnivoice_0_2_1_values():
    assert P.OMNIVOICE_GEN == {
        "num_step": 32, "guidance_scale": 2.0, "t_shift": 0.1, "layer_penalty_factor": 5.0,
        "position_temperature": 5.0, "class_temperature": 0.0, "denoise": True, "preprocess_prompt": True,
        "postprocess_output": True, "audio_chunk_duration": 15.0, "audio_chunk_threshold": 30.0, "pad_duration": 0.1,
        "fade_duration": 0.1}
    assert P.OMNIVOICE_CALL == {"speed": None, "duration": None, "normalize_text": False, "dtype": "float16",
                                "language": "uz", "batch_size": 1}
    assert EC.gen_config_mismatches(FakeGenConfig) == {}


def test_generation_defaults_equal_the_installed_package_when_present():
    omnivoice = pytest.importorskip("omnivoice")            # only in envs/trackc/omnivoice on the cluster
    assert omnivoice.__version__ == P.OMNIVOICE_CODE["version"]
    assert EC.gen_config_mismatches(omnivoice.OmniVoiceGenerationConfig) == {}


def _grams(text: str, n: int = 6) -> set[str]:
    w = re.findall(r"\w[\w']*", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def test_smoke_sentences_are_own_text_norm_with_a_long_paragraph():
    assert len(P.SMOKE_SENTENCES) == 4
    for s in P.SMOKE_SENTENCES:
        assert check_text_norm(s) == s                       # canonical text_norm
    assert all(len(s) < 60 for s in P.SMOKE_SENTENCES[:3])
    long = P.SMOKE_SENTENCES[3]
    assert 600 <= len(long) <= 750                           # ~45 s at ~14 characters per second
    assert len(long) / 14.0 > P.OMNIVOICE_GEN["audio_chunk_threshold"]


def test_smoke_sentences_share_no_6gram_with_tts_eval():
    if not TTS_EVAL.is_file():
        pytest.skip("TTS-Eval v1 not present")
    ev: set[str] = set()
    for line in TTS_EVAL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ev |= _grams(json.loads(line)["text_norm"])
    shared = sum(len(_grams(s) & ev) for s in P.SMOKE_SENTENCES)
    assert shared == 0                                        # a count only; no text is shown


def test_anchors_and_sets():
    names = [a[0] for a in P.ANCHORS]
    assert names == ["ground_truth", "m4_matcha_B_full_s1", "m4_matcha_B_full_s2", "m4_matcha_B_full_s3",
                     "m6_f5_A_s1", "m6_f5_Asyl_s1"]
    assert dict((a[0], a[2]) for a in P.ANCHORS)["ground_truth"] == ("feruza_test",)
    assert P.SETS == {"tts_eval": "data/tts_eval/tts_eval_v1.jsonl", "feruza_test": "data/manifests/feruza_test.jsonl"}
    assert P.F5_REF_ID == "fz_train_023-115_0" and P.F5_REF_SHA_PREFIX == "42d3dcc7"
    with pytest.raises(ValueError):
        P.model_spec("mms")
    assert P.model_spec("omnivoice")["repo"] == "k2-fsa/OmniVoice" and P.model_spec("f5uz")["dir"] == P.F5UZ_DIR
