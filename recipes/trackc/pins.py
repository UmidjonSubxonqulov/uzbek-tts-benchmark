"""Pinned sources, file hashes, settings and system definitions of Track C (D-034; recipes/trackc/README.md).

Standard library only. Facts were checked on 2026-12-03 against the Hugging Face API (`/api/models/<id>/tree/<rev>`:
sizes and the LFS sha256 of the large files), the small files themselves at `resolve/<rev>` (sha256 computed), the
safetensors headers (tensor counts only, read with an HTTP range request; no weights), PyPI (wheel sha256) and the
omnivoice 0.2.1 wheel's own source and RECORD. No weights are on the laptop: `python -m recipes.trackc.run download`
fetches them on the cluster login node and checks every size and sha256 below.

`SYSTEMS` is the single source of truth for every Track C system's settings. The command line never overrides a
model setting; the only per-run choices are the text set, the ids, the output folder, the device and the seed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from recipes.m3m5_vits import pins as _vits

# --------------------------------------------------------------------------------------------- paths (repo-relative)

MODELS_ROOT = Path("models") / "trackc"
OMNIVOICE_DIR = MODELS_ROOT / "omnivoice" / "hf"
F5UZ_DIR = MODELS_ROOT / "f5_uzbek" / "hf"
ENV_OMNIVOICE = Path("envs") / "trackc" / "omnivoice"
DOWNLOAD_JSON = {"omnivoice": MODELS_ROOT / "omnivoice" / "download.json",
                 "f5uz": MODELS_ROOT / "f5_uzbek" / "download.json"}
MMS_DOWNLOAD_JSON = _vits.MMS_DIR / "download.json"
TEXT_CHECK_DIR = Path("experiments") / "trackc" / "text_check"
F5_REFERENCE_JSON = Path("data") / "processed" / "f5" / "reference.json"
F5_PROCESSED_VOCAB = Path("data") / "processed" / "f5" / "vocab.txt"
SETS = {"tts_eval": "data/tts_eval/tts_eval_v1.jsonl", "feruza_test": "data/manifests/feruza_test.jsonl"}

# --------------------------------------------------------------------------------------------- OmniVoice (k2-fsa)

OMNIVOICE_REPO = "k2-fsa/OmniVoice"
OMNIVOICE_REVISION = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"  # 2026-11-20 (that commit only touched a card)
# file -> (size in bytes, sha256). Large files: the LFS sha256 of the tree API; small files: computed from
# resolve/<revision>. The .gitattributes files are not downloaded.
OMNIVOICE_FILES: dict[str, tuple[int, str]] = {
    "model.safetensors": (2_450_344_112, "730839316de585f4c8298ec0e1712efc10fb19c6fa4e36eb741cb8d51ebcf6aa"),
    # = bosonai/higgs-audio-v2-tokenizer @ 815a03f1
    "audio_tokenizer/model.safetensors": (805_665_628,
                                          "fe7c5e8785e0a05833e1bfc3e002ec7f55af21e306b2e7154a448c1f54ccfb0d"),
    "tokenizer.json": (11_423_986, "408f669b7e2b045fdf54201d815bd364e6667dbd845115da81239c40bc6dcfd1"),
    "config.json": (2238, "5e359117e13b420c5e0c925d4aba650d624767131f1d1746928f8b850d5dc372"),
    "tokenizer_config.json": (533, "49f78845596a82bf15c83673794bdf9f76f812b11f60ab6a2239d9be65b00676"),
    "chat_template.jinja": (4168, "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"),
    "README.md": (9424, "b5d645a1874baa96a460a0e3a7d5a262811d682d04ce235878a16d5fed287fd3"),
    "audio_tokenizer/config.json": (2531, "eefb20806f7104e77c9a5277c9df0f9bb8826b08eb1d4e8ab2b9829b6ef9fac1"),
    # DacFeatureExtractor, 24 kHz, hop 960 (25 audio frames per second)
    "audio_tokenizer/preprocessor_config.json": (206,
                                                 "ae61eea88558608ee2fa86d2aec9fce8d99a5ff75d09cb7651ccce21ae1d9084"),
    "audio_tokenizer/LICENSE": (9171, "ac933dc084d119bd20401956b90d11ae87c248b2da62622cd580d82cdf2fa049"),
    "audio_tokenizer/README.md": (734, "e812bef85f582c8e6f54364d699ff74f0e9eb137a9e71bf2ebc1525198f09c4f"),
}
OMNIVOICE_BIG = ("model.safetensors", "audio_tokenizer/model.safetensors")
# safetensors headers (tensor count, total elements); read with a range request, recorded in the system card
OMNIVOICE_HEADERS = {"model.safetensors": {"tensors": 313, "elements": 612_577_288},
                     "audio_tokenizer/model.safetensors": {"tensors": 527, "elements": 201_400_553}}
OMNIVOICE_LICENCE = ("CC-BY-NC (weights; model card: 'licensed under the CC-BY-NC due to constraints from its training "
                     "data (e.g., Emilia)'; the HF metadata licence field is empty) + Boson Higgs Audio 2 Community "
                     "License (bundled audio_tokenizer/) + Apache-2.0 (code)")
OMNIVOICE_LICENCE_EVIDENCE = {"file": "README.md", "sha256": OMNIVOICE_FILES["README.md"][1],
                              "tokenizer_licence_file": "audio_tokenizer/LICENSE",
                              "tokenizer_licence_sha256": OMNIVOICE_FILES["audio_tokenizer/LICENSE"][1]}
OMNIVOICE_CODE: dict[str, str] = {
    "package": "omnivoice", "version": "0.2.1", "wheel": "omnivoice-0.2.1-py3-none-any.whl",
    "wheel_sha256": "23f113ef51116a16308b55c4c2ac9c08efca7dfb594802f5c8adfb7523313ccc",
    "git_tag_commit": "5ba967c4d5b0f08244ae856b033eea583d1e4517", "licence": "Apache-2.0",
}
# The wheel's RECORD, restricted to the 46 files under omnivoice/: sha256 of the sorted "path,hash\n" lines (the
# hash field exactly as in RECORD, "sha256=<urlsafe b64>"). check-env recomputes it from the installed RECORD and
# checks every installed file against its RECORD hash. models/omnivoice.py is recorded for the provenance header.
OMNIVOICE_RECORD = {"dist_info": "omnivoice-0.2.1.dist-info", "prefix": "omnivoice/", "files": 46,
                    "sha256": "0f21ab71d2464f3c7c705e9688d55925c95cb7bedb1faebfe6c2787e8297538b",
                    "models/omnivoice.py": "631050ba94775b9c8a72ec3b2d84777c38317e2e502b1998d3128fedf88846ff"}
OMNIVOICE_SR = 24000
OMNIVOICE_FRAME_RATE = 25        # audio tokens per second (24 kHz / hop 960)
# OmniVoiceGenerationConfig defaults of 0.2.1 (identical at the tag and at HEAD 4d5ed0f0; also the CLI defaults).
OMNIVOICE_GEN: dict[str, Any] = {
    "num_step": 32, "guidance_scale": 2.0, "t_shift": 0.1, "layer_penalty_factor": 5.0,
    "position_temperature": 5.0, "class_temperature": 0.0,
    "denoise": True, "preprocess_prompt": True, "postprocess_output": True,
    "audio_chunk_duration": 15.0, "audio_chunk_threshold": 30.0, "pad_duration": 0.1, "fade_duration": 0.1,
}
# Arguments of OmniVoice.generate / from_pretrained other than the generation config (upstream defaults kept).
OMNIVOICE_CALL: dict[str, Any] = {"speed": None, "duration": None, "normalize_text": False, "dtype": "float16",
                                  "language": "uz", "batch_size": 1}
TRANSFORMERS_VERSION = "5.21.0"           # = envs/eval; omnivoice needs >= 5.3.0 (HiggsAudioV2TokenizerModel)
TRANSFORMERS_FALLBACK = "5.3.0"           # the upstream uv.lock version; decision D9 (README "Decisions")
TORCH_VERSION = "2.14.1+cu132"

# --------------------------------------------------------------------------------------------- F5 Uzbek (mrmuminov)

F5UZ_REPO = "mrmuminov/f5-tts-uzbek"
F5UZ_REVISION = "b7582f2b372a7ca889b63da073e0d0730b72a73c"  # 2026-10-23
F5UZ_FILES: dict[str, tuple[int, str]] = {
    "model.safetensors": (1_348_435_616, "792532b5b2dbe8784d741fec4f1e056d763a40330c56d29fab09197862ee0ec6"),
    # byte-identical to the F5-TTS v1 Base vocab (CRLF, 2545 tokens); tests check it against recipes.m6_f5's pin
    "vocab.txt": (13_800, "2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c"),
    "README.md": (3632, "80c60efc836bdad87621a16604362c26fb064e4e0b4a841245f6d50b58c6ab6d"),
}
F5UZ_BIG = ("model.safetensors",)
# EMA weights only: 364 fp32 tensors, all prefixed "ema_model." (no initted / step), text embedding 2546 x 512
# (2545 vocab tokens + the filler id): what recipes.m6_f5.compat.load_weights(use_ema=True) expects.
F5UZ_HEADERS = {"model.safetensors": {"tensors": 364, "elements": 337_096_836, "key_prefix": "ema_model.",
                                      "text_embed_rows": 2546}}
F5UZ_LICENCE = "CC-BY-NC-4.0 (mrmuminov/f5-tts-uzbek; F5-TTS v1 Base weights); F5-TTS code MIT"
F5UZ_LICENCE_EVIDENCE = {"file": "README.md", "sha256": F5UZ_FILES["README.md"][1]}

# --------------------------------------------------------------------------------------------- MMS (no new pins)

MMS: dict[str, Any] = {
    "repo": _vits.MMS_HF_REPO, "revision": _vits.MMS_HF_REVISION, "dir": _vits.MMS_HF_DIR.as_posix(),
    "weights_sha256": _vits.MMS_HF_FILES["model.safetensors"][1], "licence": _vits.MMS_LICENSE,
    "params": _vits.MMS_GENERATOR_PARAMS,
}

# --------------------------------------------------------------------------------------------- the P1 prompt

F5_REF_ID = "fz_train_023-115_0"        # D-F5-6 reference clip (train split), read via data/processed/f5/reference.json
F5_REF_SHA_PREFIX = "42d3dcc7"

# --------------------------------------------------------------------------------------------- systems

# System names are fixed now: they enter the analysis rng keys (D-039 section 7).
SYSTEMS: dict[str, dict[str, Any]] = {
    "trackc_mms_zeroshot": {
        "model": "mms", "prompt": "none", "env": "envs/vits", "recipe": "recipes.m3m5_vits.run synth",
        "ckpt": "models/mms_tts_uzb_cyrillic/hf", "licence": f"{_vits.MMS_LICENSE} (MMS)"},
    "trackc_omnivoice_design": {
        "model": "omnivoice", "mode": "design", "instruct": "female", "language": "uz", "prompt": "P0",
        "env": ENV_OMNIVOICE.as_posix(), "licence": OMNIVOICE_LICENCE},
    "trackc_omnivoice_fzref": {
        "model": "omnivoice", "mode": "clone", "language": "uz", "prompt": "P1:f5_reference",
        "env": ENV_OMNIVOICE.as_posix(), "licence": OMNIVOICE_LICENCE + " + FeruzaSpeech terms (prompt)"},
    "trackc_f5uz_fzref": {
        "model": "f5uz", "prompt": "P1:f5_reference", "env": "envs/f5", "recipe": "recipes.m6_f5.run synth",
        "ckpt": (F5UZ_DIR / "model.safetensors").as_posix(), "vocab": (F5UZ_DIR / "vocab.txt").as_posix(),
        "weights": "ema", "variant": "A",
        "licence": "CC-BY-NC-4.0 (mrmuminov/f5-tts-uzbek; F5 base) + FeruzaSpeech terms (prompt)"},
}
OMNIVOICE_SYSTEMS = tuple(s for s, d in SYSTEMS.items() if d["model"] == "omnivoice")

# Short training-data statements for the system cards (quoted in short from the cards / paper).
TRAINING_DATA: dict[str, str] = {
    "mms": ("MMS-TTS: one speaker reading the New Testament (MMS-lab data); released 2023-09, before FeruzaSpeech "
            "(2024-10), so FeruzaSpeech contamination is impossible."),
    "omnivoice": ("581k h from about 50 open datasets (arXiv 2604.00688 App. A: Emilia, Emilia-YODAS, LibriTTS, "
                  "Common Voice, VoxBox, Meta Omnilingual ASR Corpus, FLEURS, GigaSpeech 2, YODAS-Granary, KSC2, "
                  "KazakhTTS2, ...); Uzbek: uz 115.28 h + uzn 15.23 h (docs/languages.md). FeruzaSpeech and USC are "
                  "not listed; no per-language sources; web-scale sets (YODAS-Granary, Omnilingual) leave a residual "
                  "overlap risk. FLEURS is in its training data (a FLEURS evaluation of it would be contaminated)."),
    "f5uz": ("Card: '14.6 hours, 12,327 clips from two speakers (one female, one male, both Samarqand region) of the "
             "crowd-sourced UzbekVoice corpus'; 'About 73% of the clips were not peer-reviewed'; 'The UzbekVoice "
             "corpus has no license stated in the copy used here'. No FeruzaSpeech. D-016 rejected UzbekVoice for "
             "our own training (rights chain)."),
}

# Anchors rescored at -23 LUFS (README "Loudness"): (system, wav folder template, sets)
ANCHORS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("ground_truth", "data/processed/feruza/wav16k", ("feruza_test",)),
    ("m4_matcha_B_full_s1", "experiments/m4_matcha_B_full_s1/eval/{set}", ("tts_eval", "feruza_test")),
    ("m4_matcha_B_full_s2", "experiments/m4_matcha_B_full_s2/eval/{set}", ("tts_eval", "feruza_test")),
    ("m4_matcha_B_full_s3", "experiments/m4_matcha_B_full_s3/eval/{set}", ("tts_eval", "feruza_test")),
    ("m6_f5_A_s1", "experiments/m6_f5_A_s1/eval/{set}", ("tts_eval", "feruza_test")),
    ("m6_f5_Asyl_s1", "experiments/m6_f5_Asyl_s1/eval/{set}", ("tts_eval", "feruza_test")),
)

# Our own sentences (never TTS-Eval, FeruzaSpeech, Common Voice, USC or FLEURS text; tests check 6-grams against
# TTS-Eval). The last one is a ~45 s paragraph that exercises OmniVoice's chunked long-form path (> 30 s estimate).
SMOKE_SENTENCES: tuple[str, ...] = (
    "bugun havo ochiq, quyosh charaqlab turibdi.",
    "kutubxonada yangi kitoblar ko'p ekan.",
    "ertaga ertalab bozorga borib, meva olamiz.",
    "qishloq chetidagi katta bog'da har yili bahorda o'rik va olma daraxtlari gullaydi. bolalar maktabdan "
    "qaytgach, bog' oralab yugurishadi va qushlarning sayrashini tinglashadi. bobom esa ariq bo'yidagi soyada "
    "o'tirib, choy ichadi va nevaralariga eski ertaklarni so'zlab beradi. kech kirganda shamol salqinlashadi, "
    "osmonda yulduzlar birin-ketin paydo bo'ladi. onam dasturxonga issiq non, qatiq va yangi uzilgan "
    "ko'katlarni qo'yadi. hammamiz birga o'tirib, kunning qanday o'tganini gaplashamiz: kimdir o'qishdagi "
    "yutug'ini aytadi, kimdir ertangi rejalarini bo'lishadi. shunday oddiy oqshomlar menga eng aziz xotiralar "
    "bo'lib qoladi — ular hech qachon unutilmaydi.",
)
SMOKE_CHARS_PER_S = (4.0, 30.0)   # a smoke output outside this speaking rate fails


def system(name: str) -> dict[str, Any]:
    """The definition of a Track C system (KeyError-free: a clear ValueError for an unknown name)."""
    if name not in SYSTEMS:
        raise ValueError(f"unknown Track C system {name!r}; known: {sorted(SYSTEMS)}")
    return SYSTEMS[name]


def model_files(model: str) -> dict[str, tuple[int, str]]:
    return {"omnivoice": OMNIVOICE_FILES, "f5uz": F5UZ_FILES}[model]


def model_spec(model: str) -> dict[str, Any]:
    """Download spec of a downloadable model: repo, revision, files, target dir, licence and its evidence."""
    if model == "omnivoice":
        return {"repo": OMNIVOICE_REPO, "revision": OMNIVOICE_REVISION, "files": OMNIVOICE_FILES,
                "dir": OMNIVOICE_DIR, "download_json": DOWNLOAD_JSON["omnivoice"], "licence": OMNIVOICE_LICENCE,
                "licence_evidence": OMNIVOICE_LICENCE_EVIDENCE, "big": OMNIVOICE_BIG}
    if model == "f5uz":
        return {"repo": F5UZ_REPO, "revision": F5UZ_REVISION, "files": F5UZ_FILES, "dir": F5UZ_DIR,
                "download_json": DOWNLOAD_JSON["f5uz"], "licence": F5UZ_LICENCE,
                "licence_evidence": F5UZ_LICENCE_EVIDENCE, "big": F5UZ_BIG}
    raise ValueError(f"model must be 'omnivoice' or 'f5uz', got {model!r}")
