"""Pinned sources, file hashes, paths and run ids of the RQ2 pair (M3 VITS from scratch, M5 MMS-VITS fine-tune).

Standard library only. Facts are from docs/research/vits_notes.md (sections 1 and 2), checked on 2026-11-27 with the
Hugging Face API (LFS sha256 of the weights) and with the small JSON files themselves. No weights are on the laptop:
`recipes.m3m5_vits.run download` fetches them on the cluster login node and checks every sha256 below.

The three MMS tokenizer files and the MMS `config.json` are reproduced here byte for byte (`hf_json_bytes`); the
tests check their sha256 against the pinned values. Both RQ2 init folders get the same tokenizer files from these
constants, so the two runs share the text input exactly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------------------------- upstream code

FTVITS_REPO = "https://github.com/ylacombe/finetune-hf-vits"
FTVITS_COMMIT = "6f3f51f4d667f5c3eef89484d151ffd39d2c2b89"  # main HEAD 2024-02-12 (no tags); not the update2 branch
TRANSFORMERS_VERSION = "4.46.3"  # < 5: the copied VitsConfig relies on PretrainedConfig.pad_token_id (D-013)

# --------------------------------------------------------------------------------------------- MMS weights

MMS_HF_REPO = "facebook/mms-tts-uzb-script_cyrillic"
MMS_HF_REVISION = "a78336f13aa2fccf66a214223917a3d3981ef5fa"
MMS_LICENSE = "CC-BY-NC-4.0"
# file -> (size in bytes, sha256); the weights' sha256 is the LFS hash from the HF API
MMS_HF_FILES: dict[str, tuple[int, str]] = {
    "config.json": (1641, "97449dd4dfd6013796475b4aee479356779ac95df59b1dcc8dec1d720ef21275"),
    "vocab.json": (526, "90a9d8dff52f09a5e004ceb0e2d7d89b74f1828470a7b0fbbc5fd98d196aed30"),
    "tokenizer_config.json": (303, "027c1631ff9c48d3ef610a0a2b9dfb55a6d58ba0b7823b6c5ea057bf0ae88272"),
    "special_tokens_map.json": (47, "845f635933c404f060a1d7a2f4c4494bf4a91f8ebec99a41108778d026426dfc"),
    "README.md": (4020, "19d33d4f1fd6fe5fd0b5c5b19285a0aeeaaebf59b6fb1de85ed9b774cc51fde0"),
    "model.safetensors": (145_232_888, "ef0592f843be9126b81b67a2f0617c20cf35e605efe035dd56e77b8fe83ffcc7"),
}
MMS_FULL_REPO = "facebook/mms-tts"  # the original fairseq/VITS checkpoints, including the discriminator
MMS_FULL_REVISION = "44cc7fb408064ef9ea6e7c59130d88cac1274671"
MMS_FULL_SUBDIR = "full_models/uzb-script_cyrillic"
MMS_FULL_FILES: dict[str, tuple[int, str]] = {
    f"{MMS_FULL_SUBDIR}/D_100000.pth": (561_078_509,
                                        "b32f26d900e91955b7b39cc543400d66c8448dc27074f381388d264e8c164b16"),
    f"{MMS_FULL_SUBDIR}/config.json": (1887, "ec453d50be1976ddb3b501c7dc09128cdf360b83e5b0cf7dec68dc5caa460f49"),
    f"{MMS_FULL_SUBDIR}/vocab.txt": (128, "201a8ea03369bc00676f41fb88c81e0a73b01992113b67c44d3a54723fe56438"),
}
MMS_FULL_OPTIONAL = {  # only with `download --with-original-generator` (a cross-check, not needed for training)
    f"{MMS_FULL_SUBDIR}/G_100000.pth": (436_395_019,
                                        "b38371e35610f97a92367162fb7d0b0b1b614ea3b896d3c56c8c6771513ed5d2"),
}
MMS_GENERATOR_PARAMS = 36_285_936
MMS_DISCRIMINATOR_PARAMS = 46_730_118  # derived (vits_notes 1.2); checked by prepare-init

# --------------------------------------------------------------------------------------------- paths (repo-relative)

MMS_DIR = Path("models") / "mms_tts_uzb_cyrillic"
MMS_HF_DIR = MMS_DIR / "hf"          # HF generator folder at MMS_HF_REVISION
MMS_FULL_DIR = MMS_DIR / "full"      # facebook/mms-tts subtree at MMS_FULL_REVISION
MMS_D_PATH = MMS_FULL_DIR / MMS_FULL_SUBDIR / "D_100000.pth"
INIT_ROOT = Path("models") / "m3m5_vits"
PREP_DIR = Path("data") / "processed" / "vits"
MANIFEST_DIR = Path("data") / "manifests"
TRAIN_MANIFEST = "feruza_train.jsonl"
VAL_MANIFEST = "feruza_val.jsonl"
VAL50_IDS = "selection_val50_ids.txt"  # PREREG section 4 checkpoint selection (D-025)
ENV_DIR = Path("envs") / "vits"

INITS = ("mms", "scratch")
MODEL_TAG = {"mms": "m5_mms_ft", "scratch": "m3_vits_scratch"}  # run id prefix per init (PLAN run table)
TRACK = {"mms": "B (M5, MMS-VITS fine-tune)", "scratch": "A (M3, VITS from scratch)"}


def init_dir(init: str, seed: int = 1) -> Path:
    """Repo-relative init folder: `init_mms` (the converted MMS checkpoint) or `init_scratch_s<seed>`."""
    if init == "mms":
        return INIT_ROOT / "init_mms"
    if init == "scratch":
        return INIT_ROOT / f"init_scratch_s{int(seed)}"
    raise ValueError(f"init must be one of {INITS}, got {init!r}")


def run_id(init: str, seed: int) -> str:
    """`m5_mms_ft_s<seed>` / `m3_vits_scratch_s<seed>`."""
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS}, got {init!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    return f"{MODEL_TAG[init]}_s{seed}"


# --------------------------------------------------------------------------------------------- MMS text files

# vocab.json of the MMS model (45 entries; `|` is the pad token and the add_blank id 0). Same order as
# full_models/uzb-script_cyrillic/vocab.txt.
MMS_VOCAB: dict[str, int] = {
    "|": 0, "а": 1, "и": 2, "н": 3, "л": 4, "р": 5, "д": 6, "о": 7, "г": 8, "б": 9, "у": 10, "м": 11, "т": 12,
    "с": 13, "қ": 14, "к": 15, "з": 16, "ў": 17, "ш": 18, "е": 19, "й": 20, "ҳ": 21, "ч": 22, "х": 23, "в": 24,
    "э": 25, "ё": 26, "я": 27, "п": 28, "ғ": 29, "ж": 30, "ф": 31, "–": 32, "—": 33, "ю": 34, "ъ": 35,
    "0": 36, "1": 37, "2": 38, "4": 39, "6": 40, "ь": 41, "3": 42, "5": 43, " ": 44,
}
MMS_TOKENIZER_CONFIG: dict[str, Any] = {
    "add_blank": True,
    "clean_up_tokenization_spaces": True,
    "is_uroman": False,
    "language": "uzb-script_cyrillic",
    "model_max_length": 1000000000000000019884624838656,
    "normalize": True,
    "pad_token": "|",
    "phonemize": False,
    "tokenizer_class": "VitsTokenizer",
    "unk_token": "<unk>",
}
MMS_SPECIAL_TOKENS_MAP: dict[str, Any] = {"pad_token": "|", "unk_token": "<unk>"}
# config.json of the HF generator (transformers 4.33.0.dev0 export)
MMS_CONFIG: dict[str, Any] = {
    "activation_dropout": 0.1, "architectures": ["VitsModel"], "attention_dropout": 0.1,
    "depth_separable_channels": 2, "depth_separable_num_layers": 3, "duration_predictor_dropout": 0.5,
    "duration_predictor_filter_channels": 256, "duration_predictor_flow_bins": 10,
    "duration_predictor_kernel_size": 3, "duration_predictor_num_flows": 4, "duration_predictor_tail_bound": 5.0,
    "ffn_dim": 768, "ffn_kernel_size": 3, "flow_size": 192, "hidden_act": "relu", "hidden_dropout": 0.1,
    "hidden_size": 192, "initializer_range": 0.02, "layer_norm_eps": 1e-05, "layerdrop": 0.1,
    "leaky_relu_slope": 0.1, "model_type": "vits", "noise_scale": 0.667, "noise_scale_duration": 0.8,
    "num_attention_heads": 2, "num_hidden_layers": 6, "num_speakers": 1, "posterior_encoder_num_wavenet_layers": 16,
    "prior_encoder_num_flows": 4, "prior_encoder_num_wavenet_layers": 4,
    "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "resblock_kernel_sizes": [3, 7, 11],
    "sampling_rate": 16000, "speaker_embedding_size": 0, "speaking_rate": 1.0, "spectrogram_bins": 513,
    "torch_dtype": "float32", "transformers_version": "4.33.0.dev0", "upsample_initial_channel": 512,
    "upsample_kernel_sizes": [16, 16, 4, 4], "upsample_rates": [8, 8, 2, 2], "use_bias": True,
    "use_stochastic_duration_prediction": True, "vocab_size": 45, "wavenet_dilation_rate": 1,
    "wavenet_dropout": 0.0, "wavenet_kernel_size": 5, "window_size": 4,
}
# keys of a saved config that describe the export, not the model
CONFIG_META_KEYS = ("architectures", "model_type", "torch_dtype", "transformers_version", "_name_or_path")

TOKENIZER_FILES = {"vocab.json": MMS_VOCAB, "tokenizer_config.json": MMS_TOKENIZER_CONFIG,
                   "special_tokens_map.json": MMS_SPECIAL_TOKENS_MAP}


def hf_json_bytes(obj: Any) -> bytes:
    """The bytes transformers writes for these files: indent 2, sorted keys, UTF-8, final newline."""
    return (json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def write_tokenizer_files(dest: Path) -> dict[str, str]:
    """Write vocab.json, tokenizer_config.json, special_tokens_map.json (byte-identical to the MMS repo); returns
    {name: sha256}."""
    import hashlib

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, obj in TOKENIZER_FILES.items():
        data = hf_json_bytes(obj)
        (dest / name).write_bytes(data)
        out[name] = hashlib.sha256(data).hexdigest()
    return out
