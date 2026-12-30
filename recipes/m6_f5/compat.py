"""Make the pinned F5-TTS source usable in our process and build / load models (envs/f5).

- `f5_root()`: the source checkout at commit e37d184 (`$F5_ROOT`, else `envs/f5/src/F5-TTS`; setup_env.sh puts
  `<root>/src` on sys.path with a .pth file). F5 is a namespace package (`src/f5_tts` has no `__init__.py`).
- `install_wandb_stub()`: `f5_tts.model.trainer` (imported by `f5_tts/model/__init__.py`) does `import wandb` at
  module level, but the recipe never logs to wandb. The stub carries a real `ModuleSpec`: accelerate's
  `is_wandb_available()` calls `importlib.util.find_spec("wandb")`, which raises ValueError for a module whose
  `__spec__` is None; with the spec it then finds no distribution metadata and reports wandb as unavailable.
- `build_cfm()`, `load_pretrained()`, `load_weights()`, `load_vocos()`: re-implementations of the few lines of
  `f5_tts/train/finetune_cli.py` / `f5_tts/infer/utils_infer.py` (`load_model`, `load_checkpoint`, `load_vocoder`)
  with local paths only (jobs run with HF_HUB_OFFLINE=1) and without importing `utils_infer` (it imports
  transformers, pydub and matplotlib at module level).

Nothing here modifies F5 files; `f5_tts` modules are imported, never patched.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any

from recipes.m6_f5.common import (ARCH, F5_COMMIT, F5_VERSION, MEL, PRETRAINED_EMA_STEP, REPO_ROOT, UPSTREAM_SHA256,
                                  RecipeError, log, sha256_file)

DEFAULT_F5_ROOT = REPO_ROOT / "envs" / "f5" / "src" / "F5-TTS"
EMBED_KEY = "transformer.text_embed.text_embed.weight"
EXPAND_SEED = 666  # f5_tts/train/finetune_gradio.py expand_model_embeddings
_state: dict[str, Any] = {}


def f5_root(explicit: str | os.PathLike | None = None) -> Path | None:
    """The F5-TTS source checkout (`pyproject.toml` + `src/f5_tts/model`), or None."""
    for c in (explicit, os.environ.get("F5_ROOT"), DEFAULT_F5_ROOT):
        if not c:
            continue
        p = Path(c).resolve()
        if (p / "pyproject.toml").is_file() and (p / "src" / "f5_tts" / "model" / "cfm.py").is_file():
            return p
    try:
        spec = importlib.util.find_spec("f5_tts")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            p = Path(loc).resolve().parents[1]
            if (p / "pyproject.toml").is_file():
                return p
    return None


def _pyproject_version(root: Path) -> str | None:
    for line in (root / "pyproject.toml").read_text(encoding="utf-8").splitlines():
        if line.startswith("version"):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def checkout_info(root: Path) -> dict[str, Any]:
    marker = root / "UZTTS_COMMIT"  # written by envs/f5/setup_env.sh after the per-file sha256 check
    commit = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
    return {"f5_root": str(root), "f5_version": _pyproject_version(root), "f5_commit": commit,
            "f5_commit_expected": F5_COMMIT, "f5_commit_verified": commit == F5_COMMIT}


def verify_upstream_files(root: Path) -> dict[str, bool]:
    """sha256 of the upstream files named in our provenance headers (`common.UPSTREAM_SHA256`)."""
    out = {}
    for rel, want in UPSTREAM_SHA256.items():
        p = Path(root) / rel
        out[rel] = p.is_file() and sha256_file(p) == want
    return out


def install_wandb_stub() -> types.ModuleType:
    mod = sys.modules.get("wandb")
    if mod is not None:
        return mod
    stub = types.ModuleType("wandb", doc="uzbek-tts-benchmark stub: F5 imports wandb; the recipe never logs to it")
    stub.__spec__ = importlib.machinery.ModuleSpec("wandb", loader=None)
    stub.api = types.SimpleNamespace(api_key=None)  # Trainer.__init__ reads wandb.api.api_key for logger="wandb"
    stub.UZTTS_STUB = True
    sys.modules["wandb"] = stub
    return stub


def ensure_f5_importable(root: Path | None = None) -> Path | None:
    """Put `<root>/src` on sys.path (if needed), install the wandb stub and import `f5_tts.model`."""
    root = root or f5_root()
    if root is not None and str(root / "src") not in sys.path:
        try:
            importlib.util.find_spec("f5_tts.model")
            found = True
        except (ImportError, ValueError):
            found = False
        if not found:
            sys.path.insert(0, str(root / "src"))
    install_wandb_stub()
    os.environ.setdefault("WANDB_MODE", "disabled")
    try:
        mod = importlib.import_module("f5_tts.model")
    except ImportError as e:
        raise RecipeError(f"cannot import f5_tts.model ({e}); run envs/f5/setup_env.sh (expected the checkout "
                          f"at {DEFAULT_F5_ROOT} or $F5_ROOT)") from e
    if root is not None:
        locs = [Path(p).resolve() for p in getattr(mod, "__path__", [])]
        if locs and all(root.resolve() not in loc.parents for loc in locs):
            raise RecipeError(f"f5_tts.model resolves to {locs}, expected the pinned checkout {root}")
    return root


def prepare_f5(root: Path | None = None) -> dict[str, Any]:
    """Everything needed before using F5 modules. Idempotent; returns provenance for run.json."""
    if "info" in _state:
        return _state["info"]
    root = ensure_f5_importable(root)
    info: dict[str, Any] = {"f5_version_expected": F5_VERSION}
    if root is not None:
        info.update(checkout_info(root))
    else:
        info.update({"f5_root": None, "f5_commit_verified": False})
        log("WARNING: f5_tts imported from an unknown location (no source checkout found)")
    _state["info"] = info
    return info


# --------------------------------------------------------------------------------------------- models

def vocab_map_from_file(vocab_path: Path) -> tuple[dict[str, int], int]:
    """`get_tokenizer(path, "custom")` (f5_tts/model/utils.py), plus our checks of the file."""
    from f5_tts.model.utils import get_tokenizer

    from recipes.m6_f5 import text as TX

    TX.read_vocab(vocab_path)  # newline-terminated, no duplicates, space at id 0
    vocab_char_map, vocab_size = get_tokenizer(str(vocab_path), "custom")
    return vocab_char_map, vocab_size


def build_cfm(vocab_path: Path, *, arch: dict[str, Any] | None = None, ode_method: str = "euler"):
    """CFM(DiT(F5TTS_v1_Base arch, text_num_embeds=len(vocab), mel_dim=100)) as finetune_cli / load_model do."""
    from f5_tts.model import CFM, DiT

    vocab_char_map, vocab_size = vocab_map_from_file(vocab_path)
    model = CFM(
        transformer=DiT(**(arch or ARCH), text_num_embeds=vocab_size, mel_dim=MEL["n_mel_channels"]),
        mel_spec_kwargs=dict(n_fft=MEL["n_fft"], hop_length=MEL["hop_length"], win_length=MEL["win_length"],
                             n_mel_channels=MEL["n_mel_channels"], target_sample_rate=MEL["target_sample_rate"],
                             mel_spec_type=MEL["mel_spec_type"]),
        odeint_kwargs=dict(method=ode_method),
        vocab_char_map=vocab_char_map,
    )
    return model, vocab_char_map, vocab_size


def expand_text_embedding(ema_sd: dict[str, Any], vocab_size: int) -> dict[str, Any]:
    """Rows for vocab entries the pretrained embedding lacks, as `finetune_gradio.expand_model_embeddings` makes
    them: old rows copied, new rows `torch.randn` after `torch.manual_seed(666)`. Returns a report.

    The new rows are drawn from a local generator seeded 666 (upstream seeds the global RNG), so the training
    seed is untouched. With the pretrained 2545-entry vocab and our inventory no row is added (notes #2)."""
    import torch

    key = "ema_model." + EMBED_KEY
    old = ema_sd[key]
    want = vocab_size + 1  # nn.Embedding(text_num_embeds + 1, text_dim): row 0 is the filler
    if old.shape[0] == want:
        return {"embedding_rows_added": 0}
    if old.shape[0] > want:
        raise RecipeError(f"pretrained text embedding has {old.shape[0]} rows, the vocab needs {want}: the vocab "
                          "must extend the pretrained one, never shrink it")
    k = want - old.shape[0]
    g = torch.Generator().manual_seed(EXPAND_SEED)
    new = torch.zeros((want, old.shape[1]), dtype=old.dtype, device=old.device)
    new[: old.shape[0]] = old
    new[old.shape[0]:] = torch.randn((k, old.shape[1]), generator=g).to(dtype=old.dtype, device=old.device)
    ema_sd[key] = new
    return {"embedding_rows_added": k, "embedding_init": f"torch.randn, generator seed {EXPAND_SEED}"}


def load_pretrained(model, ema_model, path: Path) -> dict[str, Any]:
    """Fine-tune start: the pretrained EMA dict into the EMA wrapper (strict, incl. `step`/`initted`) and, without
    the `ema_model.` prefix, into the online model (strict); `Trainer.load_checkpoint` for a `.safetensors` file."""
    from safetensors.torch import load_file

    path = Path(path)
    if not path.is_file():
        raise RecipeError(f"pretrained checkpoint {path} missing: run `python -m recipes.m6_f5.run download` on "
                          "the login node")
    ema_sd = load_file(str(path), device=str(next(model.parameters()).device))  # straight to the GPU (D-023)
    for key in ("ema_model.mel_spec.mel_stft.mel_scale.fb", "ema_model.mel_spec.mel_stft.spectrogram.window"):
        ema_sd.pop(key, None)  # upstream backward-compatibility patch (305e3ea)
    vocab_size = model.transformer.text_embed.text_embed.num_embeddings - 1
    report = expand_text_embedding(ema_sd, vocab_size)
    ema_step = int(ema_sd["step"].item()) if "step" in ema_sd else None
    initted = bool(ema_sd["initted"].item()) if "initted" in ema_sd else None
    ema_model.load_state_dict(ema_sd)
    online = {k.replace("ema_model.", "", 1): v for k, v in ema_sd.items() if k not in ("initted", "update", "step")}
    model.load_state_dict(online)
    del ema_sd, online
    report.update({"pretrained": str(path), "pretrained_ema_step": ema_step, "pretrained_ema_initted": initted,
                   "ema_decay_at_start": float(ema_model.get_current_decay())})
    if ema_step is not None and ema_step != PRETRAINED_EMA_STEP:
        log(f"WARNING: pretrained EMA step {ema_step} != {PRETRAINED_EMA_STEP}")
    return report


def load_weights(model, ckpt_path: Path, *, use_ema: bool, device: str = "cpu") -> dict[str, Any]:
    """`utils_infer.load_checkpoint` for our `.pt` files (snapshots and model_last.pt) and the pretrained
    `.safetensors` (EMA only): online `model_state_dict` or the EMA weights without the prefix."""
    import torch

    ckpt_path = Path(ckpt_path)
    device = str(device)  # tensors are materialised on the target device: no CPU copy of a 2.7-5.4 GB file
    if ckpt_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        if not use_ema:
            raise RecipeError(f"{ckpt_path.name} holds EMA weights only: use --weights ema")
        ckpt = {"ema_model_state_dict": load_file(str(ckpt_path), device=device)}
    else:
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    if use_ema:
        sd = {k.replace("ema_model.", "", 1): v for k, v in ckpt["ema_model_state_dict"].items()
              if k not in ("initted", "step")}
    else:
        sd = ckpt["model_state_dict"]
    for key in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
        sd.pop(key, None)
    model.load_state_dict(sd)
    meta = {k: ckpt.get(k) for k in ("update", "epoch") if k in ckpt}
    meta["uztts"] = ckpt.get("uztts")
    del ckpt, sd
    return meta


def inference_dtype(device: str, requested: str = "auto"):
    """`utils_infer.load_checkpoint` default: fp16 on CUDA with compute capability >= 7, else fp32."""
    import torch

    if requested != "auto":
        return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[requested]
    if "cuda" in str(device) and torch.cuda.is_available() and torch.cuda.get_device_properties(device).major >= 7:
        return torch.float16
    return torch.float32


def load_vocos(local_dir: Path, device: str = "cpu"):
    """`utils_infer.load_vocoder("vocos", is_local=True, local_path=...)` (mel model: no encodec parameters)."""
    import torch
    from vocos import Vocos

    local_dir = Path(local_dir)
    cfg, weights = local_dir / "config.yaml", local_dir / "pytorch_model.bin"
    if not cfg.is_file() or not weights.is_file():
        raise RecipeError(f"Vocos files missing in {local_dir}: run `python -m recipes.m6_f5.run download`")
    vocoder = Vocos.from_hparams(str(cfg))
    state_dict = torch.load(str(weights), map_location="cpu", weights_only=True)
    from vocos.feature_extractors import EncodecFeatures

    if isinstance(vocoder.feature_extractor, EncodecFeatures):  # pragma: no cover - not the mel model
        state_dict.update({"feature_extractor.encodec." + k: v
                           for k, v in vocoder.feature_extractor.encodec.state_dict().items()})
    vocoder.load_state_dict(state_dict)
    return vocoder.eval().to(device)
