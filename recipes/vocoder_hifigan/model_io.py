"""HiFi-GAN config, checkpoint loading and the generator for synthesis (torch needed)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import RecipeError, log, sha256_file
from third_party.hifigan import CONFIG_V1

# sha256 of the UNIVERSAL_V1 files (research notes B.5): the generator agrees across three independent mirrors
# (Matcha GitHub release size-equal, HF huseinzol05, HF csdc-atl); the discriminator hash is the HF LFS hash of
# the only mirror (AlexAlexBabarika @ f3a56e96), to be cross-checked against the official Google Drive copy.
UNIVERSAL_SHA256 = {
    "g_02500000": "771eaf4876485a35e25577563d390c262e23c2421e4a8c929eacfde34a5b7a60",
    "do_02500000": "9418cde901d2faed35376f1841e07ddbad6dc760abb4292d795e02df05f7b5cd",
}
UNIVERSAL_STEP = 2500000


def load_config(path: str | os.PathLike | None = None, **overrides: Any):
    from third_party.hifigan.env import AttrDict

    with open(path or CONFIG_V1, encoding="utf-8") as f:
        data = json.load(f)
    for k, v in overrides.items():
        if k not in data:
            raise RecipeError(f"unknown HiFi-GAN config key {k!r}")
        data[k] = v
    return AttrDict(data)


def load_trusted(path: str | os.PathLike, device: Any = "cpu", trusted_sha256: tuple[str, ...] = ()) -> Any:
    """torch.load with weights_only=True; falls back to full unpickling only for files with a known sha256."""
    import pickle

    from third_party.hifigan.utils import load_checkpoint

    try:
        return load_checkpoint(str(path), device, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as e:
        digest = sha256_file(Path(path))
        if digest not in trusted_sha256 and digest not in UNIVERSAL_SHA256.values():
            raise RecipeError(f"{path} does not load with weights_only=True and its sha256 {digest} is not "
                              "a known file; refusing to unpickle it") from e
        log(f"WARNING: {path} needs full unpickling (sha256 verified)")
        return load_checkpoint(str(path), device, weights_only=False)


def load_generator(path: str | os.PathLike, device: Any = "cpu", config_path: str | os.PathLike | None = None):
    """Generator for inference (eval, weight norm removed), like `matcha.cli.load_hifigan`.

    The config is `config.json` next to the checkpoint when present (our fine-tuning run writes it, as upstream
    `build_env` does), else `third_party/hifigan/config_v1.json`.
    """
    from third_party.hifigan.models import Generator

    path = Path(path)
    if config_path is None and (path.parent / "config.json").is_file():
        config_path = path.parent / "config.json"
    h = load_config(config_path)
    gen = Generator(h).to(device)
    state = load_trusted(path, device)
    gen.load_state_dict(state["generator"])
    gen.eval()
    gen.remove_weight_norm()
    return gen, h
