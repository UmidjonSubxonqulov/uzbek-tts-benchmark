"""Test support for tests/test_recipes_vits*.py (not used at training time).

- `make_repo`: a temporary repo root with feruza_{train,train_10h,train_2h,val}.jsonl manifests and short synthetic
  16 kHz PCM16 wavs (`audio_16k`). The sentences are our own examples (recipes/m4_matcha/testing.py), never
  FeruzaSpeech text.
- `TINY_MODEL` / `TINY_TRAIN`: overrides of configs/model_vits_mms_uzb.json and configs/rq2_train.json for a
  model that trains a step in well under a second on a laptop CPU (same code path, same hop / segment / vocab).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from recipes.m4_matcha.testing import EXAMPLE_SENTENCES

TINY_MODEL: dict[str, Any] = {
    "hidden_size": 16, "ffn_dim": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "flow_size": 16,
    "posterior_encoder_num_wavenet_layers": 2, "prior_encoder_num_flows": 1, "prior_encoder_num_wavenet_layers": 1,
    "upsample_initial_channel": 32, "resblock_kernel_sizes": [3], "resblock_dilation_sizes": [[1, 3]],
    "duration_predictor_filter_channels": 16, "duration_predictor_num_flows": 1, "duration_predictor_flow_bins": 4,
    "discriminator_periods": [2, 3], "discriminator_period_channels": [1, 4, 8],
    "discriminator_scale_channels": [1, 4, 16],
}
TINY_TRAIN: dict[str, Any] = {"batch_size": 2, "fp16": False, "val_items": 2, "val_batch_size": 2, "val_every": 2,
                              "log_every": 1}


def write_wav16k(path: Path, seconds: float, seed: int = 0, sr: int = 16000, channels: int = 1,
                 subtype: str = "PCM_16") -> None:
    import soundfile as sf

    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 110 + 60 * rng.random()
    y = 0.3 * np.sin(2 * math.pi * f0 * t) + 0.03 * rng.standard_normal(t.shape)
    y *= np.minimum(1.0, np.minimum(t, t[-1] - t + 1e-3) * 20)
    if channels > 1:
        y = np.stack([y] * channels, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y.astype(np.float32), sr, subtype=subtype)


def make_repo(root: Path, *, n_train: int = 6, n_val: int = 3, seconds: float = 1.2,
              sentences: tuple[str, ...] = EXAMPLE_SENTENCES, extra_train: list[dict[str, Any]] | None = None
              ) -> dict[str, Path]:
    root = Path(root)
    man = root / "data" / "manifests"
    man.mkdir(parents=True, exist_ok=True)

    def rec(split: str, i: int) -> dict[str, Any]:
        rid = f"fz_{split}_{i:03d}-01_0"
        rel = Path("data") / "processed" / "feruza" / "wav16k" / f"{rid}.wav"
        dur = seconds + 0.1 * (i % 3)
        write_wav16k(root / rel, dur, seed=i + (100 if split == "dev" else 0))
        return {"id": rid, "audio": rel.as_posix().replace("wav16k", "wav22k"), "audio_16k": rel.as_posix(),
                "duration": round(dur, 3), "text_norm": sentences[i % len(sentences)], "speaker": "feruza",
                "split": split}

    train = [rec("train", i) for i in range(n_train)] + list(extra_train or [])
    val = [rec("dev", i) for i in range(n_val)]
    paths = {}
    for name, rows in (("feruza_train", train), ("feruza_train_10h", train), ("feruza_train_2h", train),
                       ("feruza_val", val)):
        p = man / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        paths[name] = p
    (man / "selection_val50_ids.txt").write_text("".join(r["id"] + "\n" for r in val[:2]), encoding="utf-8")
    return paths
