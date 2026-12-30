"""Test support for tests/test_recipes_f5*.py (never used at training time).

- `make_repo`: a temporary repo root with FeruzaSpeech-shaped manifests (CONTRACTS 3.3 fields the recipe reads) and
  short synthetic 24 kHz PCM16 wavs. The sentences are our own examples, not FeruzaSpeech text.
- `write_base_vocab`: a small stand-in for the pretrained F5 vocab.txt (space at id 0, CRLF like the HF file), with
  some inventory characters optionally left out to exercise the vocab extension.
- `TINY_ARCH`, `make_tiny_pretrained`, `write_tiny_vocos`: a 2-layer DiT "pretrained" safetensors file (EMA dict
  with step 1,250,000, as the real file) and a tiny random Vocos, so the real F5 code runs on a laptop CPU.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from recipes.m6_f5 import text as TX

EXAMPLE_SENTENCES = (
    "salom, dunyo.",
    "bugun havo juda yaxshi.",
    "kitob o'qish foydali.",
    "men maktabga boraman.",
    "qishda qor yog'adi.",
    "bolalar bog'da o'ynashdi.",
    "ma'no va san'at muhim.",
    "ota-ona farzandini sevadi.",
    "ertaga yomg'ir yog'adimi?",
    "tong otdi; qushlar sayradi!",
)
TINY_ARCH = {"dim": 32, "depth": 2, "heads": 2, "dim_head": 16, "ff_mult": 2, "text_dim": 16,
             "text_mask_padding": True, "qk_norm": None, "conv_layers": 1, "pe_attn_head": None,
             "attn_backend": "torch", "attn_mask_enabled": False, "checkpoint_activations": False}
# Keys every F5 smoke.json must carry (`train.run_smoke`; `common.budget_row` reads the timing ones).
SMOKE_KEYS = ("kind", "model", "variant", "status", "steps_requested", "steps_done", "subset_minutes",
              "subset_items", "subset_seed", "batch_frames", "max_samples", "num_workers", "precision", "warmup",
              "sec_per_step", "it_per_s", "compute_sec_per_step", "step_intervals_timed", "epoch_overhead_s",
              "startup_s", "save_snapshot_s", "save_last_s", "train_items_full", "steps_per_epoch_full",
              "sec_per_frame", "compute_sec_per_frame", "mean_padded_frames_timed", "padded_frames_per_batch_full",
              "skipped_updates", "lane_memory", "loss_first10_mean", "loss_last10_mean", "finished_at")
PINYIN_LIKE = ('"', "#", "$", "%", "&", "a1", "ai2", "zhong1", "guo2", "ü")  # none in F5_INVENTORY


def write_wav(path: Path, seconds: float, sr: int = 24000, seed: int = 0) -> None:
    import soundfile as sf

    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 120 + 40 * rng.random()
    y = 0.3 * np.sin(2 * math.pi * f0 * t) + 0.05 * rng.standard_normal(t.shape)
    y *= np.minimum(1.0, np.minimum(t, t[-1] - t + 1e-3) * 20)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y.astype(np.float32), sr, subtype="PCM_16")


def make_repo(root: Path, *, n_train: int = 8, n_val: int = 3, seconds: float = 1.2,
              ref_seconds: float = 4.5, extra_train: list[dict[str, Any]] | None = None) -> dict[str, Path]:
    """Manifests feruza_train / _10h / _2h (same items) and feruza_val. Train item 0 is a 4.5 s clip that passes
    the reference rule; the others are short and fail its duration window."""
    root = Path(root)
    man = root / "data" / "manifests"
    man.mkdir(parents=True, exist_ok=True)

    def rec(split: str, i: int) -> dict[str, Any]:
        rid = f"fz_{split}_{i:03d}-01_0"
        wav = root / "data" / "processed" / "feruza" / "wav24k" / f"{rid}.wav"
        dur = ref_seconds if (split == "train" and i == 0) else seconds + 0.1 * (i % 3)
        write_wav(wav, dur, seed=i + (100 if split == "dev" else 0))
        text = EXAMPLE_SENTENCES[i % len(EXAMPLE_SENTENCES)]
        return {"id": rid, "audio_24k": wav.relative_to(root).as_posix(),
                "audio_16k": wav.relative_to(root).as_posix().replace("wav24k", "wav16k"),
                "duration": round(dur, 2), "text_norm": text, "text_flags": [], "speaker": "feruza",
                "split": split, "resegmented": False, "asr_cer": 0.0, "snr_db": 40.0, "clip_frac": 0.0,
                "flags": []}

    train = [rec("train", i) for i in range(n_train)] + list(extra_train or [])
    val = [rec("dev", i) for i in range(n_val)]
    paths = {}
    for name, rows in (("feruza_train", train), ("feruza_train_10h", train), ("feruza_train_2h", train),
                       ("feruza_val", val)):
        p = man / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        paths[name] = p
    return paths


def write_base_vocab(path: Path, *, missing: tuple[str, ...] = (), crlf: bool = True) -> list[str]:
    """A stand-in for the pretrained vocab: space first, a few pinyin-like tokens, the inventory minus `missing`."""
    toks = [" ", *PINYIN_LIKE] + [c for c in TX.F5_INVENTORY if c != " " and c not in missing]
    nl = "\r\n" if crlf else "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(t + nl for t in toks).encode("utf-8"))
    return toks


def make_tiny_pretrained(path: Path, vocab_path: Path, *, arch: dict[str, Any] = TINY_ARCH, seed: int = 0,
                         ema_step: int = 1_250_000) -> Path:
    """A "pretrained" safetensors in the HF layout: `ema_model.*` keys plus `step` / `initted` (needs envs/f5)."""
    import torch
    from ema_pytorch import EMA
    from safetensors.torch import save_file

    from recipes.m6_f5 import compat

    compat.prepare_f5()
    torch.manual_seed(seed)
    model, _, _ = compat.build_cfm(vocab_path, arch=arch)
    with torch.no_grad():  # DiT zero-inits AdaLN/output layers; give the tiny model non-trivial weights
        for p in model.parameters():
            if p.dim() >= 2 and float(p.abs().sum()) == 0.0:
                torch.nn.init.normal_(p, std=0.02)
    ema = EMA(model, include_online_model=False)
    ema.step.fill_(ema_step)
    ema.initted.fill_(True)
    sd = {k: v.contiguous() for k, v in ema.state_dict().items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(path))
    return path


TINY_VOCOS_CONFIG = """feature_extractor:
  class_path: vocos.feature_extractors.MelSpectrogramFeatures
  init_args:
    sample_rate: 24000
    n_fft: 1024
    hop_length: 256
    n_mels: 100
    padding: center

backbone:
  class_path: vocos.models.VocosBackbone
  init_args:
    input_channels: 100
    dim: 16
    intermediate_dim: 32
    num_layers: 1

head:
  class_path: vocos.heads.ISTFTHead
  init_args:
    dim: 16
    n_fft: 1024
    hop_length: 256
    padding: center
"""


def write_tiny_vocos(local_dir: Path, seed: int = 0) -> Path:
    import torch
    from vocos import Vocos

    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "config.yaml").write_text(TINY_VOCOS_CONFIG, encoding="utf-8")
    torch.manual_seed(seed)
    voc = Vocos.from_hparams(str(local_dir / "config.yaml"))
    torch.save(voc.state_dict(), str(local_dir / "pytorch_model.bin"))
    return local_dir


def fake_arrow_writer(path: Path, rows: list[dict[str, Any]]) -> None:
    """Stand-in for `prepare.write_raw_arrow` where `datasets` is not installed (the laptop venv): the same rows as
    canonical JSON lines, so content hashes and the overwrite rules can be tested."""
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                          encoding="utf-8")
