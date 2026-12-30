# Copied from the authors' CTC ASR code base: src/data/loader.py
#   source sha256: 08b5b7c6dcc4284b6fd500f314988efd9a0ada8538f274bd0ff1ff79ca8572ff
# Excerpt: `NORM_EPS`, `zero_mean_unit_var` and `collate_audio`, unchanged. Batch plans, datasets and loaders are
# not copied. See third_party/asr_ctc/NOTICE.md.
"""Model input preparation of the authors' CTC ASR code base: per-utterance zero mean / unit variance, zero padding."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

SAMPLE_RATE = 16_000
NORM_EPS = 1e-7                 # same as Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm


def zero_mean_unit_var(wave: np.ndarray) -> np.ndarray:
    """Per-utterance normalisation done by Wav2Vec2FeatureExtractor(do_normalize=True) for XLS-R."""
    return ((wave - wave.mean()) / np.sqrt(wave.var() + NORM_EPS)).astype(np.float32, copy=False)


def collate_audio(items: Sequence[tuple[int, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Zero-pad waveforms to the longest one; attention_mask marks real samples."""
    lengths = [len(w) for _, w in items]
    width = max(lengths)
    input_values = torch.zeros(len(items), width, dtype=torch.float32)
    attention_mask = torch.zeros(len(items), width, dtype=torch.long)
    for row, (_, wave) in enumerate(items):
        input_values[row, :len(wave)] = torch.from_numpy(np.ascontiguousarray(wave))
        attention_mask[row, :len(wave)] = 1
    return {"index": torch.tensor([i for i, _ in items], dtype=torch.long), "input_values": input_values,
            "attention_mask": attention_mask, "lengths": torch.tensor(lengths, dtype=torch.long)}
