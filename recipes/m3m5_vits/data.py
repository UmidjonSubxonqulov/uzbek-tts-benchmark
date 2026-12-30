"""Training data of the RQ2 runs: dataset, collate, epoch sampler, DataLoader settings (torch + numpy + soundfile).

This module is what the spawned DataLoader workers import, so it imports neither transformers nor the model.

- `fbank` is a copy of `VitsFeatureExtractor._torch_extract_fbank_features` in finetune-hf-vits
  `utils/feature_extraction_vits.py` (MIT, Copyright (c) 2023 Yoach Lacombe) at commit
  6f3f51f4d667f5c3eef89484d151ffd39d2c2b89, source sha256
  8a9d74251ad5a84420e09b8faf1489ee5b0b669a16e1a490e91b75cea05e25cf, as a function: the mel filterbank is passed in
  (computed once in the main process by the copied VitsFeatureExtractor), the arithmetic is unchanged.
- `VitsIndexDataset` returns what upstream's `prepare_dataset` map stored per item (`labels` = linear magnitude
  spectrogram 513 x F, `mel_scaled_input_features` = log-mel 80 x F, `waveform`, `input_ids`), computed on the fly
  from the 16 kHz wav instead of an Arrow cache of ~30 GB (vits_notes 2.4). Same function on the same float32
  samples, so the tensors are identical.
- `collate` gives the tensors (values, shapes and dtypes) of upstream `DataCollatorTTSWithPadding` (copied verbatim
  in third_party/finetune_hf_vits/run_vits_parts.py) without the tokenizer / feature-extractor objects; the
  integration test asserts equality with the upstream collator.
- `EpochBatchSampler`: shuffled batches like `DataLoader(shuffle=True, drop_last=False)`, but the permutation is a
  function of (seed, epoch), so a resumed epoch can skip exactly the batches it already trained.
- D-023 (strict overcommit): workers are spawned (not forked) and persistent; at most 8 train / 2 val workers.
"""

from __future__ import annotations

import math
import os
import signal
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

SAMPLE_RATE = 16000


def fbank(waveform: torch.Tensor, mel_filters: np.ndarray, n_fft: int = 1024, hop_length: int = 256
          ) -> tuple[torch.Tensor, torch.Tensor]:
    """(magnitudes [B, n_fft/2+1, F], log-mel [B, n_mels, F]) of `waveform` [B, T] or [T]; see the module docstring."""
    if len(waveform.shape) == 1:
        waveform = waveform.unsqueeze(0)

    waveform = torch.nn.functional.pad(
        waveform,
        (int((n_fft - hop_length) / 2), int((n_fft - hop_length) / 2)),
        mode="reflect",
    )

    window = torch.hann_window(n_fft).to(waveform.device)
    stft = torch.stft(
        waveform,
        n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=False,
    )
    magnitudes = torch.sqrt(stft.pow(2).sum(-1) + 1e-6)

    mel_filters = torch.from_numpy(mel_filters).type(torch.float32).to(waveform.device)
    mel_spec = mel_filters.T @ magnitudes

    log_spec = torch.clamp(mel_spec, min=1e-5).log()
    return magnitudes, log_spec


def read_wav16k(path: Path) -> np.ndarray:
    """float32 samples (int16 / 32768, the scaling of datasets' soundfile decoding) of a 16 kHz mono wav."""
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: {sr} Hz, expected {SAMPLE_RATE}")
    if audio.ndim != 1:
        raise ValueError(f"{path}: {audio.shape[1]} channels, expected mono")
    return np.ascontiguousarray(audio, dtype=np.float32)


class VitsIndexDataset(torch.utils.data.Dataset):
    """Items of a prepare index (`recipes.m3m5_vits.prepare`): ids from the index, features from the wav."""

    def __init__(self, rows: list[dict[str, Any]], root: Path, mel_filters: np.ndarray, *, n_fft: int = 1024,
                 hop_length: int = 256):
        self.rows = [{"id": r["id"], "audio": str(Path(root) / r["audio"]), "n_samples": int(r["n_samples"]),
                      "input_ids": [int(i) for i in r["input_ids"]]} for r in rows]
        self.mel_filters = np.asarray(mel_filters)
        self.n_fft = n_fft
        self.hop_length = hop_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        row = self.rows[i]
        wav = read_wav16k(Path(row["audio"]))
        if len(wav) != row["n_samples"]:
            raise ValueError(f"{row['audio']}: {len(wav)} samples, the index says {row['n_samples']}")
        with torch.no_grad():
            mag, mel = fbank(torch.from_numpy(wav)[None], self.mel_filters, self.n_fft, self.hop_length)
        return {"id": row["id"], "input_ids": row["input_ids"], "labels": mag[0], "mel_scaled_input_features": mel[0],
                "waveform": wav}


def _pad_stack(arrays: list[torch.Tensor], pad_value: float = 0.0) -> torch.Tensor:
    """[B, Lmax, ...] right-padded stack of [L_i, ...] tensors."""
    n = max(a.shape[0] for a in arrays)
    out = torch.full((len(arrays), n, *arrays[0].shape[1:]), pad_value, dtype=arrays[0].dtype)
    for k, a in enumerate(arrays):
        out[k, : a.shape[0]] = a
    return out


def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
    """Upstream DataCollatorTTSWithPadding output: input_ids / attention_mask (int64, pad id 0 = '|'), waveform
    [B, T, 1] float32, labels [B, 513, F] float32 + labels_attention_mask [B, F] int32, mel_scaled_input_features
    [B, 80, F], speaker_id None (single speaker)."""
    ids = [torch.tensor(f["input_ids"], dtype=torch.int64) for f in features]
    input_ids = _pad_stack(ids, 0)
    attention_mask = _pad_stack([torch.ones(len(x), dtype=torch.int64) for x in ids], 0)
    waveform = _pad_stack([torch.from_numpy(np.asarray(f["waveform"], dtype=np.float32))[:, None] for f in features])
    labels = _pad_stack([torch.as_tensor(f["labels"], dtype=torch.float32).T for f in features]).transpose(1, 2)
    frames = [int(torch.as_tensor(f["labels"]).shape[-1]) for f in features]
    labels_mask = _pad_stack([torch.ones(n, dtype=torch.int32) for n in frames], 0)
    mels = _pad_stack([torch.as_tensor(f["mel_scaled_input_features"], dtype=torch.float32).squeeze().T
                       for f in features]).transpose(1, 2)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "waveform": waveform, "labels": labels,
            "labels_attention_mask": labels_mask, "mel_scaled_input_features": mels, "speaker_id": None,
            "ids": [f["id"] for f in features]}


class EpochBatchSampler(torch.utils.data.Sampler):
    """Batches of a random permutation seeded by (seed, epoch); the last batch may be partial (drop_last=False).
    `set_epoch(epoch, skip)` selects the epoch and how many of its first batches to leave out (resume)."""

    def __init__(self, n_items: int, batch_size: int, seed: int):
        if n_items <= 0 or batch_size <= 0:
            raise ValueError("n_items and batch_size must be positive")
        self.n_items, self.batch_size, self.seed = int(n_items), int(batch_size), int(seed)
        self.epoch, self.skip = 0, 0

    def batches_per_epoch(self) -> int:
        return math.ceil(self.n_items / self.batch_size)

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        if not 0 <= skip < self.batches_per_epoch():
            raise ValueError(f"skip {skip} outside 0..{self.batches_per_epoch() - 1}")
        self.epoch, self.skip = int(epoch), int(skip)

    def permutation(self, epoch: int) -> list[int]:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + int(epoch))
        return torch.randperm(self.n_items, generator=g).tolist()

    def __iter__(self) -> Iterator[list[int]]:
        perm = self.permutation(self.epoch)
        for b in range(self.skip, self.batches_per_epoch()):
            yield perm[b * self.batch_size:(b + 1) * self.batch_size]

    def __len__(self) -> int:
        return self.batches_per_epoch() - self.skip


class FixedBatchSampler(torch.utils.data.Sampler):
    """Consecutive, unshuffled batches (validation)."""

    def __init__(self, n_items: int, batch_size: int):
        self.n_items, self.batch_size = int(n_items), int(batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        for s in range(0, self.n_items, self.batch_size):
            yield list(range(s, min(s + self.batch_size, self.n_items)))

    def __len__(self) -> int:
        return math.ceil(self.n_items / self.batch_size)


def worker_init(_worker_id: int) -> None:
    """The queue runner signals the whole process group; workers ignore TERM so the main process reaches the step
    boundary where it saves a checkpoint (as recipes/m4_matcha/data.py)."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def loader_mp_kwargs(num_workers: int) -> dict[str, Any]:
    """D-023: spawned + persistent workers (a forked worker re-commits the parent's ~3 GB). UZTTS_LOADER_MP=fork
    restores the default start method (not for the cluster)."""
    if not num_workers or num_workers <= 0:
        return {}
    ctx = os.environ.get("UZTTS_LOADER_MP", "spawn")
    if ctx == "fork":
        return {}
    return {"multiprocessing_context": ctx, "persistent_workers": True}


def make_loader(dataset, batch_sampler, num_workers: int, *, seed: int, pin_memory: bool = False):
    """A DataLoader over `batch_sampler` with its own generator (the base seed it draws then never touches the
    global torch RNG, so a resumed run continues the same random stream)."""
    return torch.utils.data.DataLoader(
        dataset, batch_sampler=batch_sampler, collate_fn=collate, num_workers=num_workers,
        worker_init_fn=worker_init if num_workers > 0 else None, pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(int(seed)), **loader_mp_kwargs(num_workers))


def to_device(batch: dict[str, Any], device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
