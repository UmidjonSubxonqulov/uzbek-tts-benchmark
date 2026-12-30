"""F5 data loading for our raw.arrow files (envs/f5 only).

`SoundfileDataset` subclasses `CustomDataset` of F5-TTS src/f5_tts/model/dataset.py (MIT License, Copyright (c) 2024
Yushen CHEN; recipes/m6_f5/LICENSE.F5-TTS) at commit e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac, source sha256
7dee4d3169f1e177895ab59d10cc5afe7add86c4036f8703696267ea0e3d16c3. Upstream code is not modified;
`__getitem__` is a copy with two changes:
  1. `soundfile.read(dtype="float32")` instead of `torchaudio.load` (torchaudio 2.11 needs TorchCodec + FFmpeg,
     which the cluster lacks; research notes #5). Same scaling (int16 / 32768), same mono / resample / MelSpec.
  2. `row["audio_path"]` is repo-relative (prepare.py) and resolved against `root`.

`EpochBatchSampler` wraps the upstream `DynamicBatchSampler` (built once, as upstream): each epoch yields
upstream's order (`randperm(len(batches), generator=manual_seed(random_seed + epoch))`) with the first `skip`
batches dropped when a run resumes mid-epoch. Upstream builds a second DataLoader for that
(`accelerate.skip_first_batches`), which would start a second set of workers; here the single persistent loader
re-reads the sampler at every epoch start.

`make_loader`: spawned, persistent workers (D-023), at most 8 (val 2); workers ignore SIGTERM so the main process
reaches the update boundary where it writes model_last.pt.
"""

from __future__ import annotations

import json
import signal
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Sampler, SequentialSampler

from recipes.m6_f5 import compat
from recipes.m6_f5.common import FINETUNE, MEL, REPO_ROOT, RecipeError, check_workers, loader_mp_kwargs

compat.prepare_f5()  # path + wandb stub before any f5_tts import (also in spawned workers, which import this module)

from datasets import Dataset as HFDataset  # noqa: E402
from f5_tts.model.dataset import CustomDataset, DynamicBatchSampler, collate_fn  # noqa: E402

MEL_KWARGS = {k: MEL[k] for k in ("target_sample_rate", "hop_length", "n_mel_channels", "n_fft", "win_length",
                                  "mel_spec_type")}


def load_audio(path: Path) -> tuple[torch.Tensor, int]:
    """[C, T] float32 like `torchaudio.load(path)` (normalize=True) for PCM16 wavs."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [T, C]
    return torch.from_numpy(np.ascontiguousarray(audio.T)), int(sr)


class SoundfileDataset(CustomDataset):
    def __init__(self, custom_dataset, durations, root: Path = REPO_ROOT, **mel_kwargs):
        super().__init__(custom_dataset, durations=durations, **{**MEL_KWARGS, **mel_kwargs})
        self.root = Path(root)

    def __getitem__(self, index):
        while True:
            row = self.data[index]
            text = row["text"]
            duration = row["duration"]

            # filter by given length
            if 0.3 <= duration <= 30:
                break  # valid

            index = (index + 1) % len(self.data)

        if self.preprocessed_mel:
            mel_spec = torch.tensor(row["mel_spec"])
        else:
            audio, source_sample_rate = load_audio(self.root / row["audio_path"])  # CHANGE 1, 2

            # make sure mono input
            if audio.shape[0] > 1:
                audio = torch.mean(audio, dim=0, keepdim=True)

            # resample if necessary
            if source_sample_rate != self.target_sample_rate:
                if source_sample_rate not in self._resamplers:
                    import torchaudio

                    self._resamplers[source_sample_rate] = torchaudio.transforms.Resample(
                        source_sample_rate, self.target_sample_rate
                    )
                audio = self._resamplers[source_sample_rate](audio)

            # to mel spectrogram
            mel_spec = self.mel_spectrogram(audio)
            mel_spec = mel_spec.squeeze(0)  # '1 d t -> d t'

        return {
            "mel_spec": mel_spec,
            "text": text,
        }


def load_split(split_dir: Path, root: Path = REPO_ROOT) -> SoundfileDataset:
    """`load_dataset(<dir>, dataset_type="CustomDatasetPath")` for one exported (variant, split) directory."""
    split_dir = Path(split_dir)
    arrow, dur = split_dir / "raw.arrow", split_dir / "duration.json"
    if not arrow.is_file() or not dur.is_file():
        raise RecipeError(f"{split_dir}: raw.arrow / duration.json missing (run `run.py prepare`)")
    data = HFDataset.from_file(str(arrow))
    durations = json.loads(dur.read_text(encoding="utf-8"))["duration"]
    if len(durations) != len(data):
        raise RecipeError(f"{split_dir}: {len(durations)} durations for {len(data)} rows")
    return SoundfileDataset(data, durations, root=root)


def frame_sampler(dataset, *, frames: int = FINETUNE["batch_size_per_gpu"], max_samples: int = FINETUNE["max_samples"],
                  random_seed: int | None = FINETUNE["shuffle_seed"]) -> DynamicBatchSampler:
    """`Trainer.train` for batch_size_type="frame" (random_seed=None keeps the sorted order: validation)."""
    return DynamicBatchSampler(SequentialSampler(dataset), frames, max_samples=max_samples,
                               random_seed=random_seed, drop_residual=False)


class EpochBatchSampler(Sampler):
    def __init__(self, inner: DynamicBatchSampler):
        self.inner = inner
        self.epoch = 0
        self.skip = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.inner.set_epoch(self.epoch)

    def set_skip(self, n: int) -> None:
        if not 0 <= int(n) < max(1, len(self.inner)):
            raise RecipeError(f"cannot skip {n} of {len(self.inner)} batches")
        self.skip = int(n)

    def epoch_batches(self) -> list[list[int]]:
        self.inner.set_epoch(self.epoch)
        return list(iter(self.inner))

    def __iter__(self):
        return iter(self.epoch_batches()[self.skip:])

    def __len__(self) -> int:
        return len(self.inner) - self.skip


def worker_init(_worker_id: int) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def make_loader(dataset, batch_sampler, *, num_workers: int, pin_memory: bool, val: bool = False,
                generator: torch.Generator | None = None) -> DataLoader:
    """`generator`: the iterator's base-seed draw comes from it instead of the global RNG (validation)."""
    check_workers(num_workers, val=val)
    return DataLoader(dataset, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
                      batch_sampler=batch_sampler, worker_init_fn=worker_init if num_workers else None,
                      generator=generator, **loader_mp_kwargs(num_workers))
