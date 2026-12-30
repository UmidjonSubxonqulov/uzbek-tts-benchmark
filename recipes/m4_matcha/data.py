"""Matcha datamodule for our filelists (needs the Matcha checkout; imported inside the Matcha env only).

Subclasses of `matcha/data/text_mel_datamodule.py` in Matcha-TTS (MIT License, Copyright (c) 2023 Shivam Mehta)
at commit 289ef5157814b567400e26ed43b4d708d06a5cf6, source sha256
682f542e5a76adee5f28187ac135ccb61eca169dfe922def388f44c0a7f29e10. Upstream code is not modified; the
overridden methods are copies with these changes:

- `UzTextMelDataset.get_mel`: `soundfile.read(dtype="float32")` instead of `torchaudio.load` (torchaudio 2.11 needs
  TorchCodec + FFmpeg, absent on the cluster; research notes #4). Same scaling (int16 / 32768), same assertion on
  the sample rate, same `mel_spectrogram` + `normalize`.
- `UzTextMelDataset.get_text`: calls `recipes.m4_matcha.tokens.text_to_sequence` explicitly (the module-level name
  in text_mel_datamodule is rebound to the same function by `compat.install_text_stub`).
- `UzTextMelDataModule.setup`: builds `UzTextMelDataset` (upstream refers to the global `TextMelDataset`).
- `UzTextMelDataModule.{train,val}_dataloader`: upstream arguments plus `worker_init_fn`, which seeds like
  Lightning's `pl_worker_init_function` and makes workers ignore SIGTERM. The queue runner signals the whole
  process group; without this the workers die first and the main process fails inside a batch instead of
  reaching the step boundary where Lightning saves `on_exception.ckpt`.
"""

from __future__ import annotations

import signal
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from torch.utils.data.dataloader import DataLoader

from recipes.m4_matcha import compat
from recipes.m4_matcha import tokens as T

compat.ensure_matcha_importable()
compat.install_text_stub()  # must precede the next import (module-level `from matcha.text import ...`)

from matcha.data import text_mel_datamodule as _tmd  # noqa: E402
from matcha.utils.audio import mel_spectrogram  # noqa: E402
from matcha.utils.model import normalize  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402

compat.rebind_text_names()
compat.check_text_binding()


def worker_init(worker_id: int) -> None:
    """Lightning's worker seeding (when PL_SEED_WORKERS is set by seed_everything(workers=True)) + ignore TERM."""
    try:
        from lightning.fabric.utilities.seed import pl_worker_init_function

        pl_worker_init_function(worker_id)
    except ImportError:  # pragma: no cover
        pass
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


# D-023: the cluster node runs strict overcommit (vm.overcommit_memory=2). A forked DataLoader worker commits the
# parent's whole writable memory again (~3.1 GB for a Matcha training process), and non-persistent workers are
# forked anew every epoch, for the train and the val loader, so two runs of 8 workers exhausted the node's commit
# limit (OSError ENOMEM at an epoch start). Spawned workers start from a fresh interpreter (~1 GB) and persistent
# workers are created once. Neither changes what a batch contains: the sampler and the shuffling stay in the main
# process, and the datasets have no per-worker randomness. Override with UZTTS_LOADER_MP=fork (upstream behaviour).
def loader_mp_kwargs(num_workers: int) -> dict:
    import os
    if not num_workers or num_workers <= 0:
        return {}
    ctx = os.environ.get("UZTTS_LOADER_MP", "spawn")
    if ctx == "fork":
        return {}
    return {"multiprocessing_context": ctx, "persistent_workers": True}


def val_workers(num_workers: int) -> int:
    """The val set is small (one pass of a few batches per epoch): at most 2 workers."""
    return min(2, int(num_workers or 0))


def load_audio(filepath: str) -> tuple[torch.Tensor, int]:
    """[1, T] float32 like `torchaudio.load(filepath)` (normalize=True) for PCM16 mono wavs."""
    audio, sr = sf.read(filepath, dtype="float32", always_2d=True)  # [T, C]
    return torch.from_numpy(np.ascontiguousarray(audio.T)), sr


class UzTextMelDataset(_tmd.TextMelDataset):
    def get_mel(self, filepath):
        audio, sr = load_audio(filepath)
        assert sr == self.sample_rate
        mel = mel_spectrogram(
            audio,
            self.n_fft,
            self.n_mels,
            self.sample_rate,
            self.hop_length,
            self.win_length,
            self.f_min,
            self.f_max,
            center=False,
        ).squeeze()
        mel = normalize(mel, self.data_parameters["mel_mean"], self.data_parameters["mel_std"])
        return mel

    def get_text(self, text, add_blank=True):
        text_norm, cleaned_text = T.text_to_sequence(text, self.cleaners)
        if self.add_blank:
            text_norm = intersperse(text_norm, 0)
        text_norm = torch.IntTensor(text_norm)
        return text_norm, cleaned_text


class UzTextMelDataModule(_tmd.TextMelDataModule):
    def setup(self, stage: Optional[str] = None):  # pylint: disable=unused-argument
        T.variant_of(self.hparams.cleaners)  # fail early on a wrong cleaners value
        args = (
            self.hparams.n_spks,
            self.hparams.cleaners,
            self.hparams.add_blank,
            self.hparams.n_fft,
            self.hparams.n_feats,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.f_min,
            self.hparams.f_max,
            self.hparams.data_statistics,
            self.hparams.seed,
            self.hparams.load_durations,
        )
        self.trainset = UzTextMelDataset(self.hparams.train_filelist_path, *args)  # pylint: disable=attribute-defined-outside-init
        self.validset = UzTextMelDataset(self.hparams.valid_filelist_path, *args)  # pylint: disable=attribute-defined-outside-init

    def train_dataloader(self):
        return DataLoader(
            dataset=self.trainset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            collate_fn=_tmd.TextMelBatchCollate(self.hparams.n_spks),
            worker_init_fn=worker_init,
            **loader_mp_kwargs(self.hparams.num_workers),
        )

    def val_dataloader(self):
        n = val_workers(self.hparams.num_workers)
        return DataLoader(
            dataset=self.validset,
            batch_size=self.hparams.batch_size,
            num_workers=n,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=_tmd.TextMelBatchCollate(self.hparams.n_spks),
            worker_init_fn=worker_init,
            **loader_mp_kwargs(n),
        )
