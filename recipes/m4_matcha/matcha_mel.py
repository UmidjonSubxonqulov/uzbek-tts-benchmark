# Copied from Matcha-TTS (MIT License, Copyright (c) 2023 Shivam Mehta), file `matcha/utils/audio.py` at commit
# 289ef5157814b567400e26ed43b4d708d06a5cf6 (PyPI matcha-tts 0.0.7.2),
# source sha256 2f741064bfcc9485d19a42356496d8ae24dec80c3d6ef5ca7f4e8abfbf9c61ca.
# https://github.com/shivammehta25/Matcha-TTS/blob/289ef5157814b567400e26ed43b4d708d06a5cf6/matcha/utils/audio.py
#
# Role: the reference mel function of the benchmark. Matcha trains on `matcha.utils.audio.mel_spectrogram`
# (identical code); the HiFi-GAN copy in third_party/hifigan must produce bit-identical mels (CONTRACTS 4.2),
# which tests/test_recipes_hifigan.py asserts against this file, and `recipes.m4_matcha.run smoke` asserts this file
# against the installed Matcha at runtime.
#
# Changes against the source (the computation is unchanged):
#   1. `from librosa.filters import mel` is guarded, so this module imports where librosa is not installed
#      (the laptop test venv); calling mel_spectrogram without librosa raises ImportError, unless a test injects
#      `librosa_mel_fn`.
#   2. This header and the module docstring.
"""Matcha-TTS mel spectrogram (Slaney mel, natural log with clamp 1e-5, reflect pad (n_fft-hop)/2, center=False)."""
import numpy as np
import torch
import torch.utils.data
from scipy.io.wavfile import read

try:  # CHANGE 1
    from librosa.filters import mel as librosa_mel_fn
except ImportError:  # pragma: no cover - depends on the environment
    librosa_mel_fn = None

MAX_WAV_VALUE = 32768.0


def load_wav(full_path):
    sampling_rate, data = read(full_path)
    return data, sampling_rate


def dynamic_range_compression(x, C=1, clip_val=1e-5):
    return np.log(np.clip(x, a_min=clip_val, a_max=None) * C)


def dynamic_range_decompression(x, C=1):
    return np.exp(x) / C


def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    return torch.log(torch.clamp(x, min=clip_val) * C)


def dynamic_range_decompression_torch(x, C=1):
    return torch.exp(x) / C


def spectral_normalize_torch(magnitudes):
    output = dynamic_range_compression_torch(magnitudes)
    return output


def spectral_de_normalize_torch(magnitudes):
    output = dynamic_range_decompression_torch(magnitudes)
    return output


mel_basis = {}
hann_window = {}


def mel_spectrogram(y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax, center=False):
    if torch.min(y) < -1.0:
        print("min value is ", torch.min(y))
    if torch.max(y) > 1.0:
        print("max value is ", torch.max(y))

    global mel_basis, hann_window  # pylint: disable=global-statement
    if f"{str(fmax)}_{str(y.device)}" not in mel_basis:
        if librosa_mel_fn is None:  # CHANGE 1
            raise ImportError("librosa is required for the mel filterbank")
        mel = librosa_mel_fn(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)
        mel_basis[str(fmax) + "_" + str(y.device)] = torch.from_numpy(mel).float().to(y.device)
        hann_window[str(y.device)] = torch.hann_window(win_size).to(y.device)

    y = torch.nn.functional.pad(
        y.unsqueeze(1), (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)), mode="reflect"
    )
    y = y.squeeze(1)

    spec = torch.view_as_real(
        torch.stft(
            y,
            n_fft,
            hop_length=hop_size,
            win_length=win_size,
            window=hann_window[str(y.device)],
            center=center,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
    )

    spec = torch.sqrt(spec.pow(2).sum(-1) + (1e-9))

    spec = torch.matmul(mel_basis[str(fmax) + "_" + str(y.device)], spec)
    spec = spectral_normalize_torch(spec)

    return spec


# Mel parameters of the benchmark (spec 9.1.3; D-019): identical to Matcha's configs/data/ljspeech.yaml and
# HiFi-GAN config_v1.json. Not part of the copied file.
MEL_PARAMS = {
    "n_fft": 1024,
    "num_mels": 80,
    "sampling_rate": 22050,
    "hop_size": 256,
    "win_size": 1024,
    "fmin": 0,
    "fmax": 8000,
}


def benchmark_mel(y: torch.Tensor) -> torch.Tensor:
    """`mel_spectrogram` with the benchmark parameters; `y` is [B, T] float32 in [-1, 1] -> [B, 80, frames]."""
    p = MEL_PARAMS
    return mel_spectrogram(y, p["n_fft"], p["num_mels"], p["sampling_rate"], p["hop_size"], p["win_size"],
                           p["fmin"], p["fmax"], center=False)
