# third_party/hifigan: provenance and patches

Source: https://github.com/jik876/hifi-gan at commit `4769534d45265d52a904b850da5a622601885777` (2020-12-02, the last commit; the repository is frozen). Licence: MIT, Copyright (c) 2020 Jungil Kong. The licence is in `LICENSE` here (sha256 `5eec017ce442989e01a46cd9cd6aeb13cd0aa3b3943f681577bda00475afaa23`, identical to upstream).

Every copied `.py` file starts with a header naming the source file and its sha256.

## Files

| File here | Upstream file | Upstream sha256 | State |
|---|---|---|---|
| `LICENSE` | `LICENSE` | `5eec017ce442989e01a46cd9cd6aeb13cd0aa3b3943f681577bda00475afaa23` | verbatim |
| `config_v1.json` | `config_v1.json` | `719a04c531031802c3da7207e5093057d5f2d7c6b0a457c77041d01bb7d93c6e` | verbatim (byte-identical) |
| `env.py` | `env.py` | `f5212e8402468ba2b68f79fac906ae48b0762625db368232bbff3bc31fa2b42b` | verbatim + header |
| `models.py` | `models.py` | `6b2c446e551fa3f0855cf02d4c4dc178d7046aa6f3cda2b42321658b281673b2` | patched: P-M1 |
| `utils.py` | `utils.py` | `bd93329bf20c16d5226bd9e57d26b1a4afc453fb267081d810a8e0d4ddc73bed` | patched: P-U1, P-U2 |
| `meldataset.py` | `meldataset.py` | `962d677d612eda63dd0cfecec8b85a6f01be5b3626e3bdba98139d0f689e9022` | patched: P-D1 to P-D6 |
| `__init__.py` | (new) | | package marker, `CONFIG_V1` path |
| `PATCHES.md` | (new) | | this file |

Not copied: `inference.py`, `inference_e2e.py`, `config_v2.json`, `config_v3.json`, `requirements.txt`. Upstream `train.py` (sha256 `7081e768985d2cbf7e00adf5465bdef532324cd0599af30c651c3104eb6d9b3f`) is not copied verbatim. Its loop is adapted in `recipes/vocoder_hifigan/train.py`, whose docstring lists every difference.

## Patches

| Id | File | Change | Why |
|---|---|---|---|
| P-M1 | `models.py` | `from utils import ...` becomes `from .utils import ...` | Package-relative import. Upstream relies on top-level modules (`utils`, `env`), which clash with other repos' top-level modules. |
| P-U1 | `utils.py` | `matplotlib` is imported inside `plot_spectrogram` | The module imports without matplotlib (the laptop test venv). The function is unchanged. |
| P-U2 | `utils.py` | `load_checkpoint(filepath, device, weights_only=True)` passes `weights_only` to `torch.load` | torch ≥ 2.6 changed the default. `g_*` / `do_*` hold only tensors, dicts, lists and numbers, which the weights-only unpickler loads, including the legacy pre-zip format of the 2020 UNIVERSAL_V1 files. The recipe falls back to full unpickling only for files whose sha256 is one of the known UNIVERSAL_V1 hashes (`recipes/vocoder_hifigan/model_io.py`); a file is never trusted by its own hash. |
| P-D1 | `meldataset.py` | `librosa_mel_fn(sr=..., n_fft=..., n_mels=..., fmin=..., fmax=...)` | librosa ≥ 0.10 made `filters.mel` keyword-only. Positional arguments raise `TypeError`. |
| P-D2 | `meldataset.py` | `torch.view_as_real(torch.stft(..., return_complex=True))` | torch 2.x removed real-valued `stft` output: without `return_complex` it raises `RuntimeError`. `view_as_real` restores the `[..., 2]` layout, so `sqrt(pow(2).sum(-1) + 1e-9)` is unchanged. |
| P-D3 | `meldataset.py` | The filterbank cache test uses the stored key `f"{fmax}_{device}"` | Upstream tested `fmax not in mel_basis` against string keys and rebuilt the basis on every call. The values are identical. |
| P-D4 | `meldataset.py` | The librosa imports are guarded | The module imports without librosa. Functions that need librosa still raise `ImportError`. |
| P-D5 | `meldataset.py` | New `MelDataset(..., peak_normalize=True)` keyword. The default keeps upstream behaviour. | Upstream GT-mel training peak-normalizes every file (`normalize(audio) * 0.95`), but Matcha computes mels from the raw waveform. The benchmark passes `False`, so the vocoder's input mels equal Matcha's mels of the same −23 LUFS audio (CONTRACTS 4.2). |
| P-D6 | `meldataset.py` | `MelDataset` raises on non-int16 wav data | Upstream divides any dtype by 32768, which would silently corrupt float wavs. Our wav22k files are PCM16. |

P-D1, P-D2 and P-D3 are exactly the fixes Matcha-TTS applied in its copy, `matcha/utils/audio.py` at 289ef51. With them, `meldataset.mel_spectrogram` is bit-identical to Matcha's `mel_spectrogram`. `tests/test_recipes_hifigan.py` asserts this against `recipes/m4_matcha/matcha_mel.py`, which is a verbatim copy of Matcha's file. At runtime, `python -m recipes.vocoder_hifigan.run smoke` asserts it against the installed Matcha.

## Deliberately not changed

- `torch.nn.utils.weight_norm` is kept. It emits a `FutureWarning` on torch 2.x but still works. The newer `torch.nn.utils.parametrizations.weight_norm` renames the state-dict keys (`weight_g`/`weight_v` become `parametrizations.weight.original0/1`), which would break loading UNIVERSAL_V1.
- `torch.autograd.Variable` does not appear in the copied files. Upstream `train.py` used it; it is a no-op.
- `scipy.io.wavfile.read` and `MAX_WAV_VALUE = 32768.0` are kept. They give the same scaling as Matcha's loader (int16 / 32768).
