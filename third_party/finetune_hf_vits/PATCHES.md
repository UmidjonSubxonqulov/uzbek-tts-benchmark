# third_party/finetune_hf_vits: provenance and patches

Source: https://github.com/ylacombe/finetune-hf-vits at commit `6f3f51f4d667f5c3eef89484d151ffd39d2c2b89` (`main` HEAD, 2024-02-12, "Merge pull request #10 from ylacombe/update1"; the repository has no tags). The unmerged branch `update2` (`5ad6f075`, it changes the Conv1d init) is deliberately not used. The codeload tarball of that commit had sha256 `d313902d1c198d6ffba44562f31985266cc86e9e081f50d2bc091e4f757b85cf` on 2026-11-27; GitHub archives are not byte-stable, so the files are pinned by their own sha256 below.

Licences:
- the repository: MIT, Copyright (c) 2023 Yoach Lacombe (`LICENSE` here, sha256 `8fbdfa3fd712d5a759dba2fd25f749874530b07e68348684804c6c58b8c8ba1d`, identical to upstream);
- `modeling_vits_training.py` carries its own Apache License 2.0 notice (Copyright 2023 The Kakao Enterprise Authors and the HuggingFace Inc. team; it derives from transformers' `modeling_vits.py`). The licence text is `LICENSE-Apache-2.0`, copied from the `transformers-4.46.3` wheel's dist-info (sha256 `77fd4710def9ec3c0f6225800e0235f15a425abd4a8b03559127fcd782612049`).

The weights trained with this code start from MMS (CC-BY-NC-4.0) or from FeruzaSpeech (non-commercial terms); see `recipes/m3m5_vits/README.md`.

## Files

Every copied file starts with a provenance header that ends with the line `# --- end of provenance header ---`. For the verbatim files, the bytes after that line are the upstream file exactly; `tests/test_recipes_vits.py` checks their sha256.

| File here | Upstream file | Upstream sha256 | State |
|---|---|---|---|
| `configuration_vits.py` | `utils/configuration_vits.py` | `69ef4d682c3ccdd1dd6fbcd971725e1c6af381916e50b06f2002027b6eba8882` | verbatim + header |
| `feature_extraction_vits.py` | `utils/feature_extraction_vits.py` | `8a9d74251ad5a84420e09b8faf1489ee5b0b669a16e1a490e91b75cea05e25cf` | verbatim + header |
| `modeling_vits_training.py` | `utils/modeling_vits_training.py` | `c1c4c131fa939fdc8c4a38d2073f9e85542629f25887a1b7a44799ffbb737d0e` | verbatim + header |
| `monotonic_align/core.pyx` | `monotonic_align/core.pyx` | `d00477e6efbf3e65373cc31069ad3da63d14f634c8251f63ce8d1f036440b1d1` | verbatim + header (comment lines; Cython compiles the same code) |
| `run_vits_parts.py` | `run_vits_finetuning.py` lines 296-436 | file `c694bb3ea8960e8f3e0e79a7696586ce63672c4f2a1880adefaefed92b5626c7`, excerpt `8779a49101008474fef2d23f1e8b091c1dc4405901f659d52d4ae6bd1adb3c04` | excerpt: `DataCollatorTTSWithPadding`, `discriminator_loss`, `feature_loss`, `generator_loss`, `kl_loss` verbatim, below the imports they need (source lines 11-16 and 32) |
| `LICENSE` | `LICENSE` | `8fbdfa3fd712d5a759dba2fd25f749874530b07e68348684804c6c58b8c8ba1d` | verbatim |
| `LICENSE-Apache-2.0` | transformers 4.46.3 wheel `LICENSE` | `77fd4710def9ec3c0f6225800e0235f15a425abd4a8b03559127fcd782612049` | verbatim (for `modeling_vits_training.py`) |
| `__init__.py` | (new) | | package marker; imports nothing |
| `PATCHES.md` | (new) | | this file |

`modeling_vits_training.py` imports `.configuration_vits` (relative in upstream already), so the package needs no import patch. No upstream file is modified.

Not copied:
- `run_vits_finetuning.py` (except the excerpt). Its `main()` is adapted in `recipes/m3m5_vits/train.py`, whose docstring lists every difference (data from our index, plain torch AMP instead of accelerate, discriminator gradients zeroed before its backward, per-epoch LR decay exactly once per epoch, seeded epoch order with exact resume, atomic checkpoints and SIGTERM, eval-mode validation).
- `convert_original_discriminator_checkpoint.py` (sha256 `c9d2f1d262492fb4158592da4b079fff42f7a9dd4e17d7726f6aa37648ff20f1`): its logic is adapted in `recipes/m3m5_vits/models.py` (`convert_mms_discriminator`, `build_mms_init`) with local files only (no `--language_code`, which downloads without a revision), `weights_only=True` loading and strict key checks.
- `monotonic_align/__init__.py` (sha256 `e48740383d59ed496831be9dffd35116c5e83488c443787d9af39287f02d3b79`): its `maximum_path` wrapper is `recipes/m3m5_vits/mas.py: make_maximum_path` with the core function as a parameter (the Cython build, the prebuilt glow-tts `.so` with a transpose, or the numpy port).
- `monotonic_align/setup.py` (`from distutils.core import setup`): `envs/vits/setup_env.sh` builds `core.pyx` with an equivalent setuptools call into the venv, never in this directory.
- `utils/plot.py` (matplotlib; TensorBoard images) and `utils/romanize.py` (uroman; MMS Uzbek Cyrillic does not use it), `utils/__init__.py`, `requirements.txt`, `training_config_examples/`, `README.md`.

## Known upstream behaviours kept unchanged in the copied model code

- `torch.nn.utils.weight_norm` (deprecated) on the decoder, the flows' `conv_pre` / `conv_post` and the discriminators; `parametrizations.weight_norm` in the WaveNets. Warnings only on torch 2.14.
- `@torch.jit.script` on `fused_add_tanh_sigmoid_multiply`: deprecated in torch 2.14 (warning). Its profiling executor switches to an optimized graph after the first calls in a process, so two fresh runs in one process can differ in the last bits; the exact-resume test therefore runs with `PYTORCH_JIT=0`.
- `torch.stft(..., return_complex=False)` in `VitsFeatureExtractor._torch_extract_fbank_features`: works with a deprecation warning on torch 2.14.
- LayerDrop draws `np.random.uniform` per layer even when `layerdrop` is 0 (it consumes the numpy RNG; the recipe saves and restores that state).
- `_init_weights` (scratch init): `Linear` / `Conv2d` normal(0, 0.02), `LayerNorm` 1/0, `Conv1d` kaiming-normal with uniform bias, `Embedding` normal(0, 0.02), `ConvTranspose1d` PyTorch default. This is HF's init, not the original VITS one. The WaveNet convs carry `parametrizations.weight_norm` from construction, so `nn.init.kaiming_normal_(module.weight)` writes into a recomputed tensor and has no effect: their weights keep PyTorch's default init (checked: std 0.0186 = 1/sqrt(3 fan_in) for `posterior_encoder.wavenet.in_layers[0]`, not kaiming-normal 0.0456); their biases are re-initialised. The full-size scratch model has exactly the MMS parameter counts (36,285,936 + 46,730,118). The recipe does not rely on this init for M3: `recipes/m3m5_vits/models.py: apply_vits_init` re-initialises the scratch init folder with the original VITS initialisation (rule `vits`, recorded in its `init.json`); the copied model code is unchanged.
