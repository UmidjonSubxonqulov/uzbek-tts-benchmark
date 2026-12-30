"""Training recipes of the Uzbek TTS benchmark (CONTRACTS section 4).

- `recipes.m4_matcha`: Matcha-TTS (Track A, M4), our tokens instead of Matcha's English symbols.
- `recipes.vocoder_hifigan`: the shared HiFi-GAN vocoder, fine-tuned from UNIVERSAL_V1.

Both run in `envs/matcha` (Python 3.11) on the cluster. Modules that need torch / Lightning / Matcha import them
lazily, so the pure helpers stay importable (and testable) on the laptop.
"""
