"""HiFi-GAN (jik876/hifi-gan @ 4769534d45265d52a904b850da5a622601885777, MIT) for the shared vocoder.

Copied library modules (`env`, `meldataset`, `models`, `utils`, `config_v1.json`) with the minimal patches listed
in PATCHES.md (torch 2.x / librosa >= 0.10 API fixes, package-relative imports, an opt-out of peak normalisation).
The training loop of the benchmark is `recipes/vocoder_hifigan/train.py`, adapted from upstream `train.py`.
"""

from pathlib import Path

CONFIG_V1 = Path(__file__).resolve().parent / "config_v1.json"
UPSTREAM_COMMIT = "4769534d45265d52a904b850da5a622601885777"
