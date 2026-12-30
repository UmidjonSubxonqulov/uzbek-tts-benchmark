"""finetune-hf-vits (ylacombe/finetune-hf-vits @ 6f3f51f4d667f5c3eef89484d151ffd39d2c2b89) for the RQ2 pair M3 / M5.

Pinned copies of the parts the benchmark needs (PATCHES.md lists each file, its upstream sha256 and its state):
- `configuration_vits`, `feature_extraction_vits`, `modeling_vits_training`: upstream `utils/*`, verbatim. They
  hold `VitsConfig` with the discriminator / training fields, `VitsFeatureExtractor` and the trainable
  `VitsModelForPreTraining` / `VitsDiscriminator` (transformers' own `VitsModel` cannot train).
- `run_vits_parts`: verbatim excerpt of `run_vits_finetuning.py` (the data collator and the loss functions).
- `monotonic_align/core.pyx`: the Cython monotonic alignment search, verbatim; `envs/vits/setup_env.sh` builds it
  into the venv (never inside this directory).

Nothing is imported here: the modules need transformers 4.x (envs/vits), and importing this package must stay
cheap (DataLoader workers and the laptop tests import parts of the recipe without transformers).
"""

UPSTREAM_REPO = "https://github.com/ylacombe/finetune-hf-vits"
UPSTREAM_COMMIT = "6f3f51f4d667f5c3eef89484d151ffd39d2c2b89"
