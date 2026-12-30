"""RQ2 recipes: M3 VITS from scratch and M5 MMS-VITS fine-tune, one code path and one configuration; only the
initial weights differ (PREREG H2, PLAN run table). Entry point: `python -m recipes.m3m5_vits.run` (envs/vits).

Module map:
- `pins`: pinned revisions, sha256, sizes, paths, run ids, the MMS tokenizer / config files (stdlib only).
- `text`: text_norm -> MMS input string and ids (`mms_text`, `check`, `encode`; stdlib + frontend.translit).
- `plan`: TrainConfig / model config / RunPlan, config hash, deviations, run.json facts (stdlib only).
- `prepare`: data/processed/vits index from the manifests (stdlib + soundfile headers).
- `checkpoints`: checkpoint folder naming, completeness, resume point, pruning (stdlib only).
- `budget`: --max-steps from smoke.json (stdlib only).
- `mas`: monotonic alignment search implementations (numpy; Cython / prebuilt when installed).
- `data`: dataset, collate, epoch sampler, spawn DataLoader settings (torch, no transformers: worker side).
- `models`: init folders (MMS conversion, scratch init), loading for training and inference, export.
- `train`: the training loop (adapted from finetune-hf-vits run_vits_finetuning.py) and the smoke test.
- `synth`: synthesis to 16 kHz PCM16 with per-utterance seeds.
- `download`: MMS weights on the cluster login node.
Modules that need torch / transformers import them lazily, so the stdlib modules stay testable on the laptop.
"""
