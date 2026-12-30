# Shared HiFi-GAN vocoder

This is the HiFi-GAN V1 vocoder shared by the Track A models (spec 8 and 9.2.2). The binding interface is CONTRACTS 4.2.

- **Starting point.** Fine-tuning starts from the jik876 UNIVERSAL_V1 checkpoint: the generator `g_02500000` and the discriminators with optimizer states `do_02500000`.
- **Training data.** It uses the FeruzaSpeech train wav22k files (`data/manifests/feruza_train.jsonl`) with ground-truth mels. Validation uses `feruza_val`.
- **Mel function.** The mel function is bit-identical to Matcha's. `tests/test_recipes_hifigan.py` asserts this against a verbatim copy of Matcha's file, and `smoke` asserts it against the installed Matcha.
- **Code.** The code is `third_party/hifigan/` (jik876 @ `4769534`, MIT; the patches are in `PATCHES.md`). The loop is `recipes/vocoder_hifigan/train.py`, adapted from upstream `train.py`; its docstring lists every difference.
- **Environment.** The run uses the Matcha environment `envs/matcha` (see `recipes/m4_matcha/README.md`).

```
PY=envs/matcha/.venv/bin/python
```

## 1. Download the universal checkpoint (cluster login node, once; never on the laptop)
```bash
$PY -m recipes.vocoder_hifigan.run download            # -> models/hifigan/universal_v1/
```
- **Generator `g_02500000`.** It comes from the Matcha-TTS checkpoints release, with two pinned Hugging Face mirrors as fallback. Its sha256 must equal `771eaf4876485a35e25577563d390c262e23c2421e4a8c929eacfde34a5b7a60`, which all three mirrors agree on.
- **Discriminator `do_02500000` (960 MB).** It comes first from the official Google Drive file `1O63eHZR9t1haCdRHQcEgMfMNxiOciSru` via gdown. A Drive copy must have the expected size (else the mirror is used); it is compared with the mirror's LFS sha256 `9418cde9...`, and the result is recorded. If Drive fails, it comes from the only Hugging Face mirror (`AlexAlexBabarika/hifigan-universal-v1@f3a56e96`, unofficial), which must match that hash.
- **Files written.** `download.json` records sha256, size, source and URL. `do_02500000.source` records where the discriminator came from.
- **Existing files.** Files already fetched by `tools/setup/setup_round1.sh` use the same directory and are kept after a check:
  - the generator must match its sha256;
  - the discriminator must have exactly 960,411,640 bytes, otherwise it is refused (remove it and rerun). Its sha256 is compared with the mirror's; a mismatch is recorded as a `warning` in `download.json`.
- **Unpickling.** Training loads both files with `weights_only=True`. Full unpickling, which can execute code, is allowed only for files whose sha256 is one of the two known UNIVERSAL_V1 hashes. A discriminator copy with any other hash must load with `weights_only=True` or it is refused.
- **Other options.** `--no-drive` skips Google Drive. `--generator-only` fetches the generator alone. Without `do_02500000`, training initialises MPD/MSD randomly and records `discriminator_init: random` in `run.json`. `--require-discriminators` makes that an error instead.
- The command refuses to run on Windows.

## 2. Smoke test (inside the smoke job; see the Matcha README for the queue file)
```
envs/matcha/.venv/bin/python -m recipes.vocoder_hifigan.run smoke
```
- It trains 500 steps on the same 30-minute subset as the Matcha smoke test (a seeded sample of `feruza_train_2h`) and validates on 8 val items at step 0 and at the end.
- It writes `experiments/smoke_voc_hifigan/smoke.json` with:
  - the timing model (`common.StepTimer`; 20 warm-up steps excluded): `sec_per_step` / `it_per_s` (steady-state wall time per step, including data loading), `epoch_overhead_s`, and `val_sec_per_item` from the timed validations;
  - `train_items_full` and `val_items_full`, the sizes of the real run's data;
  - peak VRAM, the first and last losses, and the mel-identity check.

## 3. Fine-tuning (one queue line, resumable across jobs)
```
envs/matcha/.venv/bin/python -m recipes.vocoder_hifigan.run train --out experiments/voc_hifigan_ft --max-steps S_VOC
```
- **`S_VOC`.** PLAN gives 25 A100-hours. Use `$PY -m recipes.m4_matcha.run budget --smoke experiments/smoke_voc_hifigan/smoke.json --hours 25`. It charges `sec_per_step`, plus `epoch_overhead_s` spread over `floor(train_items_full / 16)` steps, plus one validation of `val_items_full` items every `--val-every-steps` (default 1000, the `train --val-every` default). The paper and the maintainer report that 50k to 100k fine-tuning steps already give good quality, so a smaller `S_VOC` is reasonable.
- **Hyper-parameters.** They come from `config_v1.json`: batch 16, AdamW lr 2e-4 with betas (0.8, 0.99), ExponentialLR 0.999 per epoch, segment 8192, 22050 Hz, 80 mels, fmax 8000, `fmax_for_loss: null`. Training is fp32 with no gradient clipping. `--batch-size` and `--lr` change them and are recorded.
- **Start.** The universal weights are loaded strictly, then `steps = 0`, `epoch = 0` and a fresh optimizer. The universal `steps`, `epoch` and learning rate are recorded in `run.json` (`init_info`).
- **Checkpoints** (`<out>/checkpoints/`):
  - `g_NNNNNNNN` (55 MB) every `--ckpt-every` steps (default 5000), all kept;
  - `do_NNNNNNNN` (about 960 MB), only the newest `--keep-do` (default 2);
  - `config.json` beside them.
  `NNNNNNNN` is the number of completed updates.
- **Resume.** The same command resumes from the newest step that has both files. Optimizer and LR-scheduler states are restored exactly.
- **Stopping.** SIGTERM leads to a checkpoint at the next step boundary and exit code 143.
- **Validation.** Every `--val-every` steps (default 1000) and once at step 0, which measures the universal model on our val set. It runs on the whole `feruza_val` set, one full utterance at a time. Results go to `<out>/metrics.jsonl` (`val_mel_l1`) and to TensorBoard (`<out>/logs`).
- **`run.json`.** It holds the config and its hash, the manifest and file-list sha256, the init sha256, the discriminator source, the sessions and `gpu_hours`.

For synthesis, pass a generator file, for example `--vocoder experiments/voc_hifigan_ft/checkpoints/g_00100000`, to `recipes.m4_matcha.run synth`. The `config.json` next to it is used.

## 4. Deviations from upstream (for the report)

| What | Upstream (jik876 `train.py`, fine-tuning from a checkpoint dir) | Here | Why |
|---|---|---|---|
| Start from UNIVERSAL_V1 | resumes at step 2.5M with the decayed LR, optimizer moments and universal epoch. The epoch loop can even be empty, because it runs `range(last_epoch, 3100)`. | weights loaded strictly; steps 0, epoch 0; fresh AdamW at the config LR | transfer learning with a clean, documented schedule (research notes #12) |
| Peak normalisation | `normalize(audio) * 0.95` on GT-mel training | off (`MelDataset(peak_normalize=False)`) | the vocoder input then equals Matcha's mels of the same −23 LUFS audio (CONTRACTS 4.2) |
| Length | `--training_epochs 3100` | `--max-steps` | equal-budget protocol |
| Checkpoint names | the 0-based index of the step that wrote them | the number of completed updates | clarity |
| Old checkpoints | all kept | all `g_` kept; `do_` beyond the newest 2 deleted | 960 MB each |
| Resume | `g_` and `do_` picked independently; scheduler re-created with `last_epoch` (one extra decay per resume) | newest complete pair; scheduler state saved and restored | correctness |
| Data list | `<wavs_dir>/<id>.wav` from LJSpeech filelists | absolute wav22k paths from our manifests | our data |
| Multi-GPU | `mp.spawn` DDP over all visible GPUs | one GPU per process | one GPU per lane |
| Logging | stdout every 5 steps, TensorBoard | stdout every 50 steps, TensorBoard, `metrics.jsonl`, a step-0 validation | smaller logs |
| torch 2.x / librosa ≥ 0.10 | — | patches P-D1 to P-D3 (the same as Matcha's) and P-U2 | API changes |

The following are unchanged:
- the architecture: V1, with weight-norm keys `weight_g`/`weight_v`;
- the losses: LSGAN, feature matching ×2, mel L1 ×45;
- the update order: D then G;
- the per-epoch LR decay;
- `cudnn.benchmark`;
- seed 1234, and a dataset shuffled once with a non-shuffling loader;
- validation on full utterances with batch 1.

## 5. Open points

- The discriminator's only Hugging Face copy is unofficial. If Drive works, `download.json` shows whether the official file matches it (`matches_hf_mirror_sha256`).
- GT-mel fine-tuning sometimes loses speaker identity on small sets (hifi-gan issue #54). FeruzaSpeech is about 50 h of one speaker, so this is not expected. GTA fine-tuning on Matcha outputs is not part of the MVP.
- Our audio is upsampled from 16 kHz, so the mel loss above 8 kHz (`fmax_for_loss: null`) sees an almost empty band. This is kept as upstream and noted in the report (D-004, D-019).
