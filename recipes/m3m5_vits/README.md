# RQ2 recipes: M3 VITS from scratch and M5 MMS-VITS fine-tune

This is the RQ2 pair of the PLAN run table (M3, Track A, 55 A100-hours; M5, Track B, 8 A100-hours) and PREREG H2: **VITS from scratch vs MMS-VITS fine-tuned, with the same code and configuration; only the initial weights differ.**

- **Code.** The model, feature extractor, collator semantics and losses are finetune-hf-vits at commit `6f3f51f4d667f5c3eef89484d151ffd39d2c2b89`, pinned verbatim in `third_party/finetune_hf_vits/` (`PATCHES.md`). The training loop `train.py` is adapted from upstream `run_vits_finetuning.py`; its docstring lists every change, and section 5 below compares every value with upstream.
- **One configuration.** `configs/model_vits_mms_uzb.json` is the model config (the MMS `uzb-script_cyrillic` config with LayerDrop 0), and `configs/rq2_train.json` holds the training hyperparameters. Both runs use both files; `run.json` records their hash (`config_hash`), which is the same for M3 and M5 (tested).
- **Two init folders**, built by `prepare-init`:
  - `models/m3m5_vits/init_mms/` (M5): the MMS generator (`facebook/mms-tts-uzb-script_cyrillic` @ `a78336f1`) plus the original MMS discriminator `D_100000.pth` (`facebook/mms-tts` @ `44cc7fb4`), converted;
  - `models/m3m5_vits/init_scratch_s1/` (M3): the same architecture, randomly initialised with seed 1 by the **original VITS initialisation** (`models.apply_vits_init`, section 2), **including the discriminator**.

  Both folders are written with the same `config.json`, tokenizer files and `preprocessor_config.json` (tested byte for byte).
- **Data.** The FeruzaSpeech full train split, with 16 kHz `audio_16k` (D-004, D-019) and the text `mms_text(text_norm)` (section 2). Validation uses `feruza_val`.
- **Licence.** MMS is CC-BY-NC-4.0, so, as we read the terms, M5 and everything synthesised from it is non-commercial, like everything trained on FeruzaSpeech.

Everything runs on the cluster from the repository root (`$ROOT`). Heavy work goes through `tools/cluster/submit.sh`.

```
PY=envs/vits/.venv/bin/python        # used in every command below
```

## 1. Environment (login node, once)

```bash
bash envs/vits/setup_env.sh            # add --no-tests to skip the CPU tests at the end
```

The script:
- creates `envs/vits/.venv` with **uv-managed CPython 3.11** (`--managed-python`). That Python ships `Python.h`; the system 3.11 that `envs/matcha` got does not, which is why its Cython build failed (`envs/matcha/build_ext.log`);
- installs `torch==2.14.1+cu132` (PyTorch cu132 index) and `envs/vits/requirements.in` in one uv call: transformers 4.46.3, tokenizers 0.20.3, huggingface-hub 0.36.2, safetensors 0.8.0, numpy 1.26.4, soundfile, tensorboard, plus Cython 0.29.35 and setuptools for the build, and pytest. transformers 4.46.3 needs no older torch: the whole loop was run on torch 2.14.1 (CPU). There is no `datasets`, `accelerate`, `matplotlib` or `wandb` (section 5 explains why);
- puts the repo root on `sys.path` with a `.pth` file;
- builds the **monotonic alignment search (MAS)** from one of three sources, tried in order:
  1. upstream `core.pyx` compiled with gcc into the venv as `uztts_vits_mas.core`;
  2. the prebuilt glow-tts `.so` from the sha256-verified matcha-tts 0.0.7.0 cp311 wheel, as `uztts_glow_mas.core`, called on transposed arrays (the VITS core is the exact transpose of the glow-tts one);
  3. the exact numpy port, which costs about 0.25–0.5 s per batch.

  `envs/vits/mas_source.txt` records the choice and every `run.json` has `mas_impl`;
- runs `$PY -m recipes.m3m5_vits.run check-env`, which writes `envs/vits/check_env.json`. It checks:
  - transformers is exactly 4.46.3;
  - the copied modules import;
  - the MAS is identical to a line-by-line port of `core.pyx` on random inputs, ties included;
  - our text encoder equals `transformers.VitsTokenizer`;
  - our feature function equals `VitsFeatureExtractor`;
- writes `envs/vits/requirements.lock` (`uv pip freeze`);
- runs `tests/test_recipes_vits.py` and `tests/test_recipes_vits_integration.py` on CPU, in about a minute. The integration tests train, stop, resume (bit-exact against an uninterrupted run), convert a discriminator, synthesise, export and smoke-test the real code with a tiny model.

## 2. How the pieces fit

**Text** (`text.py`). The function `mms_text(text_norm)` works in four steps:
1. it applies `frontend.translit.lat2cyr`;
2. it turns the hyphen into a space. The MMS tokenizer deletes `-`, so `ota-ona` would become the single word `отаона`;
3. it turns `, . ? ! : ;` into spaces. These marks are not in the MMS vocab, and the tokenizer would delete them anyway;
4. it collapses whitespace.

Then:
- `—` stays. It is in the vocab and is the only pause cue either model sees; this is the same for both runs, a known limit of the pair.
- Every remaining character must be in the 45-entry MMS vocab. Digits are refused (`7–9` are missing, and `text_norm` has none).
- The ids are blank-interspersed exactly as `VitsTokenizer` produces them (2n + 1 ids, blank 0).
- `lat2cyr` never emits `ц щ ы`. Over every Latin unit in every 3-gram context, its only out-of-vocab outputs are the hyphen, the punctuation and an apostrophe at a word edge (tested; vits_notes section 4).

**Index** (`prepare`; `data/processed/vits/`, gitignored):
- `train.jsonl` / `val.jsonl` hold `id`, `audio` (the `audio_16k` path), `n_samples`, `duration`, `n_ids` and `input_ids`. They contain no transcript text.
- `prepare.json` holds the counts, hours, filters, the sha256 of the manifests and of both index files, the text rule's provenance, and the dropped and rejected ids per reason.
- **Rejected:** a text with characters outside the vocab, or audio that is not 16 kHz mono PCM16. `prepare` refuses, reporting the characters with their counts and the ids, unless `--max-reject-frac` allows a small fraction.
- **Dropped and logged** (upstream's filters, strict): `0.9 s < duration < 20.5 s` and `n_ids < 1000`. These drop nothing from the 1–20 s segments. Upstream's 20.0 s / 450 tokens would silently drop long ones.
- `prepare` reads only wav headers. `train` and `smoke` build the index themselves, under a lock, when it is missing.

**Features.** The DataLoader workers read the wav and compute what upstream's `datasets.map` cached:
- the linear spectrogram (513 × F);
- the log-mel (80 × F; Slaney, fmax 8000);
- the waveform.

The code is the same STFT/mel code (`data.fbank`, tested bit-identical to `VitsFeatureExtractor`), and the collate output equals upstream's `DataCollatorTTSWithPadding` in values, shapes and dtypes (tested). No ~30 GB Arrow cache is needed.

**Workers (D-023).**
- Workers are started with `spawn` and are persistent: 4 train workers (`--workers`, at most 8) and 2 val workers (at most 2).
- They import torch, numpy and soundfile, never transformers (tested). That is about 1 GB of commit each, so a run commits about 10–12 GB in total: the main process with CUDA plus 6 workers.
- Workers ignore SIGTERM.
- A batch of 64 long items carries about 200 MB of spectrograms through shared memory, so `/dev/shm` sees about 2 batches per worker.

**Scratch init (M3; `models.apply_vits_init`, rule `vits`, recorded in `init.json` as `init_rule`).** Upstream has no from-scratch option, and HF's `_init_weights` alone is far from VITS where it matters for a scratch run (measured on the full-size model, seed 1): the flows are not the identity at init (`‖flow(x) − x‖ / ‖x‖` = 0.76; VITS 0), the stochastic-duration spline projections are random (std 0.10; VITS 0), the embeddings have std 0.020 (VITS 192^-0.5 = 0.072), and every Conv1d is kaiming-normal (about 2.4 times PyTorch's default). The author's own unmerged `update2` branch changes exactly this Conv1d init. The rule, after `torch.manual_seed(seed)` and the HF constructor:
- every Conv1d / Conv2d / ConvTranspose1d / Linear / Embedding without a weight norm: PyTorch's default init (`reset_parameters`), which is what VITS leaves on them. That covers the HiFi-GAN decoder too: VITS calls `init_weights` (N(0, 0.01)) on its upsampling and resblock convs only after `weight_norm`, which writes into a recomputed tensor and has no effect (tested), so their effective VITS init is the default as well. It also covers the discriminator (HF: kaiming-normal Conv1d, N(0, 0.02) Conv2d);
- the weight-normed WaveNets keep the default init they already have;
- `embed_tokens` ~ N(0, hidden^-0.5); attention q/k/v `xavier_uniform_`;
- every stochastic-duration `ConvFlow.conv_proj` (flows and post flows): exactly zero;
- every coupling layer's `conv_post`: bias 0, weight N(0, 1e-3). VITS uses an exact zero, but the shared training code puts `weight_norm` on `conv_post`, and a zero weight gives g·v/‖v‖ = 0/0 = NaN (tested). With 1e-3 the flows are the identity to 0.4% at init.

Only the init folder changes; the training code and both configs stay shared (the init is the H2 factor). `init_ready` refuses a scratch folder built with another rule (`hf` is kept in `models.scratch_model` for comparisons). This is a proposal for the DECISIONS entry (section 7); the smoke's `loss_trajectory` compares how the two inits start.

**Model and step.** As upstream:
- `VitsModelForPreTraining.from_pretrained(init, config=ours)` with a strict check that no key is missing or unexpected;
- weight norm on the decoder and on the flows' `conv_pre` / `conv_post`;
- the discriminator taken out of the model, with weight norm on its blocks;
- two AdamW optimizers, two ExponentialLR(0.999875) schedulers stepped at every epoch start;
- per step: the forward with labels and MAS, then the discriminator update, then the generator update with `dur + 45·mel + 1·kl + fmaps + gen`.

Precision is fp16 autocast with one GradScaler, which is accelerate's fp16 path written out. There is no gradient clipping; the gradient norms are logged.

**Checkpoints** (`<out>/checkpoints/checkpoint-<step>/`, upstream's accelerate file names):
- `model.safetensors` (generator), `model_1.safetensors` (discriminator), optimizer, scheduler and scaler states, the RNG state, `config.json` and the tokenizer files;
- `state.json`, written last. It also records `ckpt_every`, `on_interval` (step % ckpt_every == 0) and `validated`.

Folders are written atomically, every `--ckpt-every` steps and at a SIGTERM. All but the newest `--keep-full` (2) are pruned to weights only, about 145 MB instead of about 1 GB, so every grid step stays synthesizable for the quality-vs-GPU-hours curve. `--ckpt-every` is required, and a training run's `--max-steps` must be a multiple of it, so the last checkpoint is on the grid too.

**Grid checkpoints only are selection candidates.** A SIGTERM or time-limit stop between two grid steps writes an off-grid checkpoint (`on_interval: false`). It is a resume point only:
- `checkpoints.synthesizable` (used by `synth --run` and by eval/select.py's `vits` layout) leaves it out, so the PREREG 4 candidate set is the fixed grid and never depends on when a job was killed;
- `prune` deletes it once `--keep-full` newer resumable checkpoints exist;
- `prune` rewrites `state.json` before deleting any file, so a crash while pruning never drops a folder out of the candidate set.

**Resume.** The same command resumes from the newest resumable folder:
- the epoch order is a permutation seeded by (seed, epoch), and a resumed epoch skips the batches already trained;
- the LR schedule is restored, so there is no extra decay;
- the RNG states are restored;
- a resumed run is therefore the uninterrupted run (bit-identical on CPU/fp32, tested).

A resume is refused (use a new `--out`) if any of these changed: init, seed, `config_hash`, model config, train/val index sha256, init weights sha256, vocab, or `--ckpt-every` (the candidate grid). `--max-steps` may grow (to another multiple of `--ckpt-every`), to extend a run.

**Stopping.** SIGTERM from the queue runner sets a flag. The run finishes the current step, writes a checkpoint and exits 143.

**Validation.** Validation runs on the first 25 val items every 2000 steps (`val_every`) **and at every checkpoint step**, before that checkpoint is saved:
- so the PREREG 4 tie-break (`loss/val` at the largest logged step ≤ N) reads the value of step N itself;
- a validation that a stop skipped is run when the job resumes (`state.json` `validated`);
- in `eval()` mode, under a fixed seed, without touching the training RNG;
- results: `val_loss_mel`, `val_loss_kl` and `val_loss_duration` in `metrics.jsonl` and TensorBoard;
- plus two syntheses of our own sentences and an alignment image.

It is a monitor only. Checkpoint selection follows PREREG section 4 (section 3.6 below).

**`run.json`.** It holds:
- the run id, init, init folder and init weights sha256 with `init.json`, seed, `max_steps`, `ckpt_every`;
- both configs and `config_hash`, the deviations, and the upstream defaults;
- the index and manifest sha256, items and hours;
- the text rule's provenance, the vocab sha256 and `mas_impl`;
- git, the env lock sha256, torch/transformers/GPU;
- one session per job, `gpu_hours` and `steps`.

## 3. Cluster commands

### 3.1 Download (login node, network; about 706 MB)
```bash
$PY -m recipes.m3m5_vits.run download        # add --with-original-generator for G_100000.pth (436 MB, a cross-check only)
```
- `models/mms_tts_uzb_cyrillic/hf/` receives `facebook/mms-tts-uzb-script_cyrillic` @ `a78336f13aa2fccf66a214223917a3d3981ef5fa`: config.json, vocab.json, tokenizer_config.json, special_tokens_map.json, README.md and model.safetensors (145,232,888 B, sha256 `ef0592f8…fcc7`).
- `models/mms_tts_uzb_cyrillic/full/full_models/uzb-script_cyrillic/` receives `facebook/mms-tts` @ `44cc7fb408064ef9ea6e7c59130d88cac1274671`: `D_100000.pth` (561,078,509 B, sha256 `b32f26d9…4b16`), config.json and vocab.txt. This is where finetune-hf-vits' conversion script takes the discriminator from.
- The fbaipublicfiles tarballs are not used: they publish no checksum.
- Every file is checked against its pinned size and sha256 (`pins.py`), and `download.json` records them.
- The command refuses to run on Windows and with `HF_HUB_OFFLINE=1`.

### 3.2 Smoke test (one short job)
**First, on the login node** (light: it reads the manifests and wav headers only, one process, no GPU):
```bash
$PY -m recipes.m3m5_vits.run prepare
```
- Every FeruzaSpeech `text_norm` must map into the MMS vocab, and the default `--max-reject-frac 0.0` refuses even one record that does not (for example a word-edge apostrophe left by a quotation). The coverage check in vits_notes section 4 covered the ASR corpora, not FeruzaSpeech.
- If it refuses, it prints the characters with their counts and the ids, and writes no `prepare.json`. Then decide (a frontend fix, or a small `--max-reject-frac`), and put the same `--max-reject-frac` on the `prepare` and both `smoke` lines below. The smoke drops the rejected records of its subset under that fraction, and stops otherwise.
- If it succeeds, the index is ready and the job's `prepare` line only checks it.

`queues/rq2_smoke/gpu0.txt`:
```
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run prepare
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run prepare-init --init mms scratch --seed 1
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run smoke --init mms
```
`queues/rq2_smoke/gpu1.txt`:
```
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run smoke --init scratch
```
```bash
bash tools/cluster/submit.sh rq2smoke queues/rq2_smoke --time 02:00:00
```
- If the lanes race, `smoke` builds the missing index or init folder itself; locks under `data/processed/vits/` and `models/m3m5_vits/` serialise it.
- `prepare-init` takes about a minute on CPU (the conversion loads `D_100000.pth` with `weights_only=True`). It checks the pinned hashes, the config against ours, and the parameter counts: 36,285,936 + 46,730,118.
- `smoke` trains 500 steps (`--steps`) at the real batch size on the same 30-minute subset as the Matcha and HiFi-GAN smokes: a seeded sample of `feruza_train_2h`, seed 20261126. It validates about 5 times on the real 25 val items. It writes `experiments/smoke_m3m5_vits_<init>/smoke.json` with:
  - the `common.StepTimer` model: `sec_per_step` and `it_per_s` (20 warm-up steps excluded), `epoch_overhead_s`, `val_sec_per_item`, `startup_s`;
  - `train_items_full`, `val_items_full` and `val_every_steps_full` of the real runs;
  - peak training VRAM;
  - the MAS time per call and its share of a step (`mas_share_of_step`);
  - the first and last mel / KL / discriminator losses, the largest generator gradient norm, and `loss_trajectory` (about 20 window means of the mel, KL, duration, discriminator, generator and feature losses and the gradient norm). Compare the two inits there before the long runs, in particular that the scratch run's losses fall and stay finite;
  - `longest_batch_probe`: one forward/backward of the generator loss on the 64 longest train items (about 20 s each) under fp16, with peak VRAM. If it reports `oom`, rerun both smokes with `--batch-size 32` and use 32 for both runs;
  - `loader_probe`: before the training, the real DataLoader (same workers, spawn, persistent) alone on the **full** index for 40 batches at the real batch size (`--loader-probe-batches`), as `sec_per_batch` (the start-up wave excluded). The 30-minute subset has only about 3 batches per epoch, all prefetched at the epoch start, so `sec_per_step` never waits for data; this probe shows whether the workers keep up. Its workers are shut down before the trainer starts its own (D-023). The probe has the CPU to itself, so it is an upper bound on the loader rate during training (the main process also runs the MAS on the CPU).

### 3.3 Step budgets (reads only the small JSON files)
```bash
$PY -m recipes.m3m5_vits.run budget --smoke experiments/smoke_m3m5_vits_{mms,scratch}/smoke.json --hours 55 --ckpt-every 2500   # S_M3
$PY -m recipes.m3m5_vits.run budget --smoke experiments/smoke_m3m5_vits_{mms,scratch}/smoke.json --hours 8  --ckpt-every 2500   # S_M5
```
- `--ckpt-every` is required and must be the one of the train lines.
- The effective seconds per step are `max(sec_per_step, loader_probe.sec_per_batch) + epoch_overhead_s / ceil(train_items / batch) + val_sec_per_item × 25 / V`, where `V = 1 / (1/2000 + 1/K − 1/lcm(2000, K))` is the mean number of steps between validations (every 2000 steps and at every checkpoint step K). A `data-loading bound` note says when the loader is the slower part.
- `--max-steps` is `(hours × 3600 × 0.85 − startup_s) / that`, rounded down to a multiple of `--ckpt-every`. The slower of the two smokes decides.
- `python -m recipes.m4_matcha.run budget ... --ckpt-every 2500` also accepts these smoke.json files (integration: `common.smoke_budget_row` delegates `model: vits` to `budget.vits_budget_row`, so the numbers are the same).
- **Budget asymmetry.** The PLAN gives the two runs different budgets (55 vs 8 A100-hours), so the step counts differ too, a second difference besides the init (vits_notes #6). Use the same `--ckpt-every` (proposal: 2500) for both runs. The budget is a multiple of it, so the scratch run has a checkpoint at exactly `S_M5`, which allows an **equal-steps comparison** next to the equal-budget one. Record both in DECISIONS before the first RQ2 run (draft: section 7).

### 3.4 Training (one queue line per run, resumable across jobs)
```
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run train --init scratch --seed 1 --max-steps S_M3 --ckpt-every 2500 --out experiments/m3_vits_scratch_s1
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run train --init mms --seed 1 --max-steps S_M5 --ckpt-every 2500 --out experiments/m5_mms_ft_s1
```
- Put the 55-hour M3 line in its own lane (a job lasts at most 3-23:00). The 8-hour M5 line can share a lane with other work.
- A line interrupted by the time limit gets no done-marker; the next job runs it again and it resumes.
- The run ids come from `$PY -m recipes.m3m5_vits.run run-id --init mms --seed 1`. The run warns if `--out` does not follow them.
- `--batch-size` and `--lr` are the only knobs (spec 9.1.5). A change is recorded in `run.json`, changes `config_hash`, and must be the same for both runs.
- `--ckpt-every` is required (no default), a resume key, and must divide `--max-steps`; `train` refuses otherwise.
- Check a line before submitting (login node, read-only): `$PY -m recipes.m3m5_vits.run train ... --dry-run` prints the run id, `config_hash`, `max_steps` / `ckpt_every`, whether the index and init exist (with the scratch `init_rule`), the resume point and the deviations, and fails on an off-grid `--max-steps`.
- **Storage.** A full checkpoint is about 1 GB and a pruned one about 145 MB. M3 at about 200k steps with K = 2500 needs about 12 GB; M5 needs about 2–3 GB.

### 3.5 Synthesis (inside a job; GPU if available; 16 kHz PCM16, D-004)
```bash
$PY -m recipes.m3m5_vits.run synth --ckpt experiments/m5_mms_ft_s1/checkpoints/checkpoint-30000 \
    --texts <TTS-Eval or feruza_test jsonl> --out experiments/m5_mms_ft_s1/synth/<set>_step30000
```
- `--texts` accepts JSONL (`id`, `text_norm`), TSV or plain lines. `--ids <file>` restricts it to those ids.
- The settings are fixed and recorded in `synth.json`: `noise_scale 0.667`, `noise_scale_duration 0.8`, `speaking_rate 1.0` (the MMS config, i.e. the VITS inference defaults).
- Batch size is 1. Each utterance uses `torch.manual_seed(int(sha256(f"{seed}:{id}")[:8], 16) & 0x7FFFFFFF)` with `--seed 1234`, the same rule as the Matcha recipe (PREREG 4).
- The output is the model's 16 kHz waveform clipped to [-1, 1], with no resampling.
- A non-finite or empty output writes no file and is listed under `failures`; PREREG scores it as CER 1.0.
- A text with characters outside the vocab stops the command (`--oov error`). `--oov drop` reads it without them and records that per utterance.
- Existing wavs are skipped. A directory made with another model or other settings is refused.
- `--ckpt` also accepts any `VitsModel.from_pretrained` folder. In particular, `--ckpt models/mms_tts_uzb_cyrillic/hf` gives **zero-shot MMS** with the same text path (Track C).
- `$PY -m recipes.m3m5_vits.run export --ckpt <checkpoint> --out <dir>` writes a standalone `VitsModel` folder (weights without weight norm, plus tokenizer files) for other tools.

### 3.6 Checkpoint selection (PREREG section 4; inside a job)
```
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth --run experiments/m5_mms_ft_s1 --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --out experiments/m5_mms_ft_s1/selection
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth --run experiments/m3_vits_scratch_s1 --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --out experiments/m3_vits_scratch_s1/selection
```
- These lines write `<run>/selection/step<NNNNNNNN>/<id>.wav` plus `done.json` for every complete checkpoint **on the `--ckpt-every` grid** (`--steps` restricts it). Stop checkpoints between grid steps are never candidates. This is the folder layout that `eval/select.py` scores. A step whose `done.json` matches (same weights sha256, texts, ids and settings) is skipped.
- The selection ASR (LARGE char) then scores CER on each step folder; that is the eval module's job (`eval.select score` / `pick`, layout `vits`). CER ties go to the lower validation loss, then the later step. The validation loss is TensorBoard tag `loss/val`: upstream's `val_loss_mel_kl`, written at every validation (also in `metrics.jsonl`), which includes every checkpoint step.
- `eval/select.py` has a `vits` layout that finds the candidates with `recipes.m3m5_vits.checkpoints.synthesizable`, i.e. the same grid-only set as `synth --run`.
- For an equal-steps contrast (section 7), M3's candidates would be restricted to grid steps ≤ `S_M5` (`synth --run ... --steps ...`, `eval.select --ckpts ...`); that needs its own selection rule in DECISIONS first.

## 4. Files

| Path | Content |
|---|---|
| `recipes/m3m5_vits/configs/model_vits_mms_uzb.json` | the model config of both runs |
| `recipes/m3m5_vits/configs/rq2_train.json` | the training configuration of both runs |
| `data/processed/vits/{train,val}.jsonl`, `prepare.json` | the index (ids only, gitignored) |
| `models/mms_tts_uzb_cyrillic/{hf,full}/`, `download.json` | the pinned MMS downloads |
| `models/m3m5_vits/init_mms/`, `init_scratch_s1/` | the two init folders (`init.json` holds provenance and sha256) |
| `experiments/<run_id>/` | `run.json`, `train_config.json`, `metrics.jsonl`, `tensorboard/`, `checkpoints/`, `synth/` |
| `experiments/smoke_m3m5_vits_<init>/smoke.json` | the smoke results |

## 5. Deviations from finetune-hf-vits (for the report)

**Hyperparameters.** Both runs use the same values: the MMS/VITS pretraining recipe (`full_models/uzb-script_cyrillic/config.json`, vits_notes 1.4 and 2.5). The finetune-hf-vits defaults are a few-sample fine-tune recipe. **This is a proposal of the recipe; record it in DECISIONS before the first RQ2 run.**

| Knob | finetune-hf-vits (default / `finetune_mms.json`) | Here (both runs) | Why |
|---|---|---|---|
| learning rate | 5e-5 / 2e-5 | 2e-4 | MMS/VITS value; 2e-5 is about 10× too small for the scratch run |
| AdamW betas, eps | (0.9, 0.999), 1e-8 / (0.8, 0.99), 1e-8 | (0.8, 0.99), 1e-9 | MMS |
| weight decay | AdamW default 0.01 | 0.01 | unchanged (also original VITS) |
| batch | 8 / 16 | 64 (32 if the smoke probe OOMs) | MMS |
| loss weights mel / kl / disc | 35 / 1.5 / 3 | 45 / 1 / 1 | MMS `c_mel 45`, `c_kl 1` |
| gradient clipping | norm 1.0 on G and D | none (the norms are logged) | VITS/MMS (`clip_grad_value_(…, None)`) |
| LayerDrop | 0.1 (MMS HF config) | 0.0 in both init configs | VITS/MMS have none |
| precision | fp32 / fp16 | fp16 | MMS `fp16_run` |
| duration / length filters | 0–20 s, 450 tokens / 1–20 s, 500 | 0.9 s < d < 20.5 s, < 1000 ids | keeps every 1–20 s segment; drops logged (vits_notes #10) |
| validation | every step / 50 steps, train mode, unseeded | every 2000 steps and at every checkpoint step on 25 items, eval mode, seeded | a clean monitor and the tie-break value of each checkpoint; selection is val50 CER |

**Unchanged:**
- the architecture (the MMS config);
- `segment_size` 8192, hop 256, 16 kHz;
- the losses: LSGAN discriminator and generator, feature matching ×2, mel L1, KL, stochastic-duration NLL;
- the update order D then G;
- AdamW for G and D;
- ExponentialLR(0.999875) stepped at each epoch start;
- MAS;
- the HF init (`_init_weights` at `6f3f51f`, not the `update2` branch) as the model code's own init; only the scratch init folder is re-initialised (next table);
- the inference defaults.

**Behaviour and code:**

| What | Upstream | Here | Why |
|---|---|---|---|
| Data | `load_dataset(name, config, split)` + `datasets.map` cache (fork `num_proc`) | our index + on-the-fly features in spawned workers (same code, tested equal) | our manifests; D-023; no ~30 GB cache |
| Text | the dataset's text through `VitsTokenizer` | `mms_text(text_norm)`; out-of-vocab texts refused | CONTRACTS 2.1 (lat2cyr for M5); hyphens would merge words |
| DataLoader | default start method, not persistent, global-RNG shuffle | spawn + persistent; (seed, epoch) permutation with its own generator | D-023; exact resume |
| Mixed precision | accelerate | `torch.autocast(fp16)` + one GradScaler updated after each optimizer step | the same numerics; explicit and testable |
| Discriminator gradients | zeroed after its step: the generator backward's gradients w.r.t. D leak into the next D update | zeroed before the D backward | original VITS order |
| LR decay | one extra decay per resume; accelerate skips the step after an fp16 overflow | exactly once per epoch | the same schedule as a function of the step for both runs |
| Resume | `resume_from_checkpoint: "latest"`; the interrupted epoch restarts with a new shuffle | automatic; skips the trained batches; RNG restored | bit-exact continuation (tested) |
| Checkpoints | `save_state` every `save_steps` (500), not atomic; final `save_pretrained` | atomic `checkpoint-<step>` every `--ckpt-every` (required; divides `--max-steps`) and at SIGTERM; older grid ones pruned to weights; off-grid stop ones deleted once superseded and never selection candidates | resumable jobs; quality-vs-steps curve; PREREG 4 fixed-interval candidates |
| SIGTERM | no handler (work since the last save is lost) | checkpoint at the step boundary, exit 143 | queue runner |
| MAS | Cython only (Python fallback "awfully slow") | Cython, or the prebuilt glow-tts `.so` transposed, or the exact numpy port | the cluster has gcc but the system Python lacks headers |
| Discriminator conversion | `--language_code` downloads without a revision | local pinned files, `weights_only=True`, strict keys, parameter counts | reproducibility; offline jobs |
| From scratch | (no option) | `VitsModelForPreTraining(config)` after `torch.manual_seed(1)`, then the original VITS init (`apply_vits_init`; flow `conv_post` N(0, 1e-3) instead of 0 because of the training weight norm), discriminator random too | H2: "VITS from scratch" (a pretrained discriminator with a random generator would be a third condition) |
| Logging | trackers every step (wandb/TensorBoard), matplotlib images | TensorBoard + `metrics.jsonl` every 50 steps; alignment image without matplotlib | smaller logs, fewer dependencies |
| Telemetry, hub | `send_example_telemetry`, `push_to_hub` | neither | offline jobs |
| Devices | `accelerate launch` (DDP) | one GPU per run | one lane per run |

## 6. Notes and known issues

- **No pause cues.** The MMS vocab has no `, . ? ! : ;`, so neither model sees them; only `—` survives. This is the same for both runs.
- **TorchScript.** `fused_add_tanh_sigmoid_multiply` is `@torch.jit.script`. Its profiling executor switches graphs after the first calls in a process, which changes the last bits of the gradients. Training is unaffected, but bit-exact comparisons need `PYTORCH_JIT=0` (the exact-resume test uses it).
- **GPU path.** The fp16 autocast / GradScaler path, the Cython MAS build and the VRAM at batch 64 are first exercised by the smoke job. The CPU tests cover everything else, including the full step.
- **Budget asymmetry and equal-steps comparison:** see section 3.3.
- **Scratch init.** The original VITS init (section 2), not HF's `_init_weights`; the one unavoidable difference from VITS is the flow `conv_post` (N(0, 1e-3), not 0), because the shared training code puts `weight_norm` on it. With weight norm, the coupling layers' scale g starts near 0 and Adam moves it by at most about one learning rate per step, so the flows can open up only over the first few thousand steps rather than the first few hundred (an estimate from the step size, not measured; the smoke's `loss_trajectory` shows the start). Record the rule with M3 (section 7).
- **Weights on the laptop:** never. `download` refuses to run on Windows. The tests use a tiny random model and synthetic audio with our own sentences.

## 7. Draft DECISIONS entry (for the operator; not yet recorded)

Nothing of RQ2 is in `docs/DECISIONS.md` yet (it ends at D-026). Before the first RQ2 training line, one entry should fix the following. Each point differs from or adds to PREREG H2 and is reported as such.

1. **Primary H2 contrast: equal budget.** M3 is trained for `S_M3` steps (55 A100-hours) and M5 for `S_M5` steps (8 A100-hours), per the PLAN. This gives different step counts, a second difference besides the init, whereas PREREG H2 says only the initial weights differ.
2. **Secondary contrast: equal steps.** M3's selection is restricted to grid checkpoints ≤ `S_M5`. Both runs use the same `--ckpt-every`, and `S_M5` is a multiple of it. The LR schedule is a function of the step alone (ExponentialLR per epoch, the same epochs), so M3 at `S_M5` has M5's schedule. This needs its own selection rule, written down before any selection runs.
3. **The rq2_train.json values for both runs:**
   - lr 2e-4, AdamW (0.8, 0.99), eps 1e-9, weight decay 0.01, ExponentialLR 0.999875 per epoch;
   - fp16, no gradient clipping;
   - loss weights mel / kl / disc 45 / 1 / 1;
   - LayerDrop 0 (model config);
   - filters 0.9 < d < 20.5 s, < 1000 ids;
   - validation every 2000 steps and at every checkpoint step;
   - batch 64, or 32 for both runs if the smoke's `longest_batch_probe` reports `oom`.
4. **The scratch-init rule** `vits` (section 2), versus HF `_init_weights` (`hf`). If the smoke's `loss_trajectory` speaks against it, `models.SCRATCH_INIT_RULE` is the single switch.
5. **The checkpoint grid** `--ckpt-every 2500` for both runs (proposal), with `S_M3` and `S_M5` from `budget --ckpt-every 2500`. Only grid checkpoints are candidates.
6. **The text rule:** hyphen and `, . ? ! : ;` become spaces, and only `—` survives as a pause cue. Add the `--max-reject-frac` from the login-node `prepare` if it is not 0.
7. **One seed per arm (PLAN §4).** The seed level of the two-level bootstrap is degenerate for H2, so the bootstrap runs over sentences only, and the run-to-run variance is not estimated. This is a stated limitation.
