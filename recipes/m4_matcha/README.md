# M4 Matcha-TTS recipe

This is Track A, model M4, the main model for RQ3. The binding interface is CONTRACTS 4.1, and the rules are in spec 9.1.

The recipe is the official LJSpeech recipe of Matcha-TTS at commit `289ef5157814b567400e26ed43b4d708d06a5cf6` (= PyPI `matcha-tts` 0.0.7.2). It differs from upstream in three ways:
- our tokens replace Matcha's espeak phonemes;
- every per-dataset value is set from our data;
- the run is budgeted in steps and can be resumed.

The deviations are listed at the end. Everything runs on the cluster from the repository root (`$ROOT`). Heavy work goes through `tools/cluster/submit.sh`, which allows one job of ours at a time and never a PENDING job.

```
PY=envs/matcha/.venv/bin/python        # used in every command below
```

## 1. Environment (login node, once)

```bash
bash recipes/m4_matcha/setup_env.sh            # add --no-tests to skip the CPU tests at the end
```

The script:
- creates `envs/matcha/.venv` (Python 3.11) with uv;
- installs `torch==2.14.1+cu132` and `torchaudio==2.11.1+cu132` from `https://download.pytorch.org/whl/cu132`, together with `envs/matcha/requirements.in` from PyPI. This is one `uv pip install --index-strategy unsafe-best-match` call, so numpy stays at 1.26.4;
- fetches the Matcha source at the pinned commit into `envs/matcha/src/Matcha-TTS` and checks every file against `recipes/m4_matcha/matcha_289ef51.sha256`;
- puts the checkout and the repo root on `sys.path` through a `.pth` file. Matcha's `install_requires` (gradio, optuna, notebook, ...) are not installed.

The Cython monotonic alignment search (MAS) comes from one of three sources, tried in order:
1. `setup.py build_ext --inplace` when `gcc` exists;
2. otherwise the prebuilt `core.cpython-311-x86_64-linux-gnu.so` from the PyPI 0.0.7.0 cp311 wheel. The wheel's sha256 is verified, and its `core.pyx` is identical;
3. otherwise the recipe falls back to `recipes/m4_matcha/mas.py`. This is an exact numpy port, tested to give identical paths including ties, but slower: about 0.7 s for a 32×600×1700 batch on a laptop CPU.

`envs/matcha/mas_source.txt` says which source was used, and every `run.json` records `matcha.mas_impl`.

The script then:
- runs `$PY -m recipes.m4_matcha.run check-env`, which writes `envs/matcha/check_env.json`. It checks the imports (including the diffusers symbols), the `matcha.text` stub, the MAS, the vocab sizes, and that our copied mel function is bit-identical to the installed Matcha;
- writes `envs/matcha/requirements.lock` with `uv pip freeze`;
- runs `tests/test_recipes_{matcha,hifigan,integration}.py` on CPU. The integration test trains, resumes, stops, inits, synthesises and smoke-tests the real Matcha code in about a minute.

## 2. How the pieces fit

**Text.**
- Filelist lines are `<abs path wav22k>|<space-joined tokens>`. The tokens are `frontend.tokenize.tokens(text_norm, variant)`.
- `recipes/m4_matcha/tokens.py` replaces `matcha.text`. It is registered in `sys.modules` before `matcha.data.text_mel_datamodule` is imported, because that module binds `text_to_sequence` at import time. The bound name is then checked.
- The variant travels in Matcha's own `cleaners` key, as `[uz_tokens_<A|B|C>]`.
- Ids come from `frontend.tokenize.encode` with `build_vocab(variant)`. PAD (`<pad>`) is id 0, which is Matcha's `intersperse` blank, so `add_blank: True` stays as in the official recipe. `n_vocab = len(vocab)`.
- espeak is never loaded.

**Audio.**
- `recipes/m4_matcha/data.py` subclasses Matcha's dataset. It reads wavs with soundfile (`torchaudio.load` needs TorchCodec + FFmpeg) and otherwise calls Matcha's own `mel_spectrogram` / `normalize`.
- Mel settings: 22050 Hz, 80 mels, n_fft 1024, hop 256, win 1024, fmin 0, fmax 8000.

**Configs.**
- Each run snapshots Matcha's `configs/` plus `recipes/m4_matcha/configs/{data/uz.yaml,experiment/uz_matcha.yaml}` into `<out>/hydra_configs/`.
- It composes `train.yaml` with `experiment=uz_matcha` and the overrides from `recipes/m4_matcha/plan.py`.
- It saves the resolved config as `<out>/config.yaml` (and `config_resolved.json`).

**Statistics.**
- `export` computes `mel_mean` / `mel_std` of the run's train filelist with Matcha's `compute_data_statistics` math. It writes them to `data/processed/matcha/stats/<subset>.json` and passes them as `data.data_statistics.*`.

**Checkpoints** (`<out>/checkpoints/`):
- `step=NNNNNNNN.ckpt` every `--ckpt-every` steps (default 5000). All are kept for the quality-vs-GPU-hours curve.
- `last.ckpt`.
- A final `step=` file at `--max-steps`.
- `on_exception.ckpt` when the run is stopped.

**Resume.**
- The same command resumes from the readable candidate with the largest `global_step` (`on_exception.ckpt`, `last.ckpt`, newest `step=`). It loads with `weights_only=False` (torch ≥ 2.6).
- A resume is refused (use a new `--out`) if any of these changed: config hash, filelist sha256, vocab sha256, seed, or init.
- `--max-steps` may grow, to extend a run.

**Stopping.**
- SIGTERM from the queue runner makes Lightning stop at the next batch end. `OnExceptionCheckpoint` writes `on_exception.ckpt`, and the command exits 143.
- DataLoader workers ignore SIGTERM, so they do not die first.
- The Trainer uses `LightningEnvironment`, so it installs no SLURM auto-requeue handlers.

**`run.json`.** It holds:
- run id, variant, subset, seed, `max_steps`, `ckpt_every`;
- config hash (paths, the step budget and worker counts excluded) and the overrides;
- deviations from the official recipe;
- manifest, filelist and vocab sha256; the statistics;
- init file and sha256;
- git commit (if the checkout has git), Matcha commit/version, MAS implementation, `envs/matcha/requirements.lock` sha256, torch/Lightning/GPU;
- one session per job: start/end time, start/end step, status, host, Slurm job id, queue lane;
- `gpu_hours` (the sum of the session wall times), `steps` and `status`.

## 3. Commands

### Export (CPU, a few minutes; a queue line inside a Slurm job, never on the login node)
Export computes the mel statistics over all of a subset's audio with a process pool, which is heavy work, and D-018 allows that only inside a job. Run it as a queue line:
```
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run export --variants A B C --subsets full 10h 2h --workers 16
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run export --variants B C --subsets usc --workers 16     # RQ4b: first line of the USC lane, once usc_pretrain.jsonl exists
```
- The first line is the first line of the smoke queue below.
- Output goes to `data/processed/matcha/filelists/<variant>/{full,10h,2h,usc,val}.txt` plus `export.json` (counts, hours, sha256, skipped ids, never text), and to `data/processed/matcha/stats/<subset>.json`.
- Any item that cannot be tokenised stops the export. Pass `--max-skip-frac 0.001` to allow and record a few.
- An existing filelist is never replaced with different content unless `--force` is given.
- A `train` line also exports missing files itself, inside its job.

### Smoke test (spec 9.2.1; one short job)
`queues/m4_smoke/gpu0.txt`:
```
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run export --variants A B C --subsets full 10h 2h --workers 16
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run smoke --variant B
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run smoke --variant A
```
`queues/m4_smoke/gpu1.txt`:
```
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run smoke --variant C
envs/matcha/.venv/bin/python -m recipes.vocoder_hifigan.run smoke
```
```bash
bash tools/cluster/submit.sh m4smoke queues/m4_smoke --time 02:00:00
```
- `smoke` trains 500 steps (`--steps`) on a fixed 30-minute subset (`--minutes`). The subset is a seeded random sample of `feruza_train_2h.jsonl` (seed 20261126). That manifest is sorted by id, so its first lines would be the lowest ids only.
- It validates on the whole val manifest (`--val-items 0`, as the real runs do) about 5 times, so that some epochs validate and others do not.
- It writes `experiments/smoke_m4_matcha_<V>/smoke.json` with:
  - a timing model of the whole fit (`common.StepTimer`), excluding 20 warm-up steps and the epochs that contain them:
    - `sec_per_step` (and `it_per_s`): the steady-state wall time per step inside an epoch. It includes data-loading waits and never includes the epoch's last, possibly partial, batch;
    - `epoch_overhead_s`: the extra time of an epoch without validation (20 workers start again every epoch, the first-batch wait, the last batch);
    - `val_overhead_s`: the extra time of an epoch with validation, including Matcha's `on_validation_end`, which starts a new val iterator, synthesises 2 items and writes TensorBoard images;
    - `compute_sec_per_step`: batch start to batch end only, for comparison;
  - peak VRAM of training, read before Lightning's teardown;
  - the loss per step;
  - the mel-identity check;
  - a memory probe (`longest_batch_probe`): one forward/backward on the 32 longest train items (about 20 s each), under the trainer's precision (fp16 autocast for `16-mixed`). It runs after `fit`. Lightning's teardown has moved the model and the optimizer state to the CPU by then, so the probe moves both back to the GPU first. It reports the device, peak VRAM and the GPU's total memory, to show that the worst full batch fits.

### Step budget per run (after the smoke test; reads only small JSON files)
```bash
$PY -m recipes.m4_matcha.run budget --smoke experiments/smoke_m4_matcha_{A,B,C}/smoke.json --hours 12 --subset full
$PY -m recipes.m4_matcha.run budget --smoke experiments/smoke_m4_matcha_{A,B,C}/smoke.json --hours 6  --subset 10h
$PY -m recipes.m4_matcha.run budget --smoke experiments/smoke_m4_matcha_{A,B,C}/smoke.json --hours 3  --subset 2h
$PY -m recipes.m4_matcha.run budget --smoke experiments/smoke_m4_matcha_{B,C}/smoke.json   --hours H  --subset usc   # after the USC export
```
- Each smoke gives the effective seconds per step of the target subset:
  `sec_per_step + (epoch_overhead_s + val_overhead_s × val_scale / val_every_epochs) / steps_per_epoch`.
  - `steps_per_epoch` is `ceil(train items / batch)`, with the item count from that subset's `export.json`. The DataLoader keeps the last partial batch.
  - `val_scale` is the ratio of validation batches between the real val set and the smoke's; it is 1 when the smoke used the whole val manifest.
  - `--val-every-epochs` (default 1, the official cadence) must match a `trainer.check_val_every_n_epoch` override, if one is used.
- `--max-steps` is `(hours × 3600 × 0.85 − startup_s) / effective sec_per_step`, rounded down to a multiple of 5000.
- Small subsets pay the per-epoch cost much more often. On `2h` an epoch is about 20 steps, so validation and the worker restarts can cost as much as the steps themselves; the formula charges for that.
- The slowest variant decides, so A, B and C of one contrast get the same `--max-steps` (PLAN §4). Call the results `S_FULL`, `S_10H` and `S_2H`. The output also shows `predicted_gpu_hours`.
- The paper trained 500k updates, so these budgets are far shorter. The quality-vs-steps curve comes from the kept checkpoints.

### RQ3 training (CONTRACTS 4.1 CLI; one command per queue line, resumable across jobs)
```
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset full --seed 1 --max-steps S_FULL --out experiments/m4_matcha_B_full_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset full --seed 1 --max-steps S_FULL --out experiments/m4_matcha_C_full_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant A --subset full --seed 1 --max-steps S_FULL --out experiments/m4_matcha_A_full_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset 10h  --seed 1 --max-steps S_10H  --out experiments/m4_matcha_B_10h_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset 10h  --seed 1 --max-steps S_10H  --out experiments/m4_matcha_C_10h_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset 2h   --seed 1 --max-steps S_2H   --out experiments/m4_matcha_B_2h_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset 2h   --seed 1 --max-steps S_2H   --out experiments/m4_matcha_C_2h_s1
```
- Repeat with `--seed 2` and `--seed 3`. The run ids (`m4_matcha_<V>_<subset>_s<seed>`) come from `$PY -m recipes.m4_matcha.run run-id --variant B --subset full --seed 1`.
- Split the lines over `gpu0.txt` / `gpu1.txt` so that each lane holds at most about 90 GPU-hours. A job lasts at most 3-23:00. Put the vocoder line from `recipes/vocoder_hifigan/README.md` into one lane.
- A line interrupted by the time limit has no done-marker. The next job runs it again, and it resumes.
- To check a line before submitting (login node; both are read-only):
  ```bash
  $PY -m recipes.m4_matcha.run train ... --dry-run           # compose the config and show the resume point
  $PY -m recipes.m4_matcha.run train ... --print-overrides   # only the Hydra overrides
  ```
  - Neither writes anything to the repo or computes statistics. They rebuild the filelists in memory (tokenisation only) and compare them with the exported files.
  - They need an existing export. If the subset is not exported yet, or its filelist or statistics are stale, they stop with a message, and the export queue line has to run inside a job first.

### RQ4b: USC pretraining, then FeruzaSpeech fine-tuning (D-016)
```
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run export --variants B C --subsets usc --workers 16
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset usc --seed 1 --max-steps S_USC --out experiments/m4_matcha_B_usc_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset 2h --seed 1 --max-steps S_2H --out experiments/m4_matcha_B_2h_s1_init-usc --init experiments/m4_matcha_B_usc_s1/checkpoints/step=<S_USC>.ckpt
```
- USC is pretrained single-speaker (`n_spks: 1`), as an "average voice". A multi-speaker model has extra speaker-embedding inputs and cannot be loaded into the single-speaker FeruzaSpeech model (research notes #14).
- `--init` copies all weights except the mel-statistics buffers; the new run keeps its own statistics. The optimizer starts fresh. `--init` is ignored when the run resumes.
- Point `--init` at the final `step=` file, not `last.ckpt`. Its sha256 is pinned in `run.json`, and a later extension of the USC run would change `last.ckpt`.
- The `_init-<tag>` suffix keeps the run apart from the from-scratch `m4_matcha_B_2h_s1`.

### Synthesis (CONTRACTS 4.1; 16 kHz output, D-004)
```bash
$PY -m recipes.m4_matcha.run synth \
  --ckpt experiments/m4_matcha_B_full_s1/checkpoints/step=00100000.ckpt \
  --vocoder experiments/voc_hifigan_ft/checkpoints/g_00100000 \
  --texts data/manifests/feruza_val.jsonl --out experiments/m4_matcha_B_full_s1/synth/val_step00100000 --sr 16000
```
- `--texts` accepts JSONL (`id`, `text_norm`), TSV (`id<TAB>text_norm`) or plain lines.
- Defaults are the Matcha CLI values for a custom checkpoint: `--steps 10` (ODE), `--temperature 0.667`, `--length-scale 1.0`, and the vocoder bias denoiser at strength `0.00025`. They are recorded in `<out>/synth.json`, together with the checkpoint, vocoder and texts sha256 and per-utterance duration and RTF.
- The variant is read from the checkpoint.
- Every utterance uses `torch.manual_seed(f(seed, id))`, so each file is reproducible.
- Audio is resampled 22050 → 16000 Hz with soxr VHQ and written as PCM16.
- Existing wavs are skipped. A directory with other settings is refused.
- An empty or non-finite output writes no file and is listed in `synth.json` `failures` (`{"id", "reason"}`, as the VITS recipe); `eval.score` counts it as CER 1.0 (PREREG 4). A rerun tries such ids again.
- This runs on a GPU inside a job; it uses CUDA when available.

## 4. Deviations from the official recipe (for the report)

| What | Official (Matcha 289ef51, LJSpeech) | Here | Why |
|---|---|---|---|
| Text frontend | espeak-ng IPA, `english_cleaners2`, 178 symbols | our tokens, `n_vocab = len(build_vocab(variant))`, PAD = blank 0 | the research question (RQ3) |
| Data, statistics | LJSpeech filelists, LJ mel mean/std | our filelists and statistics computed with the same math | per-dataset values |
| Audio loader | `torchaudio.load` | `soundfile.read(float32)` (same int16/32768 scaling) | torchaudio 2.11 needs TorchCodec + FFmpeg |
| Length | `max_epochs: -1` (paper: 500k updates on 2 GPUs) | `trainer.max_steps` from the GPU budget | equal-budget protocol (spec 9.1.4) |
| Checkpoints | every 100 epochs, top 10 by epoch | every K steps, all kept, files named by global_step, plus `on_exception.ckpt` | quality-vs-GPU-hours curve; resumable jobs |
| `test` | `True` (never reached upstream) | `false` | Matcha has no test dataloader |
| Seed | `seed: 1234`; `if cfg.get("seed")` skips 0 | `--seed N` (1, 2, 3), always applied | 3 seeds (PLAN) |
| GPUs | 2 GPUs in the paper; `data.batch_size: 32` per process | 1 GPU per run, batch 32 (global 32) | one GPU per lane. The batch size is the only knob (spec 9.1.5); report it. |
| Resume / load | `torch.load` default | `weights_only=False` for our own checkpoints | torch ≥ 2.6 default |
| Lightning environment | auto-detected SLURM (auto-requeue on SIGUSR1) | `LightningEnvironment()` | no requeue handlers inside our job |
| MAS | Cython extension | the same extension, or its exact numpy port as a fallback | gcc on the cluster is unknown |
| Synthesis | 22050 Hz PCM_24, the CLI's vocoders | our fine-tuned HiFi-GAN, 16 kHz PCM16 via soxr VHQ | D-004 |

Unchanged:
- model (encoder, decoder and CFM configs);
- optimizer: Adam, lr 1e-4, no scheduler;
- `precision: 16-mixed`, `gradient_clip_val: 5.0`;
- validation every epoch;
- `out_size: null`, `n_spks: 1`, `add_blank: True`;
- the TensorBoard logger.

## 5. Notes and known issues

- **Small subsets validate often.** Matcha validates every epoch. On `2h` that is about every 15–20 steps. Each validation runs the whole val set, synthesises 2 items and writes 6 TensorBoard images, so it costs time and grows the TensorBoard files. `budget --subset 2h` charges for this, so the 2h runs get fewer steps for the same GPU-hours. If that is too costly, give all runs of one subset the same `--override trainer.check_val_every_n_epoch=N`, and pass the same `--val-every-epochs N` to `budget`. It is recorded as a deviation. Validation also changes the RNG stream, like a different seed would.
- **Storage.** A Matcha checkpoint is about 220 MB with the optimizer state. At K = 5000 and 150k steps that is about 6.5 GB per run. `--ckpt-every 10000` halves it.
- **Lightning `ckpt_path=None`.** With `OnExceptionCheckpoint` present, Lightning turns `ckpt_path=None` into `"last"`. The recipe always passes an explicit checkpoint when a readable one exists, and a directory without checkpoint files starts from scratch. If every checkpoint file is unreadable (a torn write), Lightning would try the newest one and fail. In that case move the broken files out of `<out>/checkpoints/`.
- **Mid-epoch resume.** Resuming mid-epoch prints Lightning's "dataloader is not resumable" warning. The interrupted epoch restarts with a new shuffle, as upstream would.
