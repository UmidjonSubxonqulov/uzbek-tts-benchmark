# M6 F5-TTS v1 Base fine-tune recipe (RQ3-F5)

This is Track B, model M6, for the secondary hypothesis H3-F5 (PREREG §1). F5-TTS v1 Base is fine-tuned on FeruzaSpeech twice, with one seed each (PLAN §4: 15 A100-hours per run):

| Variant | `--variant` | Input string | Example (own sentence) |
|---|---|---|---|
| A | `A` | `text_norm`, unchanged | `o'g'il bola keldi.` |
| A+`·` | `Asyl` | the same characters with `·` (U+00B7) between the syllables inside each word | `o'·g'il bo·la kel·di.` |

Durations are fixed at inference to the same value for both variants (D-006).

The code is F5-TTS at tag 1.2.0, commit `e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac` (MIT; `LICENSE.F5-TTS`). Its `src/` is byte-identical to the PyPI `f5-tts==1.2.0` wheel. The weights are `SWivid/F5-TTS` `F5TTS_v1_Base/model_1250000.safetensors` (CC-BY-NC-4.0). The background facts are in `docs/research/f5_notes.md`.

**Licence of the outputs.** Every fine-tuned checkpoint and every synthesized wav derives from the CC-BY-NC-4.0 F5 weights (attribution SWivid/F5-TTS) and from FeruzaSpeech (terms of use: academic research, non-commercial; `docs/licenses/feruzaspeech_terms_2026-11-24.md`). As we read the terms, they are for non-commercial use only, and the model cards and the samples page must say so (PLAN §7). `common.DERIVED_LICENSE` records this in `run.json`, in each checkpoint's `uztts` dict and in `synth.json`.

Everything runs on the cluster from the repository root (`$ROOT`). Heavy work goes through `tools/cluster/submit.sh`.

```
PY=envs/f5/.venv/bin/python        # used in every command below
```

## 1. Environment and weights (login node, once)

```bash
bash envs/f5/setup_env.sh                       # add --no-tests to skip the CPU tests at the end
env -u HF_HUB_OFFLINE $PY -m recipes.m6_f5.run download
```

`setup_env.sh` does the following:
- creates `envs/f5/.venv` (Python 3.11);
- installs `torch==2.14.1+cu132` and `torchaudio==2.11.1+cu132` together with `envs/f5/requirements.in`, in one `uv` call. The call is constrained by `envs/f5/requirements.lock`, which is a `uv pip compile` for linux / py3.11 / cu132 with 93 pins;
- fetches the F5 source tarball at the pinned commit into `envs/f5/src/F5-TTS`. It checks all 97 files against `recipes/m6_f5/f5tts_e37d184.sha256` and allows no extra file;
- installs `vocos==0.1.0` and `encodec==0.1.1` with `--no-deps --require-hashes`;
- puts `<checkout>/src` and the repo root on `sys.path` with a `.pth` file;
- writes `envs/f5/check_env.json`, `envs/f5/f5_source.json` and `envs/f5/requirements.freeze.txt`. The freeze is compared with the lock;
- runs `tests/test_recipes_f5.py` and `tests/test_recipes_f5_integration.py` on CPU. The integration test trains, stops, resumes, synthesises and smoke-tests the real F5 code with a tiny DiT in about 15 s.

These packages are deliberately not installed:
- `torchcodec`: `torchaudio.load` / `save` would need it plus FFmpeg, which the cluster lacks. Audio is read with soundfile instead;
- `gradio`, `bitsandbytes`, `transformers`, `pydub`, `matplotlib`, `cached_path` and `hydra-core`: only F5's apps and CLIs use them;
- `wandb`: `f5_tts.model.trainer` imports it at module level, so `compat.py` registers a stub that has a real `ModuleSpec`. Without the spec, accelerate's `is_wandb_available()` crashes.

`download` fetches the weights at pinned revisions. It refuses to run on Windows, so the weights never reach the laptop. It checks size and sha256 and writes `models/f5/download.json`:

| File | Source | sha256 |
|---|---|---|
| `models/f5/F5TTS_v1_Base/model_1250000.safetensors` (EMA weights only, 1.35 GB) | `SWivid/F5-TTS` @ `84e5a410…` | `670900fd…6a38` |
| `models/f5/F5TTS_v1_Base/vocab.txt` (2545 tokens, CRLF) | same | `2a05f992…fa3c` |
| `models/f5/vocos-mel-24khz/pytorch_model.bin` | `charactr/vocos-mel-24khz` @ `0feb3fdd…` (MIT) | `97ec976a…1b2a` |
| `models/f5/vocos-mel-24khz/config.yaml` | same | `da903392…b0fc` |

Optional check after the download, which takes a few GB of CPU memory for about 10 s: `$PY -m recipes.m6_f5.run check-env --load-weights`. The smoke job loads the weights anyway.

`envs/f5/src/` is in `.gitignore` (added at integration), because the checkout contains upstream example audio.

## 2. How the pieces fit

### Text (`text.py`)
- **A** is `text_norm` exactly as written (CONTRACTS §1): lowercase Latin, ASCII `'` for o'/g' and tutuq, punctuation kept, and the in-word hyphen kept.
- **A+`·`** inserts `·` between the consecutive syllables of each word, using `frontend.syllables.analyze`:
  - the hyphen splits words, so `ota-ona` becomes `o·ta-o·na`;
  - a word without a vowel becomes one "syllable" per letter (`kg` becomes `k·g`), as variant C does;
  - removing every `·` gives A back, character for character, and the builder asserts this.
- The golden cases in `tests/test_recipes_f5.py` cover tutuq (`san'·at`, `mas'·u·li·yat`), o'/g', digraphs, word-final and word-internal `ng`, hyphens and every punctuation mark.
- F5 sees each string as a **list of single characters**. F5's `convert_char_to_pinyin` is bypassed in training and inference for both variants, because it inserts a space after `·` (`kel· di`). A side effect: its `custom_trans` step, which maps `;` to `,` (and curly quotes to ASCII; `text_norm` has none), is skipped too, so `;` stays its own token (pretrained id 27) in both variants.
- Every character must be in the vocab. Upstream would silently map an unknown character to the space id.

### Vocabulary (`prepare.py`)
- One `data/processed/f5/vocab.txt` is shared by both variants, with byte-identical copies in `<variant>/vocab.txt`.
- It is the pretrained vocab extended by every character of either variant that it lacks. The candidates are the fixed inventory `text.F5_INVENTORY`: 36 text_norm characters plus `·`.
- With the real vocab **nothing is added**: ` ` = 0, `'` = 7, `-` = 13, `·` = 1431, `—` = 1838, and a–z are all present. So the checkpoint loads strictly for both variants, and the file equals upstream's LF copy `infer/examples/vocab.txt` (sha256 `4e173934…`). `export.json` records `equals_upstream_lf_vocab`.
- If a character ever had to be added, the new embedding rows would be drawn as upstream's `expand_model_embeddings` draws them (seed 666), identically for both variants.

### Data (`run.py prepare`)
`prepare` builds both variants from `feruza_{train,val}.jsonl` (`audio_24k`) in one pass. Its outputs:
- `data/processed/f5/<variant>/<split>/{raw.arrow, duration.json}`. The arrow file is written with `datasets` `ArrowWriter` (deterministic), and the rows are `{audio_path (repo-relative), text: list of characters, duration}`;
- `export.json`, which holds counts, hashes and skipped ids, never text;
- `reference.json`.

Rules:
- A record that cannot be built in **either** variant is skipped in **both**. So the items, `duration.json` and the frame batches are identical for A and A+`·`; this is checked.
- Durations come from the wav header.
- Existing files are never replaced by different content without `--force`.
- Both queue lanes may start with `prepare`: a `flock` serialises them.

### Reference clip (D-F5-6, `prepare.REF_RULE`)
F5 always conditions on a reference clip and its text. The clip is chosen once, from train, without looking at any model output:
- 4–8 s;
- one sentence ending in `.`;
- ASR CER 0, clipping 0, SNR ≥ 30 dB, not re-segmented, no flags;
- speaking rate (mel frames per byte of the F5 reference string) closest to the train median, so the duration rule reproduces the speaker's typical rate. Ties go to the smallest id.

`reference.json` holds the id, the audio sha256 and the rule, but no text; record the id in DECISIONS. The same clip is used for both variants, and its text is rendered per variant.

### Training (`train.py`; the module docstring lists every change)
The per-update computation is upstream `Trainer.train` (frame batches, one process). The changes:
- `torch.autocast(bf16)` replaces accelerate;
- the LR schedule is planned from `--max-steps`;
- DataLoader workers are spawned and persistent: at most 8 for training and 2 for validation (D-023). One loader serves the whole run, and a resumed epoch skips its finished batches inside the batch sampler;
- the epoch order is upstream's: `randperm(seed 666 + epoch)`;
- the run is seeded with `seed_everything(--seed)`;
- reading uses soundfile, and there is no wandb, TensorBoard or `log_samples`.

**Checkpoints** (`<out>/checkpoints/`):
- `model_last.pt`: the full state with upstream keys, plus `epoch`, the scaler state and `uztts` (run id, variant, vocab sha256, config hash). It is written every `--last-every` updates (default 2000), at the end and on SIGTERM.
- `step=NNNNNNNN.pt`: online + EMA weights, without the optimizer state, about 2.7 GB. It is written every `--ckpt-every` updates and at the end. All are kept for the quality-vs-GPU-hours curve.
- Writes are atomic.

**Resume.** The same command resumes from `model_last.pt` with upstream's `divmod(update, batches_per_epoch)` arithmetic. The integration test checks that an interrupted and resumed run sees the same batches and LRs as an uninterrupted one. The RNG state is not saved, as upstream.

A resume is refused (use a new `--out`) if any of these changed:
- `--max-steps` (the schedule is fixed at the first start; research notes #8);
- the config hash (paths, workers and intervals excluded);
- the `raw.arrow` / `duration.json`, vocab or pretrained sha256;
- the variant or the seed.

**Stopping.** On SIGTERM, `model_last.pt` is written at the next update boundary and the command exits 143. The workers ignore TERM. If something dies while stopping, the progress is still kept.

**Non-finite guard.** With bf16 there is no GradScaler, so upstream would apply a NaN/Inf gradient and every later snapshot would be NaN. Here an update whose loss or gradient norm is not finite is skipped: no optimizer, scheduler or EMA step, and the batch still counts as consumed, so the batch order and the resume arithmetic stay upstream's. With fp16 a step the scaler skipped is handled the same way. After 50 skipped updates in a row (`max_consecutive_skips`), `model_last.pt` (the last finite state) is written and the run stops with exit 1. Skips are counted in `metrics.jsonl` (`skipped_updates`) and in each `run.json` session.

**`run.json`.** It holds the run id, variant, seed and schedule, the config and its hash, and the deviations. It also holds the hashes of the data, the vocab and the pretrained file, and `init_info` (pretrained EMA step 1,250,000, EMA decay 0.9999 from the start). It records the F5 commit, git, the env lock sha256, the torch/GPU versions, the sessions and `gpu_hours`.

### Validation loss (D-F5-8, `run.py valloss`)
F5 has no validation loop, but PREREG §4 breaks selection ties by "lower val loss". `valloss` therefore computes a **deterministic** val loss for every snapshot over the whole `feruza_val` and writes it to `<out>/val_loss.json`:
- eval mode and fixed sorted batches;
- noise, time and span fixed per batch;
- no CFG drops;
- the global RNG states are restored afterwards.

### Synthesis (`run.py synth`; D-004, D-006)
- `CFM.sample` is called directly, once per sentence (no chunking).
- The text is `[list(ref_string + gen_string)]`, with the reference string ending as F5 1.2.0 builds it (`text.upstream_ref_text`: `". "` + `" "`).
- **Duration:** `text.fixed_total_frames` is F5's own default byte rule computed on the **A** strings, and the same integer is used for both variants. The rule is `ref_frames + int(ref_frames / bytes(refA) * bytes(genA) / speed)`, with speed × 0.3 below 10 bytes. Under upstream's rule each variant would use its own strings: `·` is 2 bytes in both the reference and the sentence, so the effect largely cancels, but not fully. The A+`·` length would change per sentence, by about −6 % to +14 % on our example sentences, depending on the sentence's syllable density relative to the reference. The A-string rule removes that confound.
- A sentence whose string cannot be built in **either** variant gets no duration (`text_errors`), so both variants record the same failure (CER 1.0 for both, never a one-sided penalty). `run.py durations` exits 1 when there are text errors, unless `--allow-text-errors` is given; the file is written either way.
- Each run writes `<out>/durations.json` (ids and frames, no text) and records its sha256 in `synth.json`. `--durations FILE` uses the frames of a file computed once (see §3). It refuses any mismatch with the A rule, and a file that gives a duration to a sentence failing in a variant.
- A total over 30 s is not generated and is recorded as `too_long`. A duration that `CFM.sample` would clamp is refused, never changed.
- Defaults (upstream `utils_infer`): 32 NFE, CFG 2.0, sway −1.0, Euler, reference RMS raised to 0.1 and the output scaled back, and fp16 weights on the A100 (`--dtype auto`).
- The per-utterance seed is `sha256(f"{seed}:{id}")`, the same rule as Matcha.
- **Weights:** `--weights online|ema` is **required** for `synth` and `valloss`, because the choice is decision D-F5-4 (§6). Upstream inference uses the EMA weights (`load_model(..., use_ema=True)`).
- Output is 24 kHz Vocos → soxr VHQ → 16 kHz PCM16.
- Empty or non-finite audio is not written and is listed in `synth.json` `failures` (CER 1.0 at evaluation).
- **Resumable output directory.** `synth.json` holds the checkpoint, vocoder and durations sha256 and the parameters. It is written with `status: running` before the first wav and rewritten after every wav, and gets `status: completed` at the end. A rerun with the same settings skips the existing wavs. A directory with other settings is refused, and so is a directory with wavs but no `synth.json`. `--overwrite` deletes the items' wavs first, so no stale wav survives an interrupted overwrite.

## 3. Commands

### Smoke (one short job; `queues/m6_smoke/`)
`gpu0.txt`:
```
envs/f5/.venv/bin/python -m recipes.m6_f5.run prepare
envs/f5/.venv/bin/python -m recipes.m6_f5.run smoke --variant A
```
`gpu1.txt`:
```
envs/f5/.venv/bin/python -m recipes.m6_f5.run prepare
envs/f5/.venv/bin/python -m recipes.m6_f5.run smoke --variant Asyl
```
```bash
bash tools/cluster/submit.sh m6smoke queues/m6_smoke --time 0-01:30:00
```

`smoke` trains 500 updates on the fixed 30-minute subset. The subset is the same seeded sample as Matcha's (`recipes.m4_matcha.export.smoke_records`, seed 20261126). It writes `experiments/smoke_m6_f5_<V>/smoke.json` with:
- the `FrameStepTimer` model (`common.py`): the `StepTimer` fields (`sec_per_step` includes data waits, plus `epoch_overhead_s`), and the frame-normalised `sec_per_frame` and `compute_sec_per_frame` over the same batches, with `mean_padded_frames_timed`. With frame batching the item count is not the batch size: StepTimer's `compute_sec_per_step` is timed only on the batches with the most items, i.e. the 64 shortest clips, so it is not the step time of a typical batch;
- `padded_frames_per_batch_full`: the mean padded size (items × longest item) of the full export's frame batches, to which `budget` scales `sec_per_frame`. The subset packs into ~5 batches per epoch, whose padding and partial last batch differ from the full set's ~370;
- `loader_probe`: the steady-state rate at which the same number of spawned workers supply **full-set** batches. A subset epoch of ~5 batches sits entirely in the 2 × 8 prefetch slots, so the subset alone cannot show a steady-state data bottleneck;
- `startup_s`: the time from `train()` start to the first batch, i.e. the data, hashes, model and checkpoint load and the worker spawn. It is paid once per training session;
- the save times of one snapshot and one `model_last.pt`;
- `steps_per_epoch_full`, from the full export with the sampler's packing;
- the peak VRAM, and a memory probe of the worst full-data frame batch (items × longest item);
- `lane_memory` (D-023): VmData and VmRSS summed over this process and all its children (the spawned workers), sampled at every log row of training while the workers are alive and during the loader probe, with the 25 GiB lane limit. `memory` also keeps the main process's VmPeak/VmHWM and the node's `Committed_AS`;
- two val sentences synthesised end-to-end (`synth_probe`, which needs `reference.json` and Vocos).

The smoke checkpoints (~8 GB) are deleted afterwards; `--keep-checkpoints` keeps them.

**Data bottleneck check.** Two comparisons, both printed by `budget`:
- inside the subset, `sec_per_frame` clearly above `compute_sec_per_frame` means the GPU waited for data;
- for the full set, `loader_probe.sec_per_batch` above the frame-scaled step time means the 8 workers cannot keep up. `budget` then charges the loader's rate and adds a `DATA-BOUND` note.

Workers are already at the D-023 maximum of 8, so report a data-bound result rather than raising them.

### Step budget (login node; reads two small JSON files)
```bash
$PY -m recipes.m6_f5.run budget --smoke experiments/smoke_m6_f5_{A,Asyl}/smoke.json --hours 15 --ckpt-every 5000 --last-every 2000
```
- The step time is `max(sec_per_frame × padded_frames_per_batch_full, loader_probe.sec_per_batch)`. To first order the DiT's cost is linear in the padded frames, because its linear layers dominate attention at F5's clip lengths. An older smoke.json without frame fields falls back to the subset's `sec_per_step`, with a note.
- The effective seconds per update are `step time + epoch_overhead_s / steps_per_epoch_full + save_snapshot_s / ckpt_every + save_last_s / last_every`.
- `budget` also prints each smoke's `lane_vmdata_gib` next to the 25 GiB lane limit (D-023), with a note when it is exceeded.
- `--max-steps` is `(15 h × 3600 × 0.85 − startup) / effective`, rounded down to a multiple of 5000.
- The slowest variant decides, so A and A+`·` get the same `S_F5`. Record it in DECISIONS (D-F5-7) before the first run.
- The research notes' prior estimate is about 90k updates; the smoke replaces it.

### Fixed durations and reference (login node, before any synthesis)
These commands read one wav and a manifest; no model is involved.
```bash
mkdir -p experiments/m6_f5_durations
$PY -m recipes.m6_f5.run durations --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --out experiments/m6_f5_durations/val50.json
$PY -m recipes.m6_f5.run durations --texts data/manifests/feruza_test.jsonl --out experiments/m6_f5_durations/feruza_test.json
$PY -m recipes.m6_f5.run durations --texts <frozen TTS-Eval jsonl> --out experiments/m6_f5_durations/tts_eval.json
```
Record the reference id (`data/processed/f5/reference.json`) and the `sha256` of each durations file in DECISIONS (D-F5-5, D-F5-6). Each command exits 1 if a sentence cannot be built in one of the variants; look at its `text_errors` ids, then rerun with `--allow-text-errors` to accept that both variants fail them alike.

### Training (one lane per variant; resumable across jobs; `queues/<tag>/gpu0.txt` / `gpu1.txt`)
**Before submitting:** record D-F5-4 in DECISIONS. The lines below use `--weights online`, the recipe's proposal (§6). If EMA is chosen instead, replace it in every `valloss` and `synth` line, the same for both variants.

`gpu0.txt`:
```
envs/f5/.venv/bin/python -m recipes.m6_f5.run prepare
envs/f5/.venv/bin/python -m recipes.m6_f5.run train --variant A --seed 1 --max-steps S_F5 --ckpt-every 5000 --out experiments/m6_f5_A_s1
envs/f5/.venv/bin/python -m recipes.m6_f5.run valloss --out experiments/m6_f5_A_s1 --weights online
for c in experiments/m6_f5_A_s1/checkpoints/step=*.pt; do envs/f5/.venv/bin/python -m recipes.m6_f5.run synth --ckpt "$c" --weights online --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --durations experiments/m6_f5_durations/val50.json --out "experiments/m6_f5_A_s1/synth/val50_$(basename "$c" .pt)" --sr 16000 || exit 1; done
```
`gpu1.txt`: the same four lines with `A` replaced by `Asyl`.
```bash
bash tools/cluster/submit.sh m6train queues/m6_train --time 1-06:00:00
```
- Check a line first on the login node; this is read-only: `$PY -m recipes.m6_f5.run train --variant A --seed 1 --max-steps S_F5 --out experiments/m6_f5_A_s1 --dry-run`. It prints the items, batches per epoch, warmup, epochs and resume point.
- Selection (PREREG §4) scores the `val50_step=*` directories with the LARGE char ASR (eval module). Ties go to the lower `val_loss.json` value, then to the later step.
- The F5 lines can also be appended to a Matcha training queue. Each lane must stay at most about 90 GPU-hours per job.

### Test synthesis of the selected checkpoint
```
envs/f5/.venv/bin/python -m recipes.m6_f5.run synth --ckpt experiments/m6_f5_A_s1/checkpoints/step=<BEST>.pt --weights online --texts data/manifests/feruza_test.jsonl --durations experiments/m6_f5_durations/feruza_test.json --out experiments/m6_f5_A_s1/synth/test_step<BEST> --sr 16000
envs/f5/.venv/bin/python -m recipes.m6_f5.run synth --ckpt experiments/m6_f5_A_s1/checkpoints/step=<BEST>.pt --weights online --texts <TTS-Eval jsonl> --durations experiments/m6_f5_durations/tts_eval.json --out experiments/m6_f5_A_s1/synth/ttseval_step<BEST> --sr 16000
```
The same commands apply to `m6_f5_Asyl_s1`. The variant is read from the checkpoint. `--weights` must be the D-F5-4 choice that the selection used.

## 4. Hyper-parameters (identical for A and A+`·`; D-F5-7)

| Setting | Value | Upstream source |
|---|---|---|
| Architecture / mel | `F5TTS_v1_Base.yaml` (DiT dim 1024, depth 22, heads 16, ff_mult 2, text_dim 512, conv_layers 4; 24 kHz, 100 mels, hop 256, vocos mel) | config (must match the checkpoint) |
| Optimizer | AdamW(lr, `fused=True`), torch defaults (weight_decay 0.01) | `Trainer.__init__` |
| Learning rate | 1e-5 | `finetune_cli` / `finetune_gradio` fine-tune default |
| Batch | 38400 frames (409.6 s of audio), `max_samples` 64, frame batching | `F5TTS_v1_Base.yaml` per-GPU batch; Gradio's auto setting gives ~38k on an 80 GB GPU |
| Warmup | `max(100, int(0.05 × n_train))` updates | `finetune_gradio.calculate_train` |
| Schedule | linear warmup from 1e-8, then linear decay to 1e-8 at `--max-steps` | `Trainer.train`, total = step budget |
| Gradient clip | 1.0 | config / CLI |
| EMA | ema_pytorch defaults (beta 0.9999, update_every 10); the pretrained EMA counter 1.25M is loaded, so decay = 0.9999 from the start | `Trainer` + HF checkpoint |
| Precision | bf16 autocast, fp32 master weights | upstream Gradio default fp16 (deviation) |
| Batch order | `DynamicBatchSampler(random_seed=666)` | upstream `resumable_with_seed=666` |
| Seed | `--seed 1` (`seed_everything`) | upstream does not seed training |
| Workers | 8 spawned, persistent (≤ 8; not in the config hash) | upstream 16 forked (D-023) |
| Checkpoints | snapshot every 5000, `model_last.pt` every 2000 | upstream 50000 / 5000 |

## 5. Deviations from upstream (for the report)

| What | Upstream F5-TTS 1.2.0 | Here | Why |
|---|---|---|---|
| Text frontend | `convert_char_to_pinyin` (jieba + pinyin) | our strings as character lists | it inserts a space after `·` in A+`·` (notes #1) |
| `;` | `custom_trans` maps `;` to `,` before tokenizing (training data prep and inference) | `;` kept as its own token (pretrained id 27), both variants | side effect of bypassing the pinyin step; the same for A and A+`·` |
| Data prep | `prepare_csv_wavs.py` | `recipes.m6_f5.prepare` (same `ArrowWriter` format) | same reason; repo-relative paths |
| Audio loading | `torchaudio.load` | `soundfile.read(float32)`, same scaling | TorchCodec + FFmpeg are missing |
| Trainer | accelerate, `epochs`, 16 forked workers | one process, `torch.autocast`, `--max-steps`, ≤ 8 spawned persistent workers | step budget; D-023 strict overcommit |
| Precision | fp16 (Gradio default) | bf16 | A100, no loss scaling |
| Warmup / total | CLI: 20000 / epochs × batches | `max(100, 5 %)` / `--max-steps` | fine-tune auto setting; step budget |
| Checkpoints | `model_{N}.pt` full state every 50k | weights snapshots every K + full `model_last.pt` | curve over steps; disk (5.4 GB per full file) |
| Stop | none | SIGTERM → `model_last.pt`, exit 143 | queue runner (CONTRACTS §5) |
| Non-finite update | applied (bf16 has no GradScaler) | skipped (no optimizer / scheduler / EMA step); 50 in a row stop the run | an unattended fixed-budget run must not train on NaN weights |
| Logging | wandb / TensorBoard, `log_samples` | `metrics.jsonl` | no network logging; no `torchaudio.save` |
| Seeding | none (only the batch order) | `seed_everything(--seed)` | explicit seeds (CONTRACTS §0) |
| Inference text | `ref + gen` through pinyin | the same join, no pinyin | as for training |
| Inference duration | byte rule per variant, chunked ≤ ~30 s | the A-string byte rule for both variants, one call, ≤ 30 s | D-006 |
| Reference | user clip, pydub clipping / silence edits | one fixed train clip as stored (100 ms margins) | fixed protocol |
| Inference weights | EMA (`use_ema=True`) | `--weights` required; proposal online (D-F5-4) | the EMA is still mostly the pretrained ZH/EN model (§6) |
| Output | 24 kHz | 16 kHz PCM16 via soxr VHQ | D-004 |

## 6. Decisions to record in DECISIONS before the first F5 run

| Id | What the recipe does by default | To record |
|---|---|---|
| D-F5-1 | F5 1.2.0 `e37d184`, py3.11, `requirements.lock`, vocos/encodec `--no-deps`; no torchcodec, gradio or bitsandbytes; wandb stubbed | the versions |
| D-F5-2 | A = `text_norm` as is (hyphen kept; the task statement), A+`·` from `analyze`; pinyin conversion bypassed, so `;` stays its own token (upstream maps it to `,`) | confirm. The research notes suggested hyphen → space like Matcha A; here the hyphen is kept in both variants |
| D-F5-3 | pretrained vocab unchanged (nothing to add); `·` reuses pretrained id 1431, a row the A model never sees | confirm |
| D-F5-4 | every snapshot keeps online and EMA weights; `synth` and `valloss` have **no default** (`--weights` required); the §3 lines pass `--weights online` | choose online or EMA for selection and evaluation, the same for both variants. Proposal: **online**. ema_pytorch defaults (beta 0.9999, update_every 10) and the loaded EMA counter of 1.25M put the decay at its 0.9999 cap from update 0. The pretrained ZH/EN share of the EMA after S updates is therefore 0.9999^(S/10): 0.61 at 50k and about 0.41 at 90k. F5's train README also warns that `use_ema` can hurt early fine-tuned checkpoints. Upstream inference uses EMA, so online is a deviation to state |
| D-F5-5 | A-string byte rule, the same frames for both variants; a sentence failing in either variant fails in both | sha256 of `experiments/m6_f5_durations/*.json` |
| D-F5-6 | `prepare.REF_RULE` | the reference id from `reference.json` |
| D-F5-7 | §4 | `S_F5` from `budget`, `--ckpt-every 5000`, `--last-every 2000`, and the checkpoint disk deviation of §7 (~100 GB for the two runs against PLAN §6's ~40 GB for all checkpoints) |
| D-F5-8 | `valloss` (deterministic) | that ties use it, then the later step |
| D-F5-9 | 32 NFE, CFG 2.0, sway −1.0, Euler, fp16, target RMS 0.1, `seed=f(1234, id)` | confirm |

H3-F5 has one seed per variant (PLAN), so the seed level of the PREREG §5.2 bootstrap is empty and only sentences are resampled. This is a stated limitation, not a change.

## 7. Memory and disk (D-023)

- **One lane** (an estimate; the smoke measures it in `smoke.json` `lane_memory`, and every training log row records `lane_vmdata_gib` in `metrics.jsonl`):
  - main process ~6–8 GB VmData (CUDA context, the model, its EMA copy on the GPU);
  - 8 spawned workers × ~0.5–1 GB;
  - in total about 10–16 GB, which is within the 25 GB lane budget. Training logs a warning if the lane's peak exceeds it.
- **No forks.** The pretrained and resume files are loaded straight onto the GPU (`map_location` / safetensors `device`), so there is no 5.4 GB CPU copy.
- **Disk per run:**
  - snapshots are 2.7 GB × (S / 5000), e.g. ~49 GB at 90k updates. Each holds the online and the EMA weights in fp32, so that D-F5-4 and an exploratory EMA comparison stay possible;
  - plus `model_last.pt` (5.4 GB);
  - val50 audio is small.
- **Against PLAN §6.** The two F5 runs need about 2 × (18 × 2.7 + 5.4) ≈ 108 GB at 90k updates, while PLAN §6 budgets ~40 GB for all checkpoints (best + last). This is a deviation to record with `S_F5` (D-F5-7); check the project's free disk before submitting (~1.5 TB was free at the time of the review). Once D-F5-4 is fixed, the unused weight set could be dropped from the snapshots, which would halve them.

## 8. Notes and known issues

- **Extending a finished run** would train at LR ≈ 1e-13, because the schedule is fixed by `--max-steps`. The recipe refuses it; an extension is a new run and a deviation.
- **Resumed runs are not bit-identical** to uninterrupted ones (no RNG state is saved, as upstream); the batch order and the LR sequence are identical.
- **Noisy logs.** `DynamicBatchSampler` prints two tqdm bars per process start.
- **Hash time.** Every training session hashes the 1.35 GB pretrained file (~5 s).
- **Upstream version check.** `modules.RMSNorm` checks `float(torch.__version__[:3]) >= 2.4`, which is false for torch 2.14. That code path is unused by F5TTS_v1_Base (`qk_norm: null`).
- **Not yet run on Linux.** The SIGTERM test (`test_sigterm_writes_model_last_and_exits_143`) runs only on Linux, so the first time it runs is on the cluster in `setup_env.sh`.
- **The A100 paths are unmeasured.** These are the bf16 autocast on CUDA, fused AdamW on CUDA, pinned memory and the VRAM of the 38400-frame batches. The smoke is their first real run.
