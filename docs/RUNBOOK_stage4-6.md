# RUNBOOK: stages 4–6 on the cluster (eval toolkit, RQ2 VITS/MMS, RQ3-F5, RQ4b)

This is the ordered list of cluster steps for the operator, written at integration (2026-11-27). It covers the three new modules (`eval/`, `recipes/m3m5_vits/`, `recipes/m6_f5/`) and the RQ4b part of `recipes/m4_matcha/`. Each module README has the details behind each step; this file gives the order, the queue files and the gates.

Everything runs from the repository root (`$ROOT`). The rules do not change:
- **One job of ours at a time, never PENDING.** Submit only with `tools/cluster/submit.sh` (CONTRACTS §5, PLAN §2).
- **Login node: one process at a time** (D-018), with a log. Start the next login-node step only after the previous one has ended.
- **Queue files are append-only** once a queue has run, because done-markers are per line number. Never insert lines into `queues/train1`.
- **Never run downloads as queue lines.** Jobs run with `HF_HUB_OFFLINE=1`.

Placeholders in this file are bare upper-case words, so a line that still contains one fails at argument parsing instead of running with a wrong value. Replace every one before submitting:

| Placeholder | Meaning | From |
|---|---|---|
| `S_M3`, `S_M5` | VITS max steps, M3 scratch (55 A100-h) and M5 fine-tune (8 A100-h) | step 3.1 |
| `S_F5` | F5 max steps, the same for A and A+`·` (15 A100-h) | step 3.1 |
| `H_USC`, `S_USC` | USC pretraining A100-hours per variant, and its max steps | step 3.1 (`H_USC` is a decision, §3.2) |
| `S_USC_08D` | `S_USC` written with 8 digits (`45000` → `00045000`), the final checkpoint `step=S_USC_08D.ckpt` | step 3.1 |
| `TTS_EVAL` | the frozen Uzbek TTS-Eval JSONL (`id`, `text_norm`) | PREREG §3 freeze |

## 0. State at the start, and the job order

- **Running:** training job 1 (`queues/train1`, D-025): 21 Matcha RQ3 runs plus the HiFi-GAN vocoder (`experiments/voc_hifigan_ft`, 200 000 steps, so `g_00200000`).
- **Job order:**

| # | Job (tag) | Queue | Content | `--time` | Needs |
|---|---|---|---|---|---|
| 1 | `train1` | `queues/train1` | running now | – | – |
| 2 | `stage4smoke` | `queues/stage4_smoke` | VITS/MMS and F5 smokes, judge smoke | `0-04:00:00` | §1 done; train1 ended |
| 3 | `select1` | `queues/select1` | PREREG 4 selection of the 21 train1 Matcha runs | `0-03:00:00` | job 2 read; DECISIONS gate §2.3 |
| 4 | `train2` | `queues/train2` | RQ2 (M3, M5), RQ3-F5 (A, A+`·`), RQ4b (USC pretraining + 12 fine-tunes) | `3-23:00:00` | §3 done (budgets, DECISIONS) |
| 5 | `select2` | `queues/select2` | selection of the train2 runs | `0-04:00:00` | train2 ended |
| 6 | `eval1` | `queues/eval1` | evaluation synthesis and scoring of every system | `0-12:00:00` | TTS-Eval frozen; DECISIONS gate §6.1 |

Job 3 is short and needs no budget, so it can run while you compute the budgets and write the DECISIONS entries for job 4 (§3).

If `bash tools/cluster/status.sh train1` shows train1 lines that did not finish, resubmit `queues/train1` unchanged (`bash tools/cluster/submit.sh train1 queues/train1`) before job 3. Done lines are skipped and interrupted ones resume. Selection refuses a run whose `run.json` status is not `completed`.

### Commit budget (D-023, strict overcommit)

The node runs with `vm.overcommit_memory=2`. There is about 85 GB of commit headroom above the other users' share, and it is shared by both lanes. The working limit is **≤ 25 GB per lane and ≤ 50 GB for both lanes together** (D-023). Every forked process re-commits its parent's writable memory, so all new code uses spawned, persistent DataLoader workers (at most 8 train and 2 val) and no process pool above 8 spawn workers. The two lanes below never pair two lines whose sum is over about 32 GB.

| Line type | Processes | Expected commit (lane) | Measured by |
|---|---|---|---|
| Matcha train / smoke | main + 8 spawned workers | ~9–13 GB | job 3232/3233 |
| Matcha export (`--workers 8`) | main + 8 spawned pool workers | a few GB | m4_smoke2 |
| VITS train / smoke (batch 64) | main + 4 train + 2 val spawned workers | ~10–12 GB | smoke `memory`; watch `/dev/shm` (≈200 MB per batch, 2 per worker) |
| F5 train / smoke | main + 8 train spawned workers (+2 val in `valloss`) | ~10–16 GB | smoke.json `lane_memory.peak_vmdata_gib` (limit 25 GiB) |
| eval scoring / selection score | one process, judges loaded one after another, no workers | ~1 GB + the model being loaded (peak ~5 GB for GigaAM) | – |
| Matcha / VITS / F5 synthesis | one process, no workers | ~3–8 GB | – |

Check `grep -E 'CommitLimit|Committed_AS' /proc/meminfo` on the node before each submit and during the first hour of each job, as D-023 asks. If `<gpu-node>` is both the login node and the GPU node, login-node work counts against the same CommitLimit: keep it to the one D-018 process and avoid heavy login-node work while a job runs.

## 1. Login node: environments, weights, checks (stage 4; one process at a time)

Sync the code first (code only; no data, weights or `.env`). The integration changed these files outside the three new modules, and they are safe to sync while train1 runs, because the training path and every resume key are unchanged:
- `recipes/m4_matcha/synth.py` now has a failure channel: empty or non-finite audio writes no wav and is listed in `synth.json` `failures`.
- `recipes/m4_matcha/common.py` and `run.py`: `run budget` also accepts VITS and F5 smoke.json files (same numbers as their own `budget`), and gains `--last-every`.
- `eval/select.py`:
  - declared synthesis failures;
  - F5 `synth.json` status;
  - `pick --out`, `chosen --selection`.
- `tests/test_integration.py`, `tests/test_recipes_integration.py`, `tests/test_eval_select.py`, `tests/test_recipes_matcha.py`, `tests/test_integration_stage4.py`, `.gitignore` (`envs/f5/src/`).

Run each step in the background with a log, and start the next only after it has ended:

```bash
nohup bash envs/eval/setup_env.sh > logs/setup_eval.log 2>&1 &      # 1.1 py3.12, torch cu132, transformers 5.21.0, hydra/omegaconf/sentencepiece; check-env; CPU tests
nohup bash envs/vits/setup_env.sh > logs/setup_vits.log 2>&1 &      # 1.2 uv-managed py3.11, transformers 4.46.3, MAS build/fallback; check-env; CPU tests
nohup bash envs/f5/setup_env.sh > logs/setup_f5.log 2>&1 &          # 1.3 py3.11, F5 1.2.0 source (97 files sha256-checked); CPU tests
nohup env -u HF_HUB_OFFLINE envs/eval/.venv/bin/python -m eval.download --what gigaam navai core_char > logs/eval_download.log 2>&1 &   # 1.4 ~6.7 GB; core_char needs UZTTS_ASR_ROOT (see 1.4-1.6 below)
nohup env -u HF_HUB_OFFLINE envs/vits/.venv/bin/python -m recipes.m3m5_vits.run download > logs/vits_download.log 2>&1 &             # 1.5 ~706 MB
nohup env -u HF_HUB_OFFLINE envs/f5/.venv/bin/python -m recipes.m6_f5.run download > logs/f5_download.log 2>&1 &                      # 1.6 ~1.4 GB
nohup envs/f5/.venv/bin/python -m recipes.m6_f5.run check-env --write envs/f5/check_env.json > logs/f5_check_env.log 2>&1 &        # 1.7 imports, after the download
nohup envs/vits/.venv/bin/python -m recipes.m3m5_vits.run prepare > logs/vits_prepare.log 2>&1 &                                   # 1.8 light: manifests + wav headers
nohup envs/matcha/.venv/bin/python -m pytest tests/test_recipes_matcha.py tests/test_recipes_integration.py tests/test_recipes_hifigan.py tests/test_integration_stage4.py -q -p no:cacheprovider > logs/matcha_tests_integ.log 2>&1 &   # 1.9 integration edits, real Matcha on CPU (~1.5 min)
```

What to check after each step:
- **1.1–1.3.** The log ends with the tests passing.
  - `envs/eval/check_env.json` is written.
  - `envs/vits/mas_source.txt` names the MAS source (`uztts_vits_mas` gcc build, the glow `.so`, or numpy).
  - `envs/f5/requirements.freeze.txt` matches the lock; differences are printed in the log.
  - `envs/vits/setup_env.sh` downloads python-build-standalone from GitHub. If that fails it falls back to the system 3.11, and then to the prebuilt glow `.so`.
  - If `sentencepiece==0.2.3` has no cp312 Linux wheel, loosen that pin in `envs/eval/requirements.in` and record it.
- **1.4–1.6.** Each writes `download.json` (revision and sha256 of every file); a mismatch writes none. `eval.download` copies CORE char read-only from `$ASR_ROOT/experiments/core_char_s1` (`$ASR_ROOT` is the folder with the authors' ASR models, which are not part of the release: set the environment variable `UZTTS_ASR_ROOT` or pass `--asr-src`, otherwise the `core_char` step stops with an error); nothing is written there. The selection ASR is the data pipeline's `models/asr/large_char_s1`, which already exists.
- **1.8.** `prepare` must accept every FeruzaSpeech `text_norm` in the 45-entry MMS vocab (default `--max-reject-frac 0.0`). If it refuses, it prints the characters, counts and ids. Choose a frontend fix or a small `--max-reject-frac`, record it (§3.2), and put the same flag on every VITS `prepare`, `smoke` and `train` line below.
- **1.9.** The integration added a real-Matcha check of `eval.select synth` and of the TensorBoard tag `loss/val_epoch`. It runs in envs/matcha because the laptop venv has no Lightning.

## 2. Job 2: smokes (`queues/stage4_smoke`)

Each smoke runs next to one other smoke, as the long runs will run next to another lane:
- the VITS `mms` smoke runs beside F5 A+`·`;
- F5 A runs beside the VITS `scratch` smoke.

The VITS `scratch` smoke on gpu1 needs `models/m3m5_vits/init_scratch_s1/`. gpu0's `prepare-init` builds it long before, and `smoke` builds it itself under a lock if it is missing. The last line of gpu1 is the RQ4b USC export check. It is a no-op if m4_smoke2 already exported `usc`, and it sits last so that a failure blocks nothing.

```text
# queues/stage4_smoke/gpu0.txt
# Stage-4 smoke (RUNBOOK_stage4-6 section 2), lane 0: VITS/MMS (RQ2) prepare + init folders + mms smoke, then F5 A smoke.
# Submit: bash tools/cluster/submit.sh stage4smoke queues/stage4_smoke --time 0-04:00:00
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run prepare
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run prepare-init --init mms scratch --seed 1
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run smoke --init mms
envs/f5/.venv/bin/python -m recipes.m6_f5.run prepare
envs/f5/.venv/bin/python -m recipes.m6_f5.run smoke --variant A
```

```text
# queues/stage4_smoke/gpu1.txt
# Stage-4 smoke, lane 1: F5 A+syl smoke, VITS scratch smoke, judge smoke (numbers only), USC export check (RQ4b).
envs/f5/.venv/bin/python -m recipes.m6_f5.run prepare
envs/f5/.venv/bin/python -m recipes.m6_f5.run smoke --variant Asyl
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run smoke --init scratch
envs/eval/.venv/bin/python -m eval.judges smoke --device cuda --judges gigaam navai core_char large_char --n 16
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run export --variants B C --subsets usc --workers 8
```

```bash
bash tools/cluster/submit.sh stage4smoke queues/stage4_smoke --time 0-04:00:00
```

### 2.1 Read the smoke outputs (login node, JSON only)

**VITS:** `experiments/smoke_m3m5_vits_{mms,scratch}/smoke.json`
- `longest_batch_probe`: if it is `oom`, rerun both VITS smokes with `--batch-size 32` in a new queue, and use 32 for both runs (record it).
- `loader_probe.sec_per_batch` against `sec_per_step`.
- `mas_share_of_step`.
- `loss_trajectory`: the scratch losses must fall and stay finite. This is the first evidence on the `vits` scratch-init rule.
- The peak VRAM and the memory.

**F5:** `experiments/smoke_m6_f5_{A,Asyl}/smoke.json`
- `lane_memory.peak_vmdata_gib` must be ≤ 25 GiB.
- Compare `sec_per_frame` with `compute_sec_per_frame`, and look at `loader_probe` (DATA-BOUND notes).
- `longest_batch_probe`, `synth_probe` and `skipped_updates`.
- `prepare` wrote `data/processed/f5/reference.json`, the reference id of D-F5-6.

**Judges:** `experiments/eval_smoke/judges.json`
- **GigaAM** is loaded through the direct path with the real modeling file and weights. This is the first time it runs; check its encoder output dtype.
- **CER** on 16 real val clips is plausible for every judge.
- **Batch 1 vs batch 2:** how many hypotheses are identical.
- **navai at the production batch** (`production_batch.other_partners_identical`): if it is below 16, decide in DECISIONS whether navai runs at batch 1.
- **Speed and memory:** RTF and peak VRAM.

### 2.2 F5 durations and the CORE / XLS-R pins (login node)

After job 2 (it needs `reference.json`). One process at a time, no model:

```bash
mkdir -p experiments/m6_f5_durations
envs/f5/.venv/bin/python -m recipes.m6_f5.run durations --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --out experiments/m6_f5_durations/val50.json
envs/f5/.venv/bin/python -m recipes.m6_f5.run durations --texts data/manifests/feruza_test.jsonl --out experiments/m6_f5_durations/feruza_test.json
```

Each command exits 1 if a sentence cannot be built in either variant (`text_errors`). Look at the ids, then decide whether to rerun with `--allow-text-errors`; both variants then fail those sentences alike. Record the sha256 of each file (D-F5-5). The TTS-Eval file is computed when TTS-Eval is frozen (§6.1).

### 2.3 DECISIONS gate for job 3

Before any selection CER is computed, record `eval/README.md` §6.1 (scoring normalization, plus the stored `strict` form for the PREREG 7 sensitivity analysis) and §6.6 (selection details) in `docs/DECISIONS.md`. §6.6 covers:
- the validation loss per layout. Matcha `loss/val_epoch` was verified against real Lightning 2.6.6 at integration: Matcha validates at epoch end, so a checkpoint written inside an epoch gets the previous epoch's value;
- the candidates and the vocoder `g_00200000`;
- the frozen selection set;
- declared synthesis failures count as CER 1.0.

## 3. Job 3: selection of the train1 Matcha runs (`queues/select1`)

For each run, the `synth` line (envs/matcha) comes before its `score` line (envs/eval) in the same lane. The lanes are split by checkpoint count:
- full: 15 checkpoints;
- 10h: 14;
- 2h: 13.

Cost: about 10 s of synthesis and about 1 s of LARGE char per checkpoint. Commit per lane is one process (Matcha synthesis, ~3–5 GB, or eval scoring, ~3 GB).

```text
# queues/select1/gpu0.txt
# PREREG 4 selection of the train1 Matcha runs (RUNBOOK_stage4-6 section 3), lane 0: 9 full runs + 1 2h run.
# Submit after train1 has ended and experiments/voc_hifigan_ft/run.json says completed:
#   bash tools/cluster/submit.sh select1 queues/select1 --time 0-03:00:00
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_full_s1 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_full_s1
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_full_s1 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_full_s1
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_A_full_s1 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_A_full_s1
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_full_s2 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_full_s2
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_full_s2 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_full_s2
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_A_full_s2 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_A_full_s2
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_full_s3 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_full_s3
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_full_s3 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_full_s3
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_A_full_s3 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_A_full_s3
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_2h_s1 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_2h_s1
```

```text
# queues/select1/gpu1.txt
# PREREG 4 selection of the train1 Matcha runs, lane 1: 6 10h runs + 5 2h runs.
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_10h_s1 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_10h_s1
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_10h_s1 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_10h_s1
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_10h_s2 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_10h_s2
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_10h_s2 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_10h_s2
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_10h_s3 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_10h_s3
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_10h_s3 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_10h_s3
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_2h_s1 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_2h_s1
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_2h_s2 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_2h_s2
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_2h_s2 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_2h_s2
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_2h_s3 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_2h_s3
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_2h_s3 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_2h_s3
```

Afterwards, check every `experiments/<run>/selection.json`:
- `val_loss_tag` must be `tensorboard:loss/val_epoch`. If it is null, a CER tie fell through to the later step.
- Look at `decided_by` and `cer_tie_steps`.
- `audio_failures` must be 0, or else explained.

`envs/eval/.venv/bin/python -m eval.select pick --run <run>` re-decides without a GPU.

## 4. Budgets and DECISIONS for training job 2 (login node, JSON only)

### 4.1 Step budgets

```bash
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run budget --smoke experiments/smoke_m3m5_vits_mms/smoke.json experiments/smoke_m3m5_vits_scratch/smoke.json --hours 55 --ckpt-every 2500     # S_M3
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run budget --smoke experiments/smoke_m3m5_vits_mms/smoke.json experiments/smoke_m3m5_vits_scratch/smoke.json --hours 8 --ckpt-every 2500      # S_M5
envs/f5/.venv/bin/python -m recipes.m6_f5.run budget --smoke experiments/smoke_m6_f5_A/smoke.json experiments/smoke_m6_f5_Asyl/smoke.json --hours 15 --ckpt-every 5000 --last-every 2000   # S_F5
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run budget --smoke experiments/smoke_m4_matcha_B/smoke.json experiments/smoke_m4_matcha_C/smoke.json --hours H_USC --subset usc --ckpt-every 5000   # S_USC
```

- **One budget command for all recipes.** `python -m recipes.m4_matcha.run budget` now accepts the VITS and F5 smoke.json files too, with the same `--ckpt-every` (and `--last-every` for F5). It delegates to the recipes' own row functions and gives the same `max_steps` (`tests/test_integration_stage4.py`). The recipe commands above are the reference.
- **Rounding.** `S_M3` and `S_M5` are multiples of 2500, `S_F5` of 5000 and `S_USC` of 5000.
- **Equal-steps checkpoint.** M3 has a checkpoint at exactly `S_M5`, which gives the equal-steps comparison of the VITS README §3.3.
- **USC data.** The USC budget reads the item count from `data/processed/matcha/filelists/B/export.json`, from the USC export (m4_smoke2, or the last line of job 2).
- **Fine-tunes.** RQ4b fine-tunes use the from-scratch budgets of D-025 unchanged (2h: 13 000 steps, checkpoints every 1000; 10h: 35 000 steps, every 2500), so the H4b contrast is like for like.

Read-only checks (login node):

```bash
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run train --init scratch --seed 1 --max-steps S_M3 --ckpt-every 2500 --out experiments/m3_vits_scratch_s1 --dry-run
envs/f5/.venv/bin/python -m recipes.m6_f5.run train --variant A --seed 1 --max-steps S_F5 --out experiments/m6_f5_A_s1 --dry-run
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset usc --seed 1 --max-steps S_USC --ckpt-every 5000 --out experiments/m4_matcha_B_usc_s1 --dry-run
```

The fine-tune lines cannot be dry-run yet, because their `--init` file does not exist until the USC run ends.

Disk: `df -h .`. The train2 runs need about:

| Runs | Disk |
|---|---|
| F5, 2 runs (D-F5-7) | 110 GB |
| M3 | 12 GB |
| M5 | 3 GB |
| RQ4b Matcha runs | 40 GB |
| **Total** | **~165 GB** |

### 4.2 DECISIONS entries to write before job 4 (PREREG 7: budgets and intervals before the first run)

- **RQ2** (draft in `recipes/m3m5_vits/README.md` §7). Each point differs from or adds to PREREG H2:
  - equal-budget primary contrast;
  - equal-steps secondary contrast (M3 grid checkpoints ≤ `S_M5`; its selection rule; it is written with `eval.select pick --ckpts … --out experiments/m3_vits_scratch_s1/selection_equal_steps.json`, so the primary `selection.json` is never overwritten);
  - the `rq2_train.json` values and the batch size after the smoke;
  - the `vits` scratch-init rule (with the smoke's `loss_trajectory`);
  - `--ckpt-every 2500`, `S_M3` and `S_M5`;
  - the text rule and `--max-reject-frac`;
  - one seed per arm.
- **RQ3-F5** (`recipes/m6_f5/README.md` §6):
  - D-F5-1 … D-F5-9;
  - D-F5-4: online or EMA weights. The lines below use `--weights online`; if EMA is chosen, change every `valloss` and `synth` line;
  - `S_F5`;
  - the reference id;
  - the sha256 of `val50.json` and `feruza_test.json`;
  - the disk deviation;
  - one seed per variant.
- **RQ4b** (D-016, PREREG H4b). These are proposals of this runbook:
  - **USC budget.** `H_USC` A100-hours per variant. The proposal is 6 h, which with the 12 fine-tunes at 54 h matches D-016's ~65 A100-h; 12 h (the RQ3-full budget) also fits the lane. Record it together with `S_USC`.
  - **Pretraining runs.** One USC pretraining per variant (seed 1, single speaker `n_spks: 1`, recipe and settings as train1).
  - **Fine-tunes.** Seeds 1–3 fine-tune from that one checkpoint, so the seed level of H4b covers fine-tuning randomness only (a stated limitation). The fine-tune budgets and checkpoint intervals are the from-scratch ones.
  - **Init file.** `--init` is the final `step=S_USC_08D.ckpt`, whose sha256 is pinned in `run.json`.
  - **Comparison.** H4b compares fine-tune seed k with scratch seed k.
  - **Caveat.** All three judges saw USC audio (eval README §6.8).

## 5. Job 4: training job 2 (`queues/train2`)

The lanes are balanced on predicted hours (budget × ~0.85, as in D-025):

| Lane | Lines | Hours |
|---|---|---|
| gpu0 | M3 ≈ 47 h, M5 ≈ 7 h, F5 A ≈ 13 h, plus VITS selection synthesis and F5 `valloss` / val50 synthesis ≈ 1–2 h | ≈ 68 h |
| gpu1 | F5 A+`·` ≈ 13 h + 1 h, USC-B and USC-C pretraining 2 × 0.85 `H_USC`, 12 fine-tunes ≈ 44 h | ≈ 68 h (`H_USC` = 6) or ≈ 78 h (`H_USC` = 12) |

Both lanes fit the 3-23:00 limit.

**Commit.** The pairs that run together are:
- M3 (~12 GB) with F5 A+`·` (≤ 16 GB);
- M3 with Matcha (~13 GB);
- F5 A (≤ 16 GB) with Matcha.

All of them stay under 32 GB.

**Dependencies.** Every `--init` points to a USC run trained earlier in the **same** lane. A failing line stops only its own lane, so no line depends on the other lane (checked by `tests/test_integration_stage4.py`).

The VITS and F5 selection synthesis needs no vocoder, so it follows each training line. It runs only after that line exited 0, i.e. after the run completed.

```text
# queues/train2/gpu0.txt
# Training job 2 (RUNBOOK_stage4-6 section 5), lane 0: RQ2 M3 VITS scratch (55 A100-h) and M5 MMS fine-tune (8 A100-h),
# each followed by its PREREG 4 selection synthesis; then RQ3-F5 variant A (15 A100-h) with valloss and val50 synthesis.
# Replace S_M3, S_M5, S_F5 (section 4.1). Submit: bash tools/cluster/submit.sh train2 queues/train2 --time 3-23:00:00
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run prepare
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run train --init scratch --seed 1 --max-steps S_M3 --ckpt-every 2500 --out experiments/m3_vits_scratch_s1
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth --run experiments/m3_vits_scratch_s1 --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --out experiments/m3_vits_scratch_s1/selection
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run train --init mms --seed 1 --max-steps S_M5 --ckpt-every 2500 --out experiments/m5_mms_ft_s1
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth --run experiments/m5_mms_ft_s1 --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --out experiments/m5_mms_ft_s1/selection
envs/f5/.venv/bin/python -m recipes.m6_f5.run prepare
envs/f5/.venv/bin/python -m recipes.m6_f5.run train --variant A --seed 1 --max-steps S_F5 --ckpt-every 5000 --out experiments/m6_f5_A_s1
envs/f5/.venv/bin/python -m recipes.m6_f5.run valloss --out experiments/m6_f5_A_s1 --weights online
for c in experiments/m6_f5_A_s1/checkpoints/step=*.pt; do envs/f5/.venv/bin/python -m recipes.m6_f5.run synth --ckpt "$c" --weights online --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --durations experiments/m6_f5_durations/val50.json --out "experiments/m6_f5_A_s1/synth/val50_$(basename "$c" .pt)" --sr 16000 || exit 1; done
```

```text
# queues/train2/gpu1.txt
# Training job 2, lane 1: RQ3-F5 variant A+syl (15 A100-h) with valloss and val50 synthesis; then RQ4b (D-016): Matcha
# USC pretraining for B and C (H_USC A100-h each, n_spks 1), each followed by its 2h / 10h fine-tunes (seeds 1-3, --init
# the final USC checkpoint, the D-025 from-scratch budgets). Replace S_F5, S_USC and S_USC_08D (section 4.1).
envs/f5/.venv/bin/python -m recipes.m6_f5.run prepare
envs/f5/.venv/bin/python -m recipes.m6_f5.run train --variant Asyl --seed 1 --max-steps S_F5 --ckpt-every 5000 --out experiments/m6_f5_Asyl_s1
envs/f5/.venv/bin/python -m recipes.m6_f5.run valloss --out experiments/m6_f5_Asyl_s1 --weights online
for c in experiments/m6_f5_Asyl_s1/checkpoints/step=*.pt; do envs/f5/.venv/bin/python -m recipes.m6_f5.run synth --ckpt "$c" --weights online --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --durations experiments/m6_f5_durations/val50.json --out "experiments/m6_f5_Asyl_s1/synth/val50_$(basename "$c" .pt)" --sr 16000 || exit 1; done
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset usc --seed 1 --max-steps S_USC --ckpt-every 5000 --workers 8 --override data.num_workers=8 --out experiments/m4_matcha_B_usc_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset 2h --seed 1 --max-steps 13000 --ckpt-every 1000 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_B_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_B_2h_s1_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset 2h --seed 2 --max-steps 13000 --ckpt-every 1000 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_B_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_B_2h_s2_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset 2h --seed 3 --max-steps 13000 --ckpt-every 1000 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_B_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_B_2h_s3_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset 10h --seed 1 --max-steps 35000 --ckpt-every 2500 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_B_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_B_10h_s1_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset 10h --seed 2 --max-steps 35000 --ckpt-every 2500 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_B_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_B_10h_s2_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant B --subset 10h --seed 3 --max-steps 35000 --ckpt-every 2500 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_B_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_B_10h_s3_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset usc --seed 1 --max-steps S_USC --ckpt-every 5000 --workers 8 --override data.num_workers=8 --out experiments/m4_matcha_C_usc_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset 2h --seed 1 --max-steps 13000 --ckpt-every 1000 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_C_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_C_2h_s1_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset 2h --seed 2 --max-steps 13000 --ckpt-every 1000 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_C_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_C_2h_s2_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset 2h --seed 3 --max-steps 13000 --ckpt-every 1000 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_C_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_C_2h_s3_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset 10h --seed 1 --max-steps 35000 --ckpt-every 2500 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_C_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_C_10h_s1_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset 10h --seed 2 --max-steps 35000 --ckpt-every 2500 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_C_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_C_10h_s2_init-usc
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run train --variant C --subset 10h --seed 3 --max-steps 35000 --ckpt-every 2500 --workers 8 --override data.num_workers=8 --init experiments/m4_matcha_C_usc_s1/checkpoints/step=S_USC_08D.ckpt --out experiments/m4_matcha_C_10h_s3_init-usc
```

```bash
bash tools/cluster/submit.sh train2 queues/train2 --time 3-23:00:00
```

Watch these during the job:
- `Committed_AS` in the first hour;
- `metrics.jsonl` `lane_vmdata_gib` for F5;
- F5 `skipped_updates`: 50 in a row stop the run with exit 1;
- the VITS losses;
- a job that hits its time limit leaves undone lines, and the same queue resumes them.

## 6. Jobs 5 and 6: selection of the train2 runs, then evaluation

### 6.0 Job 5 (`queues/select2`)

The VITS and F5 runs were synthesised in job 4, so they need only `score`, whose layout is detected from `checkpoints/`:
- VITS uses complete `checkpoint-N/` folders on the grid, with `loss/val`;
- F5 uses `step=N.pt`, with `val_loss.json`.

The RQ4b Matcha runs need the vocoder, so they get `synth` + `score`.

```text
# queues/select2/gpu0.txt
# PREREG 4 selection of the train2 runs (RUNBOOK_stage4-6 section 6.0), lane 0: VITS, F5, RQ4b B fine-tunes.
# Submit after train2 has ended: bash tools/cluster/submit.sh select2 queues/select2 --time 0-04:00:00
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m3_vits_scratch_s1
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m5_mms_ft_s1
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m6_f5_A_s1
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m6_f5_Asyl_s1
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_2h_s1_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_2h_s1_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_2h_s2_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_2h_s2_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_2h_s3_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_2h_s3_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_10h_s1_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_10h_s1_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_10h_s2_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_10h_s2_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_10h_s3_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_10h_s3_init-usc
```

```text
# queues/select2/gpu1.txt
# PREREG 4 selection of the train2 runs, lane 1: RQ4b C fine-tunes.
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_2h_s1_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_2h_s1_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_2h_s2_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_2h_s2_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_2h_s3_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_2h_s3_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_10h_s1_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_10h_s1_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_10h_s2_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_10h_s2_init-usc
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_C_10h_s3_init-usc --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_C_10h_s3_init-usc
```

**RQ2 equal-steps selection** (after its DECISIONS rule; login node, no GPU, reads the existing scores):

```bash
envs/eval/.venv/bin/python -m eval.select pick --run experiments/m3_vits_scratch_s1 --ckpts $(seq -s ' ' 2500 2500 S_M5) --out experiments/m3_vits_scratch_s1/selection_equal_steps.json
```

Its checkpoint is `envs/eval/.venv/bin/python -m eval.select chosen --run experiments/m3_vits_scratch_s1 --selection experiments/m3_vits_scratch_s1/selection_equal_steps.json`.

### 6.1 Gate for job 6 (PREREG 3 and 7)

1. Freeze TTS-Eval: write its sha256 to DECISIONS. Compute its F5 durations (login node) and record their sha256:
   ```bash
   envs/f5/.venv/bin/python -m recipes.m6_f5.run durations --texts TTS_EVAL --out experiments/m6_f5_durations/tts_eval.json
   ```
2. Record the rest of `eval/README.md` §6:
   - §6.2 decoding per judge, including the navai batch, based on the judge smoke;
   - §6.3 short, long and failed outputs;
   - §6.4 loudness: off by default; decide it before scoring Track C;
   - §6.5 batch composition;
   - §6.7 H4 seed pairing;
   - §6.8 paper caveats.

### 6.2 Job 6 (`queues/eval1`)

Every system is synthesised on the FeruzaSpeech test set and on TTS-Eval with its chosen checkpoint, then scored by the three PREREG judges. Synthesis lines (envs of the recipe) and scoring lines (envs/eval) alternate in one lane. The `$(... eval.select chosen ...)` runs inside the line's `bash -c`; a missing `selection.json` gives an empty `--ckpt`, and the line fails. Generate the two files on the cluster:

```bash
TTS_EVAL=data/tts_eval/tts_eval.jsonl              # the frozen file (6.1); edit before running
MT=envs/matcha/.venv/bin/python; VT=envs/vits/.venv/bin/python; FT=envs/f5/.venv/bin/python; EV=envs/eval/.venv/bin/python
VOC=experiments/voc_hifigan_ft/checkpoints/g_00200000
mkdir -p queues/eval1
texts_of() { if [ "$1" = feruza_test ]; then echo data/manifests/feruza_test.jsonl; else echo "$TTS_EVAL"; fi; }
score_line() { echo "$EV -m eval.score --device cuda --wavs experiments/$1/eval/$2 --refs $(texts_of "$2") --out experiments/$1/eval/$2_scores --system $1"; }
matcha() { for s in feruza_test tts_eval; do
  echo "$MT -m recipes.m4_matcha.run synth --ckpt \"\$($MT -m eval.select chosen --run experiments/$1)\" --vocoder $VOC --texts $(texts_of $s) --out experiments/$1/eval/$s --sr 16000"
  score_line "$1" "$s"; done; }
vits() { for s in feruza_test tts_eval; do
  echo "$VT -m recipes.m3m5_vits.run synth --ckpt \"\$($VT -m eval.select chosen --run experiments/$1)\" --texts $(texts_of $s) --out experiments/$1/eval/$s"
  score_line "$1" "$s"; done; }
f5() { for s in feruza_test tts_eval; do
  echo "$FT -m recipes.m6_f5.run synth --ckpt \"\$($FT -m eval.select chosen --run experiments/$1)\" --weights online --texts $(texts_of $s) --durations experiments/m6_f5_durations/$s.json --out experiments/$1/eval/$s --sr 16000"
  score_line "$1" "$s"; done; }
{ echo "# Evaluation job 1 (RUNBOOK_stage4-6 section 6.2), lane 0: the 21 RQ3 Matcha systems. TTS-Eval: $TTS_EVAL"
  for v in A B C; do for k in 1 2 3; do matcha m4_matcha_${v}_full_s$k; done; done
  for sub in 10h 2h; do for v in B C; do for k in 1 2 3; do matcha m4_matcha_${v}_${sub}_s$k; done; done; done
} > queues/eval1/gpu0.txt
{ echo "# Evaluation job 1, lane 1: RQ4b fine-tunes, RQ2, RQ3-F5, the real recordings (FeruzaSpeech test only)"
  for sub in 2h 10h; do for v in B C; do for k in 1 2 3; do matcha m4_matcha_${v}_${sub}_s${k}_init-usc; done; done; done
  vits m3_vits_scratch_s1; vits m5_mms_ft_s1; f5 m6_f5_A_s1; f5 m6_f5_Asyl_s1
  echo "$EV -m eval.score --device cuda --wavs data/processed/feruza/wav16k --refs data/manifests/feruza_test.jsonl --out experiments/reference_audio/feruza_test_scores --system ground_truth"
} > queues/eval1/gpu1.txt
bash tools/cluster/submit.sh eval1 queues/eval1 --time 0-12:00:00
```

The generated lines have these forms (an excerpt; the integration test parses them with the real CLIs):

```text
# queues/eval1/gpu0.txt (excerpt)
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run synth --ckpt "$(envs/matcha/.venv/bin/python -m eval.select chosen --run experiments/m4_matcha_A_full_s1)" --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000 --texts data/manifests/feruza_test.jsonl --out experiments/m4_matcha_A_full_s1/eval/feruza_test --sr 16000
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m4_matcha_A_full_s1/eval/feruza_test --refs data/manifests/feruza_test.jsonl --out experiments/m4_matcha_A_full_s1/eval/feruza_test_scores --system m4_matcha_A_full_s1
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run synth --ckpt "$(envs/matcha/.venv/bin/python -m eval.select chosen --run experiments/m4_matcha_A_full_s1)" --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000 --texts TTS_EVAL --out experiments/m4_matcha_A_full_s1/eval/tts_eval --sr 16000
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m4_matcha_A_full_s1/eval/tts_eval --refs TTS_EVAL --out experiments/m4_matcha_A_full_s1/eval/tts_eval_scores --system m4_matcha_A_full_s1
```

```text
# queues/eval1/gpu1.txt (excerpt)
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth --ckpt "$(envs/vits/.venv/bin/python -m eval.select chosen --run experiments/m5_mms_ft_s1)" --texts data/manifests/feruza_test.jsonl --out experiments/m5_mms_ft_s1/eval/feruza_test
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m5_mms_ft_s1/eval/feruza_test --refs data/manifests/feruza_test.jsonl --out experiments/m5_mms_ft_s1/eval/feruza_test_scores --system m5_mms_ft_s1
envs/f5/.venv/bin/python -m recipes.m6_f5.run synth --ckpt "$(envs/f5/.venv/bin/python -m eval.select chosen --run experiments/m6_f5_Asyl_s1)" --weights online --texts TTS_EVAL --durations experiments/m6_f5_durations/tts_eval.json --out experiments/m6_f5_Asyl_s1/eval/tts_eval --sr 16000
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m6_f5_Asyl_s1/eval/tts_eval --refs TTS_EVAL --out experiments/m6_f5_Asyl_s1/eval/tts_eval_scores --system m6_f5_Asyl_s1
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs data/processed/feruza/wav16k --refs data/manifests/feruza_test.jsonl --out experiments/reference_audio/feruza_test_scores --system ground_truth
```

- **Size.** About 150 lines.
- **Time per system.** Synthesis of ~1200 sentences takes about 3 min for Matcha and VITS, and about 30 min for F5 (32 NFE). Scoring with three judges takes about 5–10 min.
- **Lane totals.** About 5 h per lane.
- **Memory.** One process per line, no workers.
- **Synthesis failures.** Matcha (since integration), VITS and F5 list failed sentences in `synth.json`. `eval.score` scores them as CER 1.0 (`synth_failed`). A wav missing without such a declaration stops the scoring line.
- **Track C zero-shot MMS** (optional, after the Track C loudness decision): append to a lane, for each set, `$VT -m recipes.m3m5_vits.run synth --ckpt models/mms_tts_uzb_cyrillic/hf --texts <set> --out experiments/trackc_mms_zeroshot/eval/<set>`, then the matching `score_line trackc_mms_zeroshot <set>`.

**Statistics** come from the score folders on the login node (no GPU), with `eval.decision.load_counts` and `contrast` / `holm_family` / `interaction` (`eval/README.md` §4). This covers:
- the primary H3 contrast on TTS-Eval, B = 10 000;
- the same contrast under `form="strict"` (the PREREG 7 sensitivity analysis);
- the secondary families.

## 7. Privacy check before any commit (cluster, counts only)

FeruzaSpeech transcripts must never enter a committed file. The laptop has no transcripts to compare against, so run this count-only check on the cluster after syncing. It prints, per repo file, the number of 6-word windows that also occur in any FeruzaSpeech `text_norm` or `text_raw`, and never the text.

```bash
envs/eval/.venv/bin/python - <<'EOF'
import json, pathlib, re
grams = set()
for m in pathlib.Path("data/manifests").glob("feruza_*.jsonl"):
    for line in m.open(encoding="utf-8"):
        r = json.loads(line)
        for key in ("text_norm", "text_raw"):
            w = re.findall(r"\w[\w']*", str(r.get(key) or "").lower())
            grams.update(" ".join(w[i:i + 6]) for i in range(len(w) - 5))
skip = {".git", ".venv", ".cache", "data", "experiments", "models", "logs", "state", "envs", "samples", "__pycache__"}
for p in sorted(pathlib.Path(".").rglob("*")):
    if p.is_file() and not (set(p.parts) & skip) and p.suffix in {".py", ".md", ".txt", ".json", ".jsonl", ".yaml", ".sh", ".tsv"}:
        w = re.findall(r"\w[\w']*", p.read_text(encoding="utf-8", errors="ignore").lower())
        n = sum(" ".join(w[i:i + 6]) in grams for i in range(len(w) - 5))
        if n:
            print(n, p)
EOF
```

Any count above 0 needs a look: a hit can also be a common phrase. At integration, a laptop scan for long Cyrillic runs and long text fields flagged only:
- alphabet tables;
- the spec's own normalization example;
- one own Cyrillic fixture sentence in `tests/test_integration.py`.
