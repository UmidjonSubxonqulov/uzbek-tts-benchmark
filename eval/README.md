# eval: evaluation toolkit and checkpoint selection

This package implements PREREG v1.0 sections 3–5 (scoring, judges, metrics, statistics) and the section 4 checkpoint selection. It also covers PLAN stage 6. It implements the frozen PREREG and changes nothing in it. Background on the judges: `docs/research/eval_notes.md`.

Everything runs on the cluster from the repository root (`$ROOT`). Heavy work goes through `tools/cluster/submit.sh` as queue lines (one job of ours at a time, never PENDING). Downloads run on the login node (D-018).

```
EV=envs/eval/.venv/bin/python        # scoring, judges, selection score/pick (Python 3.12)
MT=envs/matcha/.venv/bin/python      # Matcha selection synth, evaluation synthesis (Python 3.11)
```

## 1. Setup (login node, once)

```bash
bash envs/eval/setup_env.sh                       # venv, torch cu132, requirements, check-env, lock, CPU tests
nohup $EV -m eval.download --what gigaam navai core_char > logs/eval_download.log 2>&1 &   # core_char needs UZTTS_ASR_ROOT or --asr-src
```

**`setup_env.sh`**
- It installs torch / torchaudio 2.14.1 / 2.11.1 +cu132 from the PyTorch index, then `envs/eval/requirements.in` from PyPI. These are two uv calls, as in `envs/data`.
- It runs `python -m eval.judges check-env` (imports only, no model), which writes `envs/eval/check_env.json`, and writes `envs/eval/requirements.lock`.
- It then runs the CPU tests `tests/test_eval_*.py` (about 15 s, tiny random models). `--no-tests` skips them.

**`eval.download`** is one background process with a log. Each folder gets `download.json` with the revision, the sha256 and size of every file, and the time. A folder whose pinned files already match is skipped; `--force` downloads it again.

| `--what` | Source | Pin | Folder | Size |
|---|---|---|---|---|
| `gigaam` | HF `ai-sage/GigaAM-Multilingual` (MIT) | `3905cd51c3ed4e88c8edf33f3302969ba480a327` (branch `large_ctc`); `pytorch_model.bin` sha256 `c3fabefb…73d1` | `models/eval/gigaam` | 2.3 GB |
| `navai` | HF `navai-uz/whisper-medium-uzbek` (Apache-2.0) | `9c67dea55c8ac11f237d60ca0c32e5dc5a8c3de5`; `model.safetensors` sha256 `8272ea94…2b14c` | `models/eval/navai` | 3.1 GB |
| `core_char` | copy of `$ASR_ROOT/experiments/core_char_s1` (read only; `$ASR_ROOT` is the environment variable `UZTTS_ASR_ROOT`, or pass `--asr-src`; the model is not part of this release) | `best_model.pt` sha256 `1c9f43a2…0c609`, tokenizer `6012a525…`, XLS-R `1a640f32…` with `config.json` sha256 `0bffa0d0…286ac` | `models/eval/core_char` | 1.3 GB |

- The selection ASR `large_char` is the data pipeline's copy, `models/asr/large_char_s1` (`prep.feruza --steps copy_asr`).
- The pinned sha256 of every HF file is in `eval/download.py` (`PINS`). A mismatch fails the command and writes no `download.json`.
- **At every load**, the HF judges compare the revision with `download.json`, check every pinned file against its pin, and check every other file recorded in `download.json` (navai's `vocab.json`, `merges.txt`, `tokenizer_config.json`, `added_tokens.json`, `normalizer.json`, which have no pin in the research notes) against the sha256 recorded at download time. `--no-verify` skips the re-hash but still compares the recorded values and requires the files. CORE checks its weights, tokenizer and XLS-R `config.json` against the pins.

## 2. Judge smoke (GPU, first evaluation job, one queue line)

```
envs/eval/.venv/bin/python -m eval.judges smoke --device cuda --judges gigaam navai core_char large_char --n 16
```

It writes `experiments/eval_smoke/judges.json` with numbers only, no text. For every judge it records:
- the load time, provenance and `identity` (weights sha256, device type, effective precision);
- the CER / WER / SylER on 16 real val clips (the first 16 selection ids, 16 kHz masters), as a sanity check;
- how many hypotheses are identical at batch 1 and at batch 2, and whether batch 1 repeats exactly;
- **for navai, the production batch** (`production_batch`): the CER at batch 16 (what `eval.score` runs), its agreement with batch 1, and two composition checks at batch 16: the same clips in reversed order (`reversed_order_identical`) and each clip batched with 16 other val clips (`other_partners_identical`). These counts show whether a navai hypothesis depends on its batch partners at the production batch size. The batch-1 / batch-2 comparison alone cannot show that, because it also changes the tensor shape;
- RTF and peak VRAM;
- a 0.2 s clip (padding path) and a 35 s clip (the navai long-form path);
- for GigaAM, the dtype of the encoder output.

Read it before scoring anything. **The GigaAM code path has never run with the real weights** (laptop policy); see section 6. If `other_partners_identical` is below 16, record it and decide (DECISIONS) whether navai runs at batch 1.

## 3. Checkpoint selection (PREREG 4; its own job after training)

**Queue placement.** Selection needs the finished vocoder. `g_00200000` is written only at the end of the 200k-step HiFi-GAN run, about 41 h into `queues/train1` lane 0. A selection line placed in train1 after an earlier training line would fail with `vocoder ... not found`. Because job.sbatch stops a lane at its first failing line, the lane's remaining training runs would not start. So:
- **Never insert lines into `queues/train1`** or any other queue that has already run. Done-markers are per line number, and the queue is append-only.
- Put all selection lines in a **separate queue** (for example `queues/select1/gpu0.txt` and `gpu1.txt`) and submit it as its own job **after the training job has ended** and `experiments/voc_hifigan_ft/run.json` says `completed`.
- Per run, the `synth` line (envs/matcha) goes before its `score` line (envs/eval) in the same lane. Lanes can split the runs between them.

```
envs/matcha/.venv/bin/python -m eval.select synth --run experiments/m4_matcha_B_full_s1 --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000
envs/eval/.venv/bin/python -m eval.select score --device cuda --run experiments/m4_matcha_B_full_s1
```

**Layouts.** The rule is the same for every run (PREREG 4). Only where the checkpoints, the synthesis folders and the validation loss are found depends on the recipe. `--layout` (default `auto`, read from `<run>/checkpoints`) chooses:

| Layout | Checkpoints | Synthesis folder of step N, written by | Validation loss for the tie rule |
|---|---|---|---|
| `matcha` | `checkpoints/step=N.ckpt` | `selection/stepNNNNNNNN/`, by `eval.select synth` (envs/matcha) | TensorBoard `loss/val_epoch`, else `loss/val`, at the largest step ≤ N |
| `vits` | complete `checkpoints/checkpoint-N/` folders | `selection/stepNNNNNNNN/`, by `recipes.m3m5_vits.run synth --run <run> --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --out <run>/selection` | TensorBoard `loss/val` (`val_loss_mel_kl`) at the largest step ≤ N |
| `f5` | `checkpoints/step=N.pt` | `synth/val50_step=NNNNNNNN/`, by the `recipes.m6_f5.run synth` loop (recipes/m6_f5/README.md) | `val_loss.json` `steps[N].val_loss` (`run.py valloss`), exact step |

`--step-dirs DIR` and `--val-loss SPEC` override the layout:
- `--step-dirs` reads folders named `…step<N>`, `…step_<N>` or `…step=<N>` inside DIR.
- `--val-loss` takes `tensorboard:<tag>[,<tag>]`, `json:<file>`, `jsonl:<file>:<key>` or `none`. Files are relative to the run.

For VITS and F5, run only `eval.select score` (or `pick`) after the recipe's synthesis lines.

- **`synth`** (Matcha only) synthesises the 50 ids of `data/manifests/selection_val50_ids.txt`, with their `text_norm` from `feruza_val.jsonl`, for every `checkpoints/step=*.ckpt`. It calls `recipes.m4_matcha.synth.synthesize` in-process, so the settings are those of `run synth`: 10 ODE steps, temperature 0.667, length scale 1.0, denoiser 0.00025, a per-id seed, 16 kHz PCM16. The output goes to `<run>/selection/step<N>/`.
  - A checkpoint is done when its `done.json` matches: the checkpoint size and mtime, the vocoder sha256, the texts sha256 and all 50 wavs. A done checkpoint is skipped without loading anything.
- **`score`** (envs/eval) scores every synthesised checkpoint with `large_char` through `eval.score`, with resumable rows in `<step folder>/score_large_char/`. The ASR is loaded at most once, and only if some step still has rows to do. It then writes `<run>/selection.json`.
  - Every step folder goes through `eval.score` again, which is cheap when it is complete. A missing `summary.json` (a job killed between the last row and the summary) is rebuilt from `config.json` and the rows.
  - If a step's audio changed after it was scored, its old scores move to `score_large_char.stale-<time>` and the step is scored again.
  - Ids the synthesiser declared failed in its `synth.json` (VITS, F5) count as CER 1.0.
- **The selection set must be the frozen one.** The ids file must have the sha256 in `data/manifests/freeze_train1.json` and 50 ids, and `feruza_val.jsonl` must match its frozen sha256 (D-025). `--allow-unfrozen` overrides this, and the override is recorded in `done.json` and `selection.json` together with both file hashes.
- **The rule:**
  - The lowest corpus CER wins: Σ character errors / Σ reference characters over the 50 sentences, `score_norm` on both sides.
  - A CER tie, i.e. equal integer error counts, since every checkpoint has the same references, goes to the lower validation loss, then to the later step.
  - TensorBoard files are read without tensorboard (`eval/tbevents.py`).
  - Every step must have been scored by one selection-ASR identity (weights, device type, effective precision), read from each step's `config.json`.
  - `selection.json` lists the layout, the val-loss source, every checkpoint's CER, error counts, audio failures, val loss and the step it came from, the synthesis record's sha256, the chosen step and checkpoint, and which rule decided.
- **`pick`** re-applies the rule to existing scores and needs no GPU. `--ckpts` restricts the candidates and `--out FILE` writes the choice to another file, so a secondary selection (for example the RQ2 equal-steps contrast, M3 grid steps ≤ `S_M5`, once DECISIONS defines it) never overwrites the primary `selection.json`.
- **`chosen`** prints the chosen checkpoint (a file, or for VITS a folder), for queue lines (section 4). `--selection FILE` reads a secondary selection file.
- The run must have `status: completed` in `run.json`. `--allow-incomplete` overrides this and is recorded.
- Cost per Matcha run: about 15 checkpoints × 50 sentences of synthesis (about 2–3 min), plus about 750 CTC passes (under 1 min).

## 4. Evaluation synthesis and scoring (PLAN stage 6)

Synthesis with the chosen checkpoint (envs/matcha). Use one queue line per test set; `bash -c` runs the `$(...)`:
```
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run synth --ckpt "$(envs/matcha/.venv/bin/python -m eval.select chosen --run experiments/m4_matcha_B_full_s1)" --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000 --texts data/manifests/feruza_test.jsonl --out experiments/m4_matcha_B_full_s1/eval/feruza_test --sr 16000
```

Scoring (envs/eval). The default judges are the three PREREG judges. Pass `--device cuda` in queue lines: a GPU lane without a working CUDA is then an error, never a silent CPU run at another precision.
```
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m4_matcha_B_full_s1/eval/feruza_test --refs data/manifests/feruza_test.jsonl --out experiments/m4_matcha_B_full_s1/eval/feruza_test_scores --system m4_matcha_B_full_s1
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs data/processed/feruza/wav16k --refs data/manifests/feruza_test.jsonl --out experiments/reference_audio/feruza_test_scores --system ground_truth
```
The second line scores the real recordings, the "lower bound" in PLAN stage 6. The TTS-Eval set uses the same commands with `--refs <tts_eval.jsonl>` once it is frozen (PREREG 3). The reference field is `text_norm` and is required in every record; `--ref-field` chooses another one explicitly and is recorded.

**Outputs** in `<out>/`:
- `utterances.jsonl`: one row per (id, judge). Each row has the raw and scored hypothesis; the integer counts `char_errors ref_chars word_errors ref_words syl_errors ref_syls`; `cer` and `failure` (CER > 0.5); the duration; the audio, judge and text flags; and `strict`, the same counts under the PREREG 3 list alone (section 6.1);
- `config.json`: the reference hash and field, the scoring code hashes, the loudness rule, the audio fingerprint (size and mtime of every wav, plus the synth.json failure list), and per judge the requested settings and the `identity` recorded at the first load (weights, device type, effective precision);
- `summary.json`: per-judge corpus CER / WER / SylER / failure rate and the same under `strict`, the macro over the three judges, audio failure counts, provenance, RTF and VRAM.

No reference text is written.

**Failures** (PREREG 4: an empty or non-finite output counts as CER 1.0):
- **Unusable files.** Empty, non-finite or unreadable files never reach a judge; every judge's hypothesis is `""`.
- **NaN written as PCM** (`nonfinite_pcm`). A second guard for recipes that write NaN audio as PCM16 without checking it (all three recipes now check before writing, so this only catches older or Track C outputs). libsndfile 1.2.2 stores NaN as −32768. A run of at least 128 samples at exactly −1.0 in a PCM file is therefore read as a non-finite output. One NaN sample spreads to at least about 144 samples through soxr (1213–2426 typically). A clipped half-wave of speech is under 80 samples.
- **Declared synthesis failures.** Ids the synthesiser declared failed in `<wavs>/synth.json` `failures` are scored as `synth_failed` (CER 1.0). The flag `synth_reason=<label>` keeps the reason without any text. VITS writes a list of `{"id", "reason"}` and F5 a dict `{id: reason}`; `--synth-json` chooses another file or `none`. If a wav exists for a listed id, the wav is scored, and the summary counts it.
- **Missing wavs.** A missing wav that synth.json does not declare stops the run (`--missing error`, the default): an unfinished synthesis is not a TTS failure. `--missing fail` scores it as CER 1.0.
- **Clips too long for a judge.** A clip longer than a judge can decode gets `""` from that judge, with the judge flag `too_long_for_judge`. For GigaAM the limit is 199 s, set by its 5000-frame rotary position table.

**Resume and refusals**
- Done (id, judge) rows are kept. A judge with nothing left to do is not loaded.
- Batches are cut from all ids sorted by id, so an interrupted run ends with exactly the rows of an uninterrupted one.
- A rerun is refused, and needs a new `--out`, if any of these changed: the reference set or field, the scoring code, the loudness rule, a judge setting, a judge identity (for example the CPU instead of CUDA, or other weights), or the audio.

**Statistics** come from the score folders through `eval.decision`:
```python
from eval import decision as D
counts, ref, ids = D.load_counts({("m4_matcha_C_full", k): f"experiments/m4_matcha_C_full_s{k}/eval/tts_eval_scores" for k in (1, 2, 3)}
                                 | {("m4_matcha_B_full", k): f"experiments/m4_matcha_B_full_s{k}/eval/tts_eval_scores" for k in (1, 2, 3)})
r = D.contrast(counts, ref, a="m4_matcha_C_full", b="m4_matcha_B_full", seeds=(1, 2, 3),
               key="rq3|tts_eval|cer|two_level")                 # B = 10 000
# r["delta"], r["ci95"], r["ci90"], r["verdict"], r["per_judge"], r["per_seed"], r["relative_change"]
D.holm_family({"B": D.contrast(...), "C": D.contrast(...)})       # one secondary family
D.interaction(counts, ref, a1="C_2h", b1="B_2h", a2="C_full", b2="B_full", key="h4|tts_eval|cer")
counts_s, ref_s, _ = D.load_counts(dirs, form="strict")           # the PREREG 7 sensitivity analysis
```
- `load_counts` refuses folders that are not comparable. That covers another reference set or field, other scoring code, another loudness or missing rule, another batch, precision or identity of any judge, incomplete rows, and a per-id reference length that differs between columns. It returns `counts[(judge, system, seed)]` (the (n,) `char_errors`; `field=` takes word or syllable errors) and `ref`, in one id order.
- `eval/stats.py` is the ASR project's `src/eval/stats.py`, byte for byte below a provenance header. A test checks the sha256.

## 5. Memory and threads (D-023 strict overcommit, D-024)

- **One process per lane.** It loads the judges one after another and frees each before the next. Do not run two scoring lines of one lane in parallel.
- **No worker processes.** Wavs are read with soundfile in the main process, and there are no DataLoaders and no process pools. The toolkit creates none: GigaAM's own `transcribe_longform` DataLoader is never used, and neither is UTMOSv2.
- **Expected commit per lane:** about 1 GB (torch + CUDA with 4 threads), plus the model being loaded. At load time this peaks at the state dict plus the fp32 model on the CPU: GigaAM about 5 GB, navai about 3–6 GB, CORE / LARGE about 2.6 GB. Most of it is freed after the move to the GPU. Add one chunk of audio. That is well under the 25 GB lane budget, even when the other lane trains Matcha.
- **Threads:** job.sbatch sets OMP / OPENBLAS / MKL to 4, which is enough.
- **VRAM.** It is not measured yet; the smoke records it. Expected: GigaAM a few GB at batch 1, navai fp32 batch 16 about 5–10 GB.
- **Speed.** [figures of the authors' ASR models removed in the public release] navai computes 30 s per clip whatever its length, so it is the slowest judge: roughly 1–2 s per batch of 16 on an A100 in fp32 (to be measured in the smoke).

## 6. Decisions to record in DECISIONS.md before any evaluation synthesis

PREREG section 7 asks for these. They are implementation choices, not changes to PREREG, and the code follows them now. They are written into DECISIONS.

### 1. Scoring normalization (`eval/textnorm.py`)

The same function is applied to the references (`text_norm`) and to every judge's raw output:
- Unicode whitespace and invisible characters are folded, then NFC.
- If the text contains Cyrillic, it goes through `cyr2lat`.
- `frontend.normalize` runs on the **cased** text, so `BBC`, `5 ta`, `XX asr` and Roman numerals are read like the references; this happens before lowercasing.
- An apostrophe stays after `o` / `g` or between two letters, and is removed at a word edge.
- Hyphens and dashes become spaces (`ota-ona` → `ota ona`, in references too).
- All other P* / S* characters are deleted, whitespace is collapsed and the text is lowercased.
- Leftover non-alphabet characters are kept, so they count as errors.

**This goes beyond PREREG 3**, which lists only lowercase, apostrophes, punctuation and whitespace. The `normalize` step also treats cased and lowercase text differently, so its effect depends on the judge. On cased Whisper output:
- a capital single letter can become a Roman-numeral ordinal (`X` → `o'ninchi`, `C` → `yuzinchi`);
- an all-caps word is spelled out letter by letter (`MEN` → `em e en`).

On any judge's output, a lone consonant becomes its letter name (`b` → `be`). References are lowercase `text_norm`, so they never take the cased branches. Letters of other scripts are dropped.

Record this as a PREREG 3 clarification or deviation. For the PREREG 7 sensitivity analysis, every row also stores `strict`. It uses `score_norm_strict`, the PREREG 3 list alone: the whitespace fold, cyr2lat for Cyrillic (a script mapping), apostrophes, hyphens to spaces, punctuation and symbols removed, lowercase. It does no `normalize` expansion. `summary.json` reports the corpus rates and the macro CER under both forms, and `decision.load_counts(form="strict")` gives the strict counts. Report the primary contrast under both.

### 2. Decoding per judge

All judges decode greedily.

| Judge | Batch | Precision | Notes |
|---|---|---|---|
| GigaAM | 1 | encoder under the upstream fp16 autocast on CUDA | CTC head and decoding on `enc.float()`; soundfile input, no ffmpeg; built directly from the pinned `modeling_gigaam.py`; clips over 199 s get `""` (rotary table of 5000 frames) |
| navai | fixed 16, padded with copies of the last clip | fp32 | `language="uz"`, `task="transcribe"`, `num_beams=1`, `do_sample=False`; shipped `no_repeat_ngram_size=4`, `max_length=448` (checked); the `normalizer.json` is not used; batch-partner independence at 16 checked by the smoke (section 2) |
| CORE char | 1 | bf16 autocast, as trained | ASR `normalize_hypothesis`; greedy, no LM decoding |
| LARGE char (selection) | 1 | bf16 autocast | the same |

The device and effective precision are part of each judge's recorded identity. A resume that differs is refused, and so is a comparison that mixes them (`load_counts`).

### 3. Short, long and failed outputs

- Clips shorter than 0.5 s are zero-padded to 0.5 s for every judge.
- Clips longer than 30 s go through navai's sequential long-form path at batch 1, not cut to 30 s.
- Clips longer than 199 s get `""` from GigaAM (`too_long_for_judge`, CER 1.0 for that judge).
- Empty, non-finite or unreadable files get the hypothesis `""` from every judge, which is CER 1.0 (PREREG 4). So do the PCM trace of NaN output (`nonfinite_pcm`) and outputs the synthesiser declared failed in its `synth.json` (`synth_failed`).
- Missing files that synth.json does not declare stop the scoring by default, since an incomplete synthesis is not a TTS failure. `--missing fail` scores them as failures.

### 4. Loudness

By default nothing is normalized: the judges hear the 16 kHz output as written. `--lufs -23` (pyloudnorm, gain only) is available.
- RQ3 systems share the data level (−23 LUFS) and the vocoder.
- Track C systems may differ, so decide this before scoring Track C.
- CORE normalizes each utterance internally; the GigaAM and Whisper log-mel features do not.

### 5. Batch composition

Batches are fixed by sorted id and never depend on durations or progress. `--batch-policy duration` exists for exploratory speed only.

### 6. Selection details

- **Validation loss.**
  - Matcha: `loss/val_epoch` at the largest step ≤ the checkpoint step (Matcha logs `loss/val` with `on_step` and `on_epoch`; the tag name is checked against real Lightning 2.6.6 TensorBoard files in `tests/test_recipes_integration.py`). Matcha validates at epoch end, so for a checkpoint written inside an epoch this is the previous epoch's value.
  - VITS: `loss/val` at the largest step ≤ the checkpoint step.
  - F5: `val_loss.json` at the exact step.
- **Candidates:** Matcha `step=*.ckpt`, complete VITS `checkpoint-N/` folders, F5 `step=*.pt`.
- **Vocoder:** `g_00200000` (D-025).
- **Selection set:** the frozen 50 ids and the frozen val manifest (refused otherwise).
- **CER:** computed with the same `score_norm` as the judges, not with prep's `to_asr_alphabet`. The only difference is that ʻ and ʼ are both `'` here. Declared synthesis failures count as CER 1.0.
- **Scheduling:** selection runs in its own job after training (section 3).

### 7. H4 interaction

The two contrasts share one sentence resample. In the two-level step, seed position k of the 2 h contrast is paired with seed position k of the full contrast.

### 8. Caveats for the paper (`docs/research/eval_notes.md` findings 5–7)

- All three judges saw USC audio, which matters for H4b.
- CORE shares architecture and data with the selection model LARGE.
- The commit that uploaded navai's weights says it was selected on a 4-domain test set that includes the FeruzaSpeech test split. This affects absolute numbers on our secondary test set only.

## 7. Not done here (open)

- **Matcha synth failure channel** (done at integration). `recipes/m4_matcha/synth.py` now checks emptiness and `np.isfinite` before the resample / write; a failed utterance writes no file and is listed in `synth.json` `failures` as `{"id", "reason"}`, as VITS does. `eval.select synth` accepts such declared failures (`done.json` `failed_ids`) and `eval.score` scores them as `synth_failed` (CER 1.0). The `nonfinite_pcm` guard stays as a second line of defence.
- **UTMOSv2** (exploratory; PREREG 5.4). Implemented in `eval.metrics54` (section 7.1), in its own env `envs/metrics`, with the pins of `docs/research/eval_notes.md` §5 (code `cc2700db`, weights `506474f2` and the fold sha256 values, backbones `facebook/wav2vec2-base` @ `0b5b8e86` and `timm/tf_efficientnetv2_s.in21k_ft_in1k` @ `ea9abc14`). It never reaches UTMOSv2's own download: the model is built with `pretrained=False` from a pre-filled hub cache and each fold is loaded from its verified file.
- **Other PREREG 5.4 metrics.** Duration ratio, MCD-DTW, log-F0 RMSE, V/UV error and ECAPA similarity: `eval.metrics54` (section 7.1); the cross-system tables, descriptive contrasts and per-category tables: `eval.metrics54_table`. RTF (GPU and CPU), peak VRAM and parameter counts of the synthesisers: `eval.perf54`, a clean-GPU job (section 7.1.9, D-053).
- **The GigaAM transformers route.** `AutoModel` with `trust_remote_code` is available as `loader="transformers"`, but it needs `pyannote.audio` installed, because transformers' import check also scans the function-local imports. The default direct loader does not need it.

### 7.1 PREREG 5.4 secondary metrics (`eval.metrics54`)

WER, SylER and the failure rate come from `eval.score` (`<set>_scores/summary.json`). `eval.metrics54` adds the other PREREG 5.4 rows for one system on one set per queue line, and `eval.metrics54_table` collects every folder. The full contract is in the module docstrings (`eval/metrics54.py`, `metrics54_world.py`, `metrics54_models.py`, `metrics54_download.py`, `metrics54_table.py`). Nothing here edits the frozen evaluation code (D-039 §2): `score.py`, `audio.py`, `metrics.py`, `textnorm.py`, `common.py`, `judges.py`, `stats.py`, `decision.py` and `eval.download` are only imported.

```
MP=envs/metrics/.venv/bin/python     # PREREG 5.4 metrics (uv-managed Python 3.12; section 7.1.1)
```

#### 7.1.1 Setup (login node, once)

```bash
bash envs/metrics/setup_env.sh > logs/envs_metrics_setup.log 2>&1      # then read check_env.json and build_ext.log
nohup $MP -m eval.metrics54_download --what utmosv2 backbones ecapa > logs/metrics54_download.log 2>&1 &
```
- **`envs/metrics/setup_env.sh`** builds the env in these steps:
  - uv-managed CPython 3.12, which has `Python.h`;
  - torch 2.14.1 / torchaudio 2.11.1 / torchvision 0.29.1 +cu132 from the PyTorch index;
  - `envs/metrics/requirements.in`: utmosv2 @ `cc2700db`, timm 1.0.25, librosa 0.11.0, speechbrain 1.1.2, transformers 5.21.0 and the rest;
  - pyworld 0.3.5 and pysptk 1.0.1, built with gcc / g++ from sha256-verified sdists against `build-constraints.txt`. The fallback, Cython 0.29.37 for pysptk only, is recorded in `build_ext.log` if it is used;
  - `check-env`, the lock file, and the CPU tests `tests/test_metrics54_*.py`.
- **`eval.metrics54_download`** fetches about 4.65 GB:
  - `models/metrics/utmosv2`: the 5 folds;
  - `models/metrics/ecapa`: `hyperparams.yaml`, `embedding_model.ckpt`, `config.json`, `README.md`;
  - the two backbones in the hub cache `models/metrics/hf_hub`, with `refs/main` written to the pinned commit.

  Every pinned sha256 must match, else no record is written. Every load checks the pins again; `--no-verify` compares the recorded values only.

#### 7.1.2 Commands

```
$MP -m eval.metrics54 run --device cuda --set tts_eval --wavs experiments/<sys>/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --out experiments/<sys>/eval/tts_eval_metrics54 --system <sys>
$MP -m eval.metrics54 run --device cuda --set feruza_test --wavs experiments/<sys>/eval/feruza_test --refs data/manifests/feruza_test.jsonl --gt-wavs data/processed/feruza/wav16k --out experiments/<sys>/eval/feruza_test_metrics54 --system <sys>
$MP -m eval.metrics54 run --device cuda --set feruza_test --wavs data/processed/feruza/wav16k --refs data/manifests/feruza_test.jsonl --gt-wavs data/processed/feruza/wav16k --out experiments/reference_audio/feruza_test_metrics54 --system ground_truth
$MP -m eval.metrics54 rate-ref --manifest data/manifests/feruza_train.jsonl --out experiments/metrics54/speaking_rate_feruza_train.json
$MP -m eval.metrics54 smoke --device cuda --n 8 --workers 6 --out experiments/metrics54_smoke/smoke.json
OMP_NUM_THREADS=4 nice -n 10 $MP -m eval.metrics54_table --out results/metrics54/metrics54_table.json [--per-category]
```
- **Default units:**
  - TTS-Eval: `dur utmos`;
  - FeruzaSpeech test: `dur world ecapa utmos`;
  - the ground truth (`--wavs` equal to `--gt-wavs`): `dur utmos ecapa`. `world` is refused there.

  `--metrics` chooses other units. `world` and `ecapa` need `--gt-wavs` and `--set feruza_test`.
- **`--scores auto`** (the default) requires the eval.score folder `<out>/../<set>_scores` with the same `refs_sha256`, `lufs` and audio fingerprint (L1). `--scores none` skips the check, and the skip is recorded. So `--lufs` must equal the scoring run's value.
- **Workers:** `--workers 6 --threads-per-worker 2` by default, at most 8 workers. `--workers 0` is a strict single-process run.
- **UTMOS:** `--utmos-folds 0 1 2 3 4 --utmos-reps 1` by default.
- **`--rate-ref`** defaults to the file above. If it is absent, the rate-normalised ratios are null and the summary says so.
- `--missing`, `--synth-json`, `--ids`, `--ref-field` and `--no-verify` work as in eval.score.
- **Exit codes:** 0 ok, 1 EvalError, 143 SIGTERM.

#### 7.1.3 Outputs

`<out>/rows.jsonl` has one row per (metric, id); UTMOS has one per (`utmos_f<k>`, id). Every row has `id`, `metric`, `audio_failure` and `audio_flags`. Rows hold no timestamps and no text.

| metric | fields |
|---|---|
| `dur` | `duration_s`, `duration_trim_s`, `trim_span`, `ref_chars`, `ref_syls`, `ref_words`; FeruzaSpeech test also `gt_duration_s`, `gt_duration_trim_s` |
| `world` | `mcd_db`, `logf0_rmse`, `logf0_rmse_cents`, `vuv_error`, `n_frames` [N, M], `n_path`, `n_both_voiced`, `n_vuv_mismatch`, `n_voiced`, `sum_dist`, `sum_sq_dlogf0`, `flags` (`no_voiced_overlap`, `too_long_for_dtw`, `world_error=<Class>`) |
| `ecapa` | `cos_same`, `cos_cyclic`, `cos_centroid_loo`, `emb_norm`, `flags` (`self` in the ground-truth run) |
| `utmos_f<k>` | `fold`, `mos` (mean over reps), `reps`, `seeds` |

For an audio failure the system-side values are null. The reference counts and the ground-truth durations stay.

- **`config.json`** holds what the rows depend on:
  - the references and their field, the loudness and missing rules;
  - the code and scoring-code hashes;
  - the audio fingerprints of the outputs and of the ground truth, and the scores check;
  - per unit, the settings and the identity recorded at the first load: weights, device type, effective precision and library versions.
- **`summary.json`** is rebuilt from config + rows at the end of every run. It has the audio failure counts, the duration statistics, UTMOS mean / sd / median / per-fold means, the WORLD and ECAPA statistics, unit info, and the sessions (load time, items/s, peak VRAM, lane VmData peak, workers).
- **`results/metrics54/metrics54_table.json`** holds numbers and id hashes only. It is the only file to commit, after the RUNBOOK §7 privacy scan.

**Resume and refusals** follow eval.score:
- Done (metric, id) rows are kept, and a unit with nothing pending loads nothing. Values never depend on order, chunking or workers.
- A rerun needs a new `--out` when any of these changed: the set, the references, the loudness or missing rule, the metrics54 version, the code or scoring hashes, the ground truth or its fingerprint, a unit's settings or a unit's identity. Changed audio raises `AudioChanged`.
- New units are merged in. UTMOS folds outside the recorded ones are refused.
- `<out>/.metrics54.lock` keeps one writer per folder. A lock left by a dead pid on the same host is taken over.

#### 7.1.4 Metric definitions (summary)

- **Failures (D3).** Outputs that eval.score never gives to a judge (missing / empty / nonfinite / unreadable / nonfinite_pcm / synth_failed) are counted, never measured. Silent outputs are measured: trimmed duration 0, flag `silent`.
- **Durations (D1, D2).** `d_trim` is the `prep.audio.trim_span` span with the AudioConfig defaults, the rule prep applied to the ground truth. It is applied identically on both sides.
  - FeruzaSpeech test: ratio = Σ d_trim(syn) / Σ d_trim(gt) (primary), plus the geometric mean, median, p05 / p95, outlier share (r < 0.8 or > 1.25), zero count and the raw-file variant.
  - Both sets: the rate-normalised ratio Σ d_trim / Σ (ref_chars / ρ_chars), with ρ_chars = Σ ref_chars / Σ d_trim over the full FeruzaSpeech train split (`rate-ref`). `ref_chars` is the CER denominator, spaces included. The syllable variant is a sensitivity check. The same is computed on FeruzaSpeech test and on the ground truth, as calibration.
  - Caveats: F5 durations follow the A-string byte rule (D-006 / D-F5-5). TTS-Eval categories may have another natural rate, so 1.0 is a common reference, not a ground truth.
- **UTMOSv2 (U1–U3).**
  - fusion_stage3, 5 folds × 1 seeded random crop per id, equal-weight mean over folds;
  - `predict_dataset="sarulab"`, `remove_silent_section=False`, batch 1 under the upstream CUDA fp16 autocast;
  - the seed of an item is `int(sha256("metrics54|utmosv2|fold{f}|rep{r}|{id}")[:8], 16)`.

  The items are exactly what `predict(data=wave)` builds. The smoke checks this against upstream `predict` within 1e-4.
- **WORLD (W1–W3).**
  - Analysis: Harvest 71–800 Hz at 5 ms, CheapTrick fft 1024, `sp2mc` order 24 / α 0.42 on int16-scaled audio.
  - MCD over c1..c24 on an exact DTW path: steps (1,0), (0,1), (1,1), unit weights, ties diagonal > up > left. c0 is excluded, so system gain does not enter.
  - log-F0 RMSE over path pairs voiced on both sides, and V/UV error on the same path.
  - No VAD and no trimming. The per-utterance mean is primary; pooled frame-weighted values are secondary.
  - The DTW keeps two rows of the accumulated cost and one uint8 step per cell (the same path as a full float64 matrix). Pairs above 64 M cells (64 MB; a T s clip has 200 T + 1 frames, so 40 s × 40 s, or a 20 s recording against an 80 s output) get null values (`too_long_for_dtw`); they are counted in the summary (`n_too_long`).

  **These numbers are not directly comparable with ESPnet / VERSA MCD values**, which include c0 and use fastdtw and other frame / order settings. Say so in the paper.
- **ECAPA (S1).** `speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d0`, `encode_batch(wave, normalize=False)`, cosine in float64.
  - Precision: fp32, but PyTorch's default `cudnn.allow_tf32 = True` lets the convolutions use TF32 on the A100; the identity records this (`effective_precision` `fp32_cudnn_tf32`).
  - Primary: the same sentence (`cos_same`).
  - Baselines: the next id's ground truth (`cos_cyclic`) and the leave-one-out centroid of the normalised ground-truth embeddings (`cos_centroid_loo`).

  The model is trained on VoxCeleb and is not Uzbek-specific. A different-voice system (MMS zero-shot) is expected to score low.

#### 7.1.5 Processes, memory, runtime (D-023)

- **Processes.** One main process per lane. `--workers W` persistent spawned workers build the UTMOS spectrograms (DataLoader, `--threads-per-worker` BLAS threads each) and run the WORLD analyses (ProcessPoolExecutor, 1 thread each). There is no fork, and workers ignore SIGTERM. Children get their thread count from the environment, which is set only while they are spawned.
- **Estimates on an A100 lane at W = 6:**
  - time: TTS-Eval about 10–14 min, FeruzaSpeech test about 3–5 min per system;
  - lane commit: about 10–12 GiB (main about 3 GB at the first build, plus W × 1.0–1.5 GB);
  - /dev/shm: at most W × 2 × 25 MB.

  The GPU is mostly idle, because the work is CPU-bound.
- **Fallback** if the smoke's lane VmData peak is over budget: `--workers 0 --utmos-folds 0`. The table refuses to mix folders with other settings.

#### 7.1.6 Smoke (`queues/metrics54_smoke`, `--time 0-01:00:00`)

`smoke` uses the first n sorted ids of `feruza_test.jsonl` (ids only) and synthetic signals (1 s tone, noise, 2 s silence, 0.3 s tone). It writes numbers only:
- **Environment:** versions, identities, load times and VRAM per unit; lane memory sampled every 2 s.
- **UTMOS:**
  - fidelity against upstream `predict` (≤ 1e-4), repeat determinism, the workers-0 loop equal to the fidelity loop, and the fold-0 values of the workers-W loop (items built in spawned workers with their own thread count) against the fidelity loop: `identical_to_fidelity_loop` and `fold0_max_abs_diff_vs_fidelity_loop` (check `utmos_workers_match`: ≤ 1e-4);
  - per-fold means;
  - the `remove_silent_section` True − False difference with the heuristic really applied to the item, and the same difference through upstream `predict` (see U2 in 7.1.8);
  - the share of samples the heuristic removes;
  - items/s at workers 0 and at W.
- **ECAPA:** the ground-truth off-diagonal cosine, the cosine to tone and noise, repeat determinism, time per clip.
- **WORLD:** MCD(x, x) = 0, MCD(0.5 x, x) < 0.05 dB, MCD at 30 dB noise, median F0 and voiced share, seconds per audio second, and the DTW time for the longest clip against a 1.5× stretched copy.
- **Durations:** raw against trimmed ground-truth durations.

It exits 1 if the fidelity, determinism, workers or gain checks fail.

#### 7.1.7 Cluster plan

1. Login node: sync code only, then `setup_env.sh` and the download (section 7.1.1).
2. DECISIONS gate: the pins, the decisions of 7.1.8 with the smoke numbers, the worker count from the lane VmData peak, the system-name rule and the contrast keys.
3. `queues/metrics54_smoke`:
   - lane 0: `smoke --n 8 --workers 6`;
   - lane 1: `smoke --n 8 --workers 8 --out experiments/metrics54_smoke/smoke_w8.json`.
4. `queues/metrics54a`, `--time 0-08:00:00`:
   - lane 0 starts with `rate-ref`, lane 1 with the ground truth;
   - the 23 evaluated systems are split evenly, H3 first, with the B / C seeds swapped across lanes;
   - each system gets a TTS-Eval line and a FeruzaSpeech test line.

   Later systems go to a new queue with the same line form: H2 (`m3_vits_scratch_s1`, `m5_mms_ft_s1`), H4b (`*_init-usc`), and Track C after its loudness decision and CER scoring.
5. Login node: `eval.metrics54_table`, the RUNBOOK §7 privacy scan, then commit `results/metrics54/*.json` only.

#### 7.1.8 Decisions (implementer's choices; recorded in DECISIONS)

| # | Choice made in the code | Why |
|---|---|---|
| E1 | New `envs/metrics` (uv-managed CPython 3.12). `envs/eval` is not touched. | `envs/eval` is frozen by D-039 §2. `/usr/bin/python3.12` has no `Python.h`, so pyworld / pysptk cannot be built there. |
| U1 | UTMOSv2 5 folds × 1 seeded random crop, equal-weight mean. `--utmos-folds` and `--utmos-reps` change it. Per-fold rows are always stored, so fold-0-only numbers stay available. | The paper's 5 × 5 costs about 5× more CPU (about 12 h on both lanes). The fold ensemble is kept, and crop noise averages out over 1000 sentences. |
| U2 | `remove_silent_section=False`. | This is the paper / VMC setting. The heuristic (`audio < 0.1`) depends on loudness and can empty a quiet clip. **Finding:** at `cc2700db`, `predict(remove_silent_section=...)` restores the flag before its DataLoader reads the items, because the dataset reads it lazily in `__getitem__`. So the argument has no effect there, and upstream's effective default is also "off". The smoke records both the upstream difference (expected 0) and the difference with the heuristic really applied. |
| U3 | Per-item seed `sha256("metrics54\|utmosv2\|fold{f}\|rep{r}\|{id}")[:8]`. | Values do not depend on order, resume or workers. |
| P1 | `--workers 6` spawned persistent workers, 2 BLAS threads each (WORLD workers 1), as a measured exception to "one process per lane". Fallback `--workers 0 --utmos-folds 0`. | About 3–4 h per lane instead of about 19 h. The smoke measures the lane VmData peak at 6 and 8 workers. |
| W1–W3 | Harvest 71–800 Hz / 5 ms, CheapTrick fft 1024, `sp2mc` 24 / 0.42, c0 excluded, exact DTW on c1..c24, no VAD or trimming, F0 and V/UV on the same path, per-utterance mean primary. | The ESPnet / VERSA analysis chain, with a gain-independent distance and an exact alignment. Not directly comparable with their MCD values (paper note). |
| D1–D3 | FeruzaSpeech test: the corpus ratio of trimmed spans against the recording (primary), with geometric mean, median, p05 / p95 and outlier share. TTS-Eval: the rate-normalised ratio against the full-train characters per second, with syllables as a sensitivity check. Audio failures are excluded and counted; silent outputs are included as zero. | Same speaker and sentence on FeruzaSpeech test; TTS-Eval has no recordings. |
| S1 | ECAPA `speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d0`, `encode_batch(normalize=False)`, same-sentence cosine primary, cyclic and leave-one-out centroid baselines. | ESPnet `evaluate_secs.py` uses this model. The ground-truth run gives the "same speaker, other sentence" reference. |
| L1 | `--lufs` must equal the system's eval.score `lufs`. A run without a matching `<set>_scores` folder is refused unless `--scores none`. | Applies the D-039 §4 Track C rule automatically. |
| T1 | The table includes the descriptive, unregistered paired contrasts (rq3, h3a, rq3_10h, rq3_2h, h3f5, the h4 interaction) on the 5.4 metrics, with `metrics54\|<analysis>\|<set>\|<metric>` keys. They are on by default (`--no-contrasts` turns them off). Per-category TTS-Eval tables come with `--per-category`. | To be fixed in DECISIONS before the table runs. No decision rule is attached. |
| T2 | System names: `^(?P<base>.+?)_s(?P<seed>\d+)(?P<tail>(_.+)?)$`, base = base + tail (D-039 §7 names; `_init-usc` stays in the base). | One rule for Matcha, F5, H2, H4b and Track C. |
| R1 | Scheduling: run `metrics54_smoke` and `metrics54a` (about 5 h) before `train2` if `train2` has not started; otherwise as a D-032 overlap step in the train2 job with `--workers 4`, by a separate decision. The D-038 relaxed check (`UZTTS_FOREIGN_GPU_OK_MIB=8192`) is acceptable for both, because no reported value depends on speed; the smoke's items/s and VRAM are then marked as shared-GPU numbers. | D-043 puts PREREG 5.4 first; D-044 §5 blocks other jobs while train2 runs. |
| R2 | Documentation lives here (eval/README.md section 7.1) and in the module docstrings. There is no separate METRICS54.md. | Only section 7 was open for editing. |
| R3 | RTF / peak VRAM / parameter count: a later job under the strict `check_free` (no `UZTTS_FOREIGN_GPU_OK_MIB`), single lane, `--time 0-03:00:00`, with a frozen sentence list `data/tts_eval/perf54_ids.txt`: 10 ids per TTS-Eval category, the first 10 by sorted id among those every system can synthesise within F5's 30 s. Its sha256 goes into DECISIONS before measuring. | Section 7.1.9. |

#### 7.1.9 RTF, peak VRAM, parameter count (`eval/perf54.py`, D-053)

Implemented in `eval/perf54.py` (module docstring = the full protocol; tests `tests/test_perf54.py`). The design below was written first; D-053 records the frozen lists (`perf54_ids.txt` sha256 `ab607854…`, `perf54_warmup_ids.txt` `4e7b3f7e…`) and the deviations: CPU runs added (TOPSHIRIQ 10.2; 11 ids, one per category, 1 warm-up, 1 pass, 8 threads, fp32), 11 warm-up sentences (one per category) instead of 10, `--time 0-06:00:00`, the table via `python -m eval.perf54 table` (same output file), the timed region ending in host memory (the device-to-host copy inside, as in the evaluation), and OmniVoice's frontend and F5's char -> id lookup inside the region (their APIs take text / characters). A run enters the table only if it passes every gate (`run_gates`: clean GPU, no foreign CPU time on its cores, pinned threads, and on the GPU outputs equal to the evaluation's wavs); invalid runs are measured again by resubmitting the queue under a new tag.

The design as first written:

This is a later clean-GPU job (strict check, single lane).
- **Adapters.** One adapter per recipe calls the recipe's own in-process synthesis inside the recipe env: Matcha with 10 ODE steps and `g_00200000`; VITS / MMS; F5 with 32 NFE and fixed durations.
- **Timing.** After loading and 10 warm-up sentences, each sentence is timed from token ids to the native-rate waveform on the GPU, vocoder included, with `torch.cuda.synchronize()` on both ends. The frontend, resampling and I/O are timed separately.
  - RTF = Σ time / Σ native output duration, plus the median per-sentence RTF.
  - Three passes; the median pass is reported.
- **Peak VRAM** after `reset_peak_memory_stats()` over the timed passes, plus the static memory after load. Any foreign process in `nvidia-smi --query-compute-apps` marks the line `contaminated` and fails it.
- **Parameters:** inference modules and all checkpoint modules, with dtype.
- `eval.metrics54_table --perf` would write `results/metrics54/perf_table.json`.
