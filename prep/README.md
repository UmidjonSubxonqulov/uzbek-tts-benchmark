# prep/: data pipeline (FeruzaSpeech + USC supplement)

Implements CONTRACTS section 3 (spec section 6). Two entry points:

- `python -m prep.feruza`: FeruzaSpeech, the main dataset;
- `python -m prep.usc`: the USC supplement for RQ4b pre-training (CONTRACTS 3.5, D-016; lower priority).

The ASR model and text normalizer come from `third_party/asr_ctc/`. That folder holds copies of code from the authors' CTC ASR code base, with provenance in its `NOTICE.md`. The ASR folder itself (the folder of the authors' ASR code and models) is only read. The commands below call it `$ASR_ROOT`: the queue lines hold this text and the job shell expands it, so run `export ASR_ROOT=<folder>` in the shell that submits the queue. When `--asr-src` / `--asr-root` are not given, the pipelines take the folder from the environment variable `UZTTS_ASR_ROOT`. Set both to the same folder.

| Module | Content |
|---|---|
| `common.py` | Done-markers, resumable sharded multiprocessing (`sharded_map`), JSONL, sha256, stats helpers |
| `audio.py` | Clipping fraction, silence trim, -23 LUFS + peak guard, WADA-SNR, PCM16 WAV, soxr VHQ resampling |
| `textunits.py` | Sentence/clause units, frontend wrapper (lazy import), `text_norm` to the ASR CHAR alphabet |
| `align.py` | CTC forced alignment (torchaudio `forced_align`, numpy Viterbi fallback), cut planning |
| `asr.py` | Model loading via `third_party/asr_ctc`, duration batching with OOM split, CER |
| `filters.py` | Segment filters, exact duplicates, char 4-gram near-duplicates (exact prefix-filter join) |
| `splits.py` | Seeded test/val picks, nested subsets, split invariants (`check_splits`) |
| `feruza.py`, `usc.py` | The two pipelines and their CLIs |

## 1. Environment (cluster login node, once)

```bash
cd $ROOT
export UV_CACHE_DIR=$HOME/.cache/uv
[ -x envs/data/.venv/bin/python ] || uv venv -p 3.12 envs/data/.venv
uv pip install -p envs/data/.venv/bin/python --index-url https://download.pytorch.org/whl/cu132 \
    torch==2.14.1 torchaudio==2.11.1
uv pip install -p envs/data/.venv/bin/python -r envs/data/requirements.in
uv pip freeze -p envs/data/.venv/bin/python > envs/data/requirements.lock
envs/data/.venv/bin/python -m pytest tests/test_prep_text.py tests/test_prep_splits.py tests/test_prep_audio.py \
    tests/test_prep_align.py tests/test_prep_asr.py tests/test_prep_pipeline.py -q      # CPU only, about 10 s
```

`tools/setup/setup_round1.sh` already did the two torch/transformers installs. The second `uv pip install` adds the rest. It keeps the `+cu132` builds, because `torch==2.14.1` matches `2.14.1+cu132`.

## 2. Cluster run (one Slurm job, two lanes)

Preconditions:
- The FeruzaSpeech download (`tools/download_feruza.sh`, D-018) has finished into `data/raw/feruzaspeech/`. The inventory step stops if a TSV row has no audio file.
- `frontend/translit.py` and `frontend/normalize.py` exist; the text step needs them.

Queue files, run from the repo root by `tools/cluster/job.sbatch`. The two lanes share the job's 48 CPUs: 32 workers for FeruzaSpeech and 14 for USC.

`queues/prep/gpu0.txt` (FeruzaSpeech):
```bash
# FeruzaSpeech data pipeline (prep/README.md section 2)
envs/data/.venv/bin/python -m prep.feruza --root . --steps copy_asr --asr-src $ASR_ROOT/experiments/large_char_s1
envs/data/.venv/bin/python -m prep.feruza --root . --steps inventory,text,audio --workers 32
envs/data/.venv/bin/python -m prep.feruza --root . --steps align,asr --device cuda --workers 32
envs/data/.venv/bin/python -m prep.feruza --root . --steps filter,split,resample --workers 32
```

`queues/prep/gpu1.txt` (USC):
```bash
# USC supplement (prep/README.md section 2); copy_asr again so this lane never waits for the model
envs/data/.venv/bin/python -m prep.feruza --root . --steps copy_asr --asr-src $ASR_ROOT/experiments/large_char_s1
envs/data/.venv/bin/python -m prep.usc --root . --asr-root $ASR_ROOT --steps copy,audio --workers 14
envs/data/.venv/bin/python -m prep.usc --root . --asr-root $ASR_ROOT --steps asr --device cuda
envs/data/.venv/bin/python -m prep.usc --root . --asr-root $ASR_ROOT --steps filter,resample --workers 14 --wait-feruza-filter 14400
```

Submit, watch, and stop if needed (`tools/cluster/README.md`):
```bash
bash tools/cluster/submit.sh prep queues/prep --time 0-06:00:00 --dry-run
bash tools/cluster/submit.sh prep queues/prep --time 0-06:00:00
bash tools/cluster/status.sh prep
bash tools/cluster/stop.sh            # only if needed; a later submit resumes
```

Notes on the queue:
- **`copy_asr` in both lanes is safe.** The step holds an exclusive `flock` on `state/prep/feruza/copy_asr.lock` (`flock` is already in use on the same filesystem). The second lane waits, typically under a minute, and then finds every file verified. While it holds the lock, a lane deletes temporary files that an interrupted copy left in the model folder; they would otherwise spoil the tokenizer folder hash. Each file is copied to a pid-named temporary file, checked by sha256 and renamed atomically.
- **The USC filter waits for FeruzaSpeech.** USC `filter` drops USC texts that match a FeruzaSpeech dev/test text. It waits up to 4 h for `state/prep/feruza/filter.done.json` and then fails the lane line. A later submit reruns only that line.
  - To run USC without FeruzaSpeech, pass `--skip-feruza-check`. The stats then record that the check was skipped.
- **FeruzaSpeech only.** Leave `gpu1.txt` empty, or use one line: `envs/data/.venv/bin/python -m prep.feruza --root . --steps all --device cuda --workers 32` (with `UZTTS_ASR_ROOT` set, or add `--asr-src $ASR_ROOT/experiments/large_char_s1`).

Expected runtime and resources. The CPU numbers scale from laptop measurements: the audio chain takes 3 ms for a 4 s clip and 15 ms for a 16 s clip; soxr VHQ to 22.05 + 24 kHz takes 2 ms and 6 ms; torchaudio `forced_align` takes 28 ms for a 51 s row after a one-time 1 s warm-up. The GPU numbers are estimates and have not been measured on the A100.

| Step | Resource | Expected time | Notes |
|---|---|---|---|
| feruza `copy_asr` | disk | < 1 min | 1.26 GB copy + sha256 |
| feruza `inventory` | 32 CPU, disk | 1-3 min | sha256 of ~13.3k raw files (6.8 GB) |
| feruza `text` | 32 CPU | < 1 min | 12991 rows; frontend calls per row, sentence and clause |
| feruza `audio` | 32 CPU, disk | 1-3 min | 59.1 h of audio |
| feruza `align` | 1 GPU + 32 CPU | 5-15 min | 2606 rows > 20 s by TSV duration (16.9 h); bf16 XLS-R 300M |
| feruza `asr` | 1 GPU | 5-15 min | at most 59.1 h of final segments |
| feruza `filter`, `split` | 1 CPU | < 1 min | |
| feruza `resample` | 32 CPU | 1-3 min | 22.05 + 24 kHz copies |
| usc `copy`, `audio` | 14 CPU, disk | 10-30 min | 100171 FLAC files, 95.5 h |
| usc `asr` | 1 GPU | 10-20 min | items of 1-15 s only |
| usc `filter`, `resample` | 14 CPU | 2-5 min | |

- **GPU memory.** Batches hold at most `--batch-seconds 600` padded seconds (default) and at most 64 items. That is well below 80 GB in bf16. A batch that runs out of memory is split in halves, down to single items. The retry runs after the exception handler has finished, once the failed batch's tensors are freed and the CUDA cache is emptied.
- **Precision.** `--precision auto` gives bf16 on CUDA (the model's training precision) and fp32 on CPU.
- **Time limit.** The whole job needs about 1-2 h; `--time 0-06:00:00` leaves margin.

## 3. Steps, resuming and redoing

`prep.feruza` steps, in the order `--steps all` runs them:

| Step | What it does |
|---|---|
| `inventory` | TSV rows (QUOTE_NONE) and audio checks: the file exists and is 16 kHz mono. Writes the sha256 of every file under the dataset root (without the HF `.cache/`) to `data/raw/feruzaspeech.sha256`, in sha256sum format, paths relative to the dataset root, C byte order. Verify with `cd data/raw/feruzaspeech && sha256sum -c ../feruzaspeech.sha256`. A missing or non-16 kHz-mono file stops the step unless `--allow-bad-audio` is given. |
| `text` | Sentence/clause units of `text_cyrillic` (section 5); `cyr2lat` and `normalize_with_flags` per unit and per row. |
| `audio` | Clipping fraction, trim (100 ms margins), -23 LUFS with the -1 dBFS peak guard, WADA-SNR. A row of at most 20 s after the trim becomes `wav16k/fz_<split>_<stem>_0.wav`; a longer row goes to `align`. |
| `copy_asr` | `best_model.pt` (sha256 against `best.json`), `best.json`, `run_manifest.json`, `run.yaml`, `done.json`, `tokenizer/` (dir sha256 against `run_manifest.json`) and the XLS-R `config.json` of the pinned revision from the ASR HF cache. All go to `models/asr/large_char_s1/`, with `COPY.json`. Loading then needs no network: `Wav2Vec2ForCTC(config)`, then a strict `load_state_dict`. |
| `align` | GPU. Log-probs of the trimmed long rows; forced alignment of the clause-unit text in the ASR alphabet; cut planning (CONTRACTS 3.2 step 4). Pieces go through the audio chain again. |
| `asr` | GPU. Greedy CTC CER of every final segment against `text_norm` in the ASR alphabet. |
| `filter` | Filters, duplicates, train-vs-eval near-duplicates. Writes `feruza_rejected.jsonl` and `feruza_review.jsonl`; 30 seeded `listen` picks are marked for the listening check of spec 6.1.4. |
| `split` | Seed 20261126. test 200, val round(0.02 n_train), nested `train_2h` ⊂ `train_10h` ⊂ `train`. `check_splits` asserts that the sets are disjoint and nested, and that every piece of one original recording is on one side. Writes the manifests, `feruza_ids.txt` and `feruza_stats.json`. |
| `resample` | 22050 and 24000 Hz PCM16 copies of every manifest item. |

- **Done-markers.** A finished step writes `state/prep/<dataset>/<step>.done.json`, with its settings hash and summary. The next run skips it.
- **Interrupted steps.** Long steps work in shards: `data/processed/<dataset>/work/<step>/shard_XXXXX.jsonl`, each written atomically. An interrupted step continues with the missing shards.
  - If the settings changed in between, `<step>.started.json` shows it and the partial shards are discarded.
  - Leftover temporary files (`*.tmp<pid>*`, `*.partial*`) are deleted when the step starts again.
- **Changed settings.** A done step whose settings differ from the current ones raises `step X is done with other settings; rerun it with --redo X`.
- **`--redo`.** `--redo X` clears X and every step downstream of it. Example, after the listening check, a stricter CER threshold:
  `envs/data/.venv/bin/python -m prep.feruza --root . --steps filter,split,resample --redo filter --max-cer 0.12 --workers 32`.
- **Frontend changes.** The text step's settings hash includes the sha256 of `frontend/translit.py` and `frontend/normalize.py`. If the frontend changes, rerun with `--redo text`.
- **Logs.** Logs carry counts only, never transcript text.

## 4. Outputs and git (licence)

| Output | Content | Git |
|---|---|---|
| `data/processed/feruza/{wav16k,wav22k,wav24k}/<id>.wav` | Mono PCM16 audio | no |
| `data/manifests/feruza_{train,val,test,test_rest,dev_rest,train_2h,train_10h}.jsonl` | CONTRACTS 3.3 schema, fixed key order | **no** (transcripts) |
| `data/manifests/feruza_rejected.jsonl` | Manifest fields + `reasons` (+ `duplicate_of`, `detail`) | **no** |
| `data/manifests/feruza_review.jsonl` | CER > 0.15 items: `asr_ref`, `asr_hyp`, `listen` | **no** |
| `data/manifests/feruza_ids.txt` | Lines `<split>\t<id>` | yes |
| `data/manifests/feruza_stats.json` | Counts, hours, histograms, distributions, thresholds, seeds; no text | yes |
| `data/raw/feruzaspeech.sha256` | Raw file checksums | yes (D-018) |
| `data/manifests/usc_pretrain.jsonl`, `usc_rejected.jsonl`, `usc_stats.json` | USC (CC BY 4.0) | allowed, as we read the licence |
| `models/asr/large_char_s1/` | The copied ASR model | no |

**Reasons** in `reasons`:

| Stage | Reasons |
|---|---|
| Before the ASR check | `missing_audio`, `bad_format`, `silent`, `text_error`, `no_text`, `align_failed`, `too_long`, `too_short`; USC only: `sha256_mismatch` |
| Filters | `duration_short`, `duration_long`, `clipping`, `low_snr`, `asr_cer`, `asr_missing`, `empty_text`; USC only: `text_oov` |
| Duplicates | `duplicate_text`, `eval_duplicate`, `eval_near_duplicate`; USC only: `feruza_eval_duplicate` |

- `too_long` covers a piece still over 20 s after cutting, and a row with one unit that cannot be cut.
- `too_short` is a piece under 1 s that could not be merged.

**Flags** in `flags` (they never reject):
- `peak_limited`, `loudness_unmeasured`, `pcm_clipped`;
- `duration_mismatch_tsv`;
- `clause_cut`, `merged_short`, `cut_not_silent`;
- `asr_dropped_chars`: characters of `text_norm` outside the ASR alphabet were dropped from the CER reference.

`text_flags` comes from `frontend.normalize.normalize_with_flags`.

## 5. Text units and the ASR alphabet

- **Sentences.** A sentence ends at a run of `. ? ! …`, together with any closing quotes or brackets. The run is a boundary only when two things hold:
  - whitespace follows, and the next letter (after dashes and opening quotes) is not lowercase. So `«Ҳа!» — деди у.` stays one sentence.
  - it is not a single `.` after a one-letter capital, which would be an initial.
- **Clauses.** The fallback units split after `, ; :` followed by whitespace, so `2,5` and `14:30` stay whole (CONTRACTS 3.2 step 2).
  - `--clause-dashes` (off by default; not in the contract) also splits at a dash (`—`, `–`, or a spaced `-`) with text on both sides. Turning it on needs `--redo text`; the text step's settings hash records the clause rule.
  - Effect on the long train rows (table below): 17 more rows (0.11 h) get a clause cut candidate, and the train text has 2.9 % more clause units. It matters only if CONTRACTS 3.2 step 2 is amended to allow it.
- **Unit text.** Each unit goes through `cyr2lat` and the frontend normalizer.
- **Piece text.** A piece's `text_raw`, `text_lat` and `text_norm` are its units joined with a space; whole sentences use their sentence-level text. `text_latin_official` is set only in two cases:
  - the official Latin splits into as many sentences as the Cyrillic and the piece consists of whole sentences;
  - the piece is the whole row.
  A piece cut at a clause boundary gets null.
- **CER reference.** `text_norm` goes through the copied ASR normalizer steps (`third_party/asr_ctc/normalize.py`):
  - apostrophe after `o`/`g` → `ʻ` U+02BB; between letters → `ʼ` U+02BC; at a word edge it is removed;
  - lowercase; hyphens → space; punctuation removed.
  Characters still outside `a-z ʻ ʼ` are deleted and counted (`asr_dropped`).

Development check on the read-only text copies with the real frontend (train TSV durations, before the trim; counts only):

| Long train rows (> 20 s) | Rows | Hours | With `--clause-dashes` |
|---|---|---|---|
| ≥ 2 sentences | 1124 | 7.25 | 1124 (7.25 h) |
| One sentence with ≥ 2 clauses (clause fallback) | 808 | 5.37 | 825 (5.48 h) |
| No cut candidate (dropped unless the trim brings them to ≤ 20 s) | 331 | 2.09 | 314 (1.98 h) |
| **All** | **2263** | **14.7** | |

- **Sentence counts.** A plain split at `[.?!]` + space finds 1144 rows with ≥ 2 sentences. The two rules above (lowercase continuation, initials) remove 20 of them. The 1063 quoted in the task brief came from some other count.
- **Official Latin.** It has the same sentence count as the Cyrillic in 11443/11444 train rows, 648/648 dev rows and 899/899 test rows.

## 6. Cut position (proposal for CONTRACTS 3.2 step 4)

The default `--cut-at midpoint` cuts at the midpoint of the CTC inter-word gap, as the contract says. `--cut-at quietest` cuts at the centre of the quietest 50 ms window inside the same gap instead.

Either way, every cut is checked. If the 50 ms window around it is not at least 35 dB below the row's loudest frame, the cut gets the `cut_not_silent` flag. The `align` summary counts the flagged pieces (`cut_not_silent_pieces` in `feruza_stats.json` → `align`).

Measurement, 2026-11-27:
- **Data.** The first 25 FLEURS test clips of the ASR project, with the LARGE char model on the laptop CPU in fp32. There were 86 CTC gaps of at least 0.15 s.
- **Results:**

| Measure | midpoint | quietest |
|---|---|---|
| Cut windows ≥ 35 dB below the loudest frame | 57/86 | 76/86 |
| Cut windows ≥ 40 dB below the loudest frame | 40/86 | 61/86 |
| Median window level | -39.3 dB | -45.7 dB |

- **Offset.** The quietest window lies a median 67 ms after the midpoint (p10 +2 ms, p90 +202 ms).
- **Why.** CTC character spikes come early in the final word, so the gap midpoint can fall in that word's tail.

**Proposal:** allow "the quietest 50 ms inside the inter-word gap" in CONTRACTS 3.2 step 4. Base the decision on `cut_not_silent_pieces` of the FeruzaSpeech run, because FLEURS (many speakers, read news) is only a proxy for one professional reader. Switching needs `--cut-at quietest --redo align`, and the steps downstream rerun.

## 7. USC supplement (`prep.usc`)

| Step | What it does |
|---|---|
| `copy` | Rows of at least 1 s of the ASR project's `data/manifests/usc_train.norm.jsonl`. The FLAC files go to `data/processed/usc/raw16k/`. Each copy must be 16 kHz mono, and the sha256 of its decoded int16 PCM samples must equal `audio_sha256`. The ASR project hashes the samples, not the FLAC bytes (`src/data/manifest.py`, `src/data/convert.py`). If more than `--max-copy-problems` (default 0.01) of the rows are missing, unreadable or mismatching, the step stops instead of producing a near-empty USC set. |
| `audio` | The FeruzaSpeech chain. Writes `data/processed/usc/wav16k/<id>.wav`. |
| `asr` | GPU. CER of the same LARGE char model, only for items of 1-15 s. |
| `filter` | Duration 1-15 s, clipping, SNR, CER, and the FeruzaSpeech eval-text check. Writes `data/manifests/usc_pretrain.jsonl`, `usc_rejected.jsonl` and `usc_stats.json`. |
| `resample` | 22050 Hz copies in `data/processed/usc/wav22k/`. |

- **Records.** The schema is FeruzaSpeech's, with `speaker` = the USC speaker id, `source` = `USC`, `license` = `CC-BY-4.0` and `audio_24k` = null.
- **Text.** `text_norm` is the ASR `text_norm` with `ʻ ʼ` turned into ASCII `'`.
- **Tokenizer check.** That text did not come from `frontend.normalize`, so `filter` rejects a `text_norm` that `frontend.tokenize` cannot encode in A, B and C (`text_oov`, `prep.textunits.token_problem`). Otherwise `recipes.m4_matcha.run export --subsets usc` would stop, because it refuses any item it cannot encode. On the laptop copy of `usc_train.norm.jsonl` this is 4 of 100171 rows (a bare `c` in an English brand name or in another non-Uzbek token).
- **CER caveat.** The LARGE char model was trained on USC train, so its CER on USC is optimistic. The filter removes items whose CER is above the threshold; it is not a quality estimate.

## 8. Laptop checks

```bash
.venv/Scripts/python.exe -m pytest tests/test_prep_text.py tests/test_prep_splits.py tests/test_prep_audio.py tests/test_prep_align.py tests/test_prep_asr.py tests/test_prep_pipeline.py -q
UZTTS_SLOW=1 .venv/Scripts/python.exe -m pytest tests/test_prep_asr.py -q -k slow
```

- **The fast tests** use synthetic audio, fake CTC posteriors and fake text functions. They run end to end through both pipelines.
- **The real frontend** is tested by `test_real_frontend_integration`, which skips until `frontend/normalize.py` exists.
- **The slow test** loads the real `large_char_s1` model on the CPU from the ASR folder (environment variable `UZTTS_ASR_ROOT`), read in place (about 10 s). It checks the strict state-dict load, vocab 30, and a `(99, 30)` log-prob matrix for 2 s of audio.
