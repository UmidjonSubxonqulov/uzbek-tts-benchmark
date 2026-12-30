# CONTRACTS: interfaces between modules (v1, 2026-11-26)

These interfaces are binding for all code in this repo. If one does not work, say so and propose a change. Never change an interface silently. Background: `docs/TOPSHIRIQ_tts.md` (spec, Uzbek), `docs/PLAN.md`, `docs/DECISIONS.md`.

## 0. Ground rules (working rules during the study)

**Folders and secrets**
- Work only inside this repository (`$ROOT`). The folder of the authors' CTC ASR code base and ASR models (`$ASR_ROOT`) and all other folders are READ-ONLY. You may read code there and copy it. A copied file starts with a header that names the source path and the sha256 of the source file.
- `frontend/bogin_ajratish.py` must never be modified (sha256 `51ec03e9f65ca4277d858944a70bf7094ec637762491291b1e6318b162b1f078`). Wrap it, never patch it, never monkeypatch it.
- Never open, print or copy any `.env` file.
- Never ssh/scp to the cluster. The operator does all cluster work.
- Never download datasets or model weights to the laptop. FeruzaSpeech audio is not on the laptop and must not be.
  - Allowed: small fixtures you synthesize in tests.
  - Allowed: reading files that already exist on the laptop.
  - Allowed: reading public web pages and GitHub source files.

**Local Python**
- Interpreter: `.venv/Scripts/python.exe` (CPython 3.12) with numpy, scipy, soundfile, soxr, pyloudnorm, pandas, pyyaml, pytest, torch 2.14.1+cpu and torchaudio 2.11.1+cpu.
- To add a package, run `uv pip install -p .venv/Scripts/python.exe <pkg>` with the environment variable `UV_CACHE_DIR=$ROOT/.cache/uv`.
- Run tests from the repo root: `.venv/Scripts/python.exe -m pytest tests -q`.

**Cluster target (where the code really runs)**
- Linux, a 2x A100 80GB node, Slurm.
- Python 3.11 / 3.12 via `uv`. torch 2.14.1+cu132 and torchaudio 2.11.1+cu132 are known-good (from the index `https://download.pytorch.org/whl/cu132`).
- No ffmpeg, sox or git-lfs; gcc availability is unknown.
- Project root on the cluster: `$ROOT`.
- Use `pathlib` everywhere. Paths in manifests are relative to the repo root with forward slashes.

**Code rules**
- All Python must be 3.11-compatible: `frontend/` is imported by the 3.11 Matcha env.
- `frontend/` uses only the standard library.
- Tests go under `tests/`, use pytest, and are fast (< 60 s per module). No network, no GPU.
- Docstrings and comments are in English.
- Do not `git commit`; the operator commits.
- Seeds are explicit. Every randomized choice takes a seed argument.

## 1. Text conventions

- **Source text:** FeruzaSpeech `text_cyrillic`. This is what the speaker read; the official `text_latin` came from an online converter.
- **Pipeline:** `text_raw` (Cyrillic) → `frontend.translit.cyr2lat` → `text_lat` → `frontend.normalize.normalize` → `text_norm`.
- **Canonical apostrophe:** in `text_lat` and `text_norm` it is ASCII U+0027 `'`, used both for o'/g' and for tutuq. This is the form `bogin_ajratish.py` expects.
- **Case:** `text_norm` is lowercase.
- **Spacing:** words are separated by single spaces. Punctuation is attached to the preceding word (`salom, dunyo.`).
- **Punctuation:** `PUNCT = (",", ".", "?", "!", ":", ";", "—")` survives normalization.
  - `…` and `...` become `.`.
  - `–` and ` - ` used as a dash become `—`.
  - Quotes, brackets, `«»“”"()[]` are removed.
- **Hyphens:** a hyphen inside a word (`ota-ona`) stays in `text_norm`. The syllable adapter splits on it.
- **Digits:** `text_norm` contains no digits. Anything normalize cannot expand is reported as a flag (see §2.2).

## 2. Frontend API (`frontend/`)

### 2.1 `frontend/translit.py`
```python
def cyr2lat(text: str) -> str: ...
def lat2cyr(text: str) -> str: ...
```
`cyr2lat` converts Uzbek Cyrillic to Uzbek Latin using the 1995 rules and spec Appendix C:
- е → `ye` at word start and after a vowel (or after ъ/ь), otherwise `e`;
- ц → `s` at word start and after a consonant, `ts` between vowels, with an exception lexicon;
- ь is dropped;
- ъ → `'`;
- ё/ю/я → `yo`/`yu`/`ya`;
- ў/ғ → `o'`/`g'`.

Russian-only letters (щ ы э ...) are mapped sensibly and documented. The function preserves case (Ш at word start → `Sh`, ШАҲАР → `SHAHAR`). Latin letters, digits, punctuation and whitespace pass through unchanged.

`lat2cyr` is used for the MMS M5 model, whose input is our normalized Latin text. It handles `sh`, `ch`, `ng`, `o'`, `g'`, `s'h` and tutuq correctly.

### 2.2 `frontend/normalize.py`
```python
PUNCT: tuple[str, ...]
def normalize(text: str) -> str: ...
def normalize_with_flags(text: str) -> tuple[str, list[str]]: ...
```
Input is Latin text (`text_lat`); output is `text_norm` (§1).

Required behaviour:
- **Unification:** apostrophe variants become `'`, and lowercase is applied after abbreviation detection.
- **Cardinals:** `5` → `besh`, `1995` → `bir ming to'qqiz yuz to'qson besh`, up to at least 10^12.
- **Ordinals:** `5-` → `beshinchi`; with a suffix, `5-sinf` → `beshinchi sinf`.
- **Years:** `2026-yil` → `ikki ming yigirma oltinchi yil`, `2026-yilda` → `... oltinchi yilda`.
- **Dates:** `5-mart` → `beshinchi mart`.
- **Times:** `14:30` → `o'n to'rt o'ttiz`.
- **Decimals:** `2,5` and `2.5` → `ikki butun o'ndan besh`.
- **Percent:** `80%` → `sakson foiz`.
- **Currency:** `so'm`, `$` → `dollar`, `€` → `yevro`.
- **Digits with suffixes:** `19ning` → `o'n to'qqizning`, `Covid-19` → `kovid o'n to'qqiz`.
- **Ranges:** `10-15` → `o'ndan o'n beshgacha`, or another documented reading.
- **Abbreviations:** a lexicon covers BMT, AQSH, MDH, BBC, COVID and frequent units (kg, km, sm, m, mln, mlrd). Unknown all-caps tokens are spelled with Uzbek letter names and flagged.
- **Idempotency:** `normalize(normalize(x)) == normalize(x)`.

`normalize_with_flags` also returns flags from this set: `unexpanded_digit`, `unknown_abbrev`, `foreign_char`, `latin_foreign_word`. The data pipeline stores them; it does not reject on them.

### 2.3 `frontend/syllables.py`
This is the adapter over `bogin_ajratish.py` (spec §7.2).
```python
def analyze(text_norm: str) -> list[dict]: ...
```
It returns, in order:
- **Word items:** `{"word": str, "syllables": [str], "letters": [str], "syl_letters": [[str]]}`.
- **Punctuation items:** `{"punct": ","}`.

Rules:
- The parts of a hyphenated word are separate word items.
- Word-final `ng` is one letter: `tong` gives letters `['t','o','ng']`. This is the adapter fix for the two failing spec-Appendix-A goldens.
- `sum(syl_letters, []) == letters` and `"".join(syllables) == word` (apostrophe-normalized).
- A word without a vowel (an abbreviation left over after normalize) becomes one "syllable" per letter. This is the ASR project's rule `letters_if_no_vowel`.

`tests/test_bogin.py` holds every Appendix-A golden case:
- the goldens that `bogin_ajratish.py` passes are run against it directly;
- the 2 failing ones (`tong` letters, `ota-ona`) are run against `analyze`.

### 2.4 `frontend/g2p.py`
```python
PHONES: tuple[str, ...]                       # inventory, deterministic order
def word_phones(letters: list[str], *, glottal: str = "ʔ", final_devoicing: bool = False) -> list[str]: ...
def syllable_phones(item: dict, *, glottal: str = "ʔ", final_devoicing: bool = False) -> list[list[str]]: ...
```
- The mapping follows spec Appendix B.
- **ng:** only word-final `ng` → `ŋ`; word-internal `n`,`g` → `n`,`g` (Q2 answer (a)).
- **Tutuq** → `ʔ` by default. `glottal="length"` instead lengthens the previous vowel with the token `ː`.
- **Final devoicing** is off by default.
- **Multi-character IPA symbols** (`dʒ`, `tʃ`) are single tokens.
- **Syllable mapping:** `syllable_phones` maps per syllable, so phone boundaries equal syllable boundaries.

### 2.5 `frontend/tokenize.py`
```python
PAD = "<pad>"; WORD_SEP = "␣"; SYL_SEP = "·"
VARIANTS = ("A", "B", "C")
def tokens(text_norm: str, variant: str) -> list[str]: ...
def build_vocab(variant: str) -> list[str]: ...
def encode(toks: list[str], vocab: list[str]) -> list[int]: ...   # KeyError on OOV
def decode(ids: list[int], vocab: list[str]) -> list[str]: ...
```
**Variants:**
- **A:** letters as returned by `analyze` (digraphs ch/sh/o'/g' and word-final ng merged, lowercase).
- **B:** phones from `g2p`.
- **C:** B plus `SYL_SEP` between consecutive syllables inside a word. There is no `SYL_SEP` at word edges.

**Token order:**
- A punctuation token directly follows its word.
- `WORD_SEP` goes between words, after a punctuation token if one is present.
- There is no leading or trailing `WORD_SEP`.

Example, `singlim keldi.` in variant C: `s i n g · l i m ␣ k e l · d i .` (spec 7.5).

**Vocab:**
- `build_vocab` is fixed and deterministic, independent of any data: `[PAD, WORD_SEP, *PUNCT, *inventory]`, plus `SYL_SEP` for C.
- The inventory is the Uzbek letters for A and `PHONES` for B/C.
- `PAD` has id 0. Matcha intersperses id 0 as a blank.
- `python -m frontend.tokenize --write-vocab` writes `frontend/vocab_{A,B,C}.txt`, one token per line.

`stress.py` comes later; it is not part of this contract.

## 3. Data pipeline (`prep/`)

Packages: `prep/` (our code) and `third_party/asr_ctc/` (minimal copies of the ASR project code needed to load and run its char CTC model and its text normalizer).

### 3.1 FeruzaSpeech layout (verified on the cluster)
- The root contains `train.tsv`, `dev.tsv` and `test.tsv`.
- TSV columns: `audio` (e.g. `dev/1069/1069-01.wav`), `text_latin`, `text_cyrillic`, `duration`, `words_count`.
- Read the TSVs with `quoting=csv.QUOTE_NONE` and keep empty strings.
- Audio is 16 kHz, 16-bit, mono WAV.
- Hours: train 52.09, dev 2.93, test 4.08. Segments last 4–51 s, mean 16 s.
- In dev, 152 of 648 rows are longer than 20 s, holding 0.96 h of 2.93 h.
- Content: the Uzbek translation of the novel *Çalıkuşu* plus BBC news articles.
- The Cyrillic text was read. Some official Latin text has typos.

### 3.2 Steps

Each step is resumable and writes a done-marker.

1. **Inventory.** Check that every TSV row's audio exists. Write sha256 of every raw file to `data/raw/feruzaspeech.sha256` (sha256sum format, relative paths, `LC_ALL=C` sort order).
2. **Text.** Split `text_raw` into sentences (and into clauses at `, ; :` for a fallback). Run `cyr2lat` and `normalize` per unit.
3. **Audio master.**
   - Load the file and assert 16 kHz mono.
   - Measure the clipping fraction (|x| ≥ 0.999).
   - Trim leading and trailing silence, keeping a 100 ms margin. Use an energy rule on 25 ms / 10 ms frames, relative to the loudest frame and an absolute floor.
   - Normalize loudness to −23 LUFS with pyloudnorm. Then apply a peak guard: if the peak would exceed −1 dBFS, lower the gain and record it.
   - Compute WADA-SNR.
4. **Alignment and re-segmentation** (GPU; only rows longer than 20 s after trimming).
   - Run CTC forced alignment of the normalized text in the ASR char alphabet against the ASR char model log-probs (`torchaudio.functional.forced_align` exists in torchaudio 2.11.1; a pure-torch Viterbi is fine too).
   - Cut between sentences at the midpoint of the inter-word gap. A cut needs a gap of at least 0.15 s; the clause-level fallback needs at least 0.25 s.
   - Pieces must be 1–20 s. Merge pieces under 1 s. Drop and flag pieces still over 20 s.
   - Each piece's texts are the concatenation of its units' texts.
   - Set `text_latin_official` only when the official Latin splits into the same number of sentences; otherwise null.
5. **ASR check** (GPU). Greedy CTC on every final segment. Compute CER against `text_norm` converted to the ASR alphabet with the copied ASR normalizer.
6. **Filters.** Thresholds are configurable and the values used are logged in the stats file. The defaults:
   - duration below 1.0 s or above 20.0 s;
   - clipping fraction above 0.001;
   - SNR below 15 dB;
   - ASR CER above 0.15. These are rejected and also written to the review list.
7. **Duplicates.**
   - Identical `text_norm` within train: keep the first by id.
   - A train item whose `text_norm` equals or near-duplicates (char 4-gram Jaccard ≥ 0.8) a val or test item is dropped from train. Val and test stay intact.
8. **Splits** (seed 20261126).
   - `test`: 200 random filtered items from the official test. The rest is `test_rest`.
   - `val`: `round(0.02 * n_train)` random filtered items from the official dev. The rest is `dev_rest`.
   - `train`: the filtered official train.
   - **Nested subsets:** shuffle train ids once with the seed. The shortest prefix with at least 2 h is `train_2h`; the shortest with at least 10 h is `train_10h`. So 2h ⊂ 10h ⊂ train.
9. **Resample.** From the 16 kHz master, use soxr `VHQ` to write 22050 Hz and 24000 Hz copies, all mono PCM16.

### 3.3 Outputs (paths relative to the repo root)
- `data/processed/feruza/{wav16k,wav22k,wav24k}/<id>.wav`
- `data/manifests/feruza_{train,val,test,test_rest,dev_rest,train_2h,train_10h}.jsonl`
- `data/manifests/feruza_rejected.jsonl`, with a `reasons` list per item
- `data/manifests/feruza_review.jsonl`
- `data/manifests/feruza_stats.json`: counts, hours, duration histogram, filter counts, thresholds, SNR, CER and LUFS distributions, and seeds
- `data/manifests/feruza_ids.txt`, with lines `<split>\t<id>`

Manifests with FeruzaSpeech text are NOT committed to git, because the licence forbids redistributing transcripts. Only `feruza_ids.txt` and the stats file are committed.

**Id format:** `fz_<split>_<origstem>_<k>`, for example `fz_train_001-05_0`. `split` is the official split (`train|dev|test`) and `k` is the piece index (0 when not re-segmented).

**Manifest record (one JSON object per line, UTF-8, `ensure_ascii=False`):**
```json
{"id": "fz_train_001-05_0", "audio": "data/processed/feruza/wav22k/fz_train_001-05_0.wav",
 "audio_16k": "data/processed/feruza/wav16k/fz_train_001-05_0.wav",
 "audio_22k": "data/processed/feruza/wav22k/fz_train_001-05_0.wav",
 "audio_24k": "data/processed/feruza/wav24k/fz_train_001-05_0.wav",
 "duration": 6.42, "text_raw": "<cyrillic>", "text_latin_official": "<latin or null>",
 "text_lat": "<cyr2lat>", "text_norm": "<normalized>", "text_flags": [],
 "speaker": "feruza", "split": "train", "source": "FeruzaSpeech",
 "license": "FeruzaSpeech-ToU-academic-noncommercial",
 "orig_audio": "train/001/001-05.wav", "orig_span": [0.0, 6.42], "resegmented": false,
 "asr_cer": 0.031, "snr_db": 38.2, "lufs_in": -27.4, "gain_db": 4.4, "clip_frac": 0.0, "flags": []}
```

### 3.4 ASR model for alignment and filtering
- **Model:** the ASR project's LARGE char model `experiments/large_char_s1/best_model.pt`, a wav2vec2-xls-r-300m CTC (D-016). It is loaded the way `src/eval/evaluate.py:load_run` / `src/decode.py:load_model` in the authors' CTC ASR code base load it: the tokenizer from the run manifest and the encoder config from the local HF cache.
- **Copying:** the code is copied into `third_party/asr_ctc/` (copied, never imported from the ASR folder at runtime). The data job copies the model file into `models/asr/large_char_s1/` and verifies the sha256 against its `best.json`.
- **Paths** (`$ASR_ROOT` is the folder with the authors' ASR models, environment variable `UZTTS_ASR_ROOT`):
  - On the laptop, the model is at `$ASR_ROOT/experiments/large_char_s1/` and may be loaded on CPU for a plumbing test.
  - On the cluster, it is at `$ASR_ROOT/experiments/large_char_s1/`.
- **Runtime env:** `envs/data` (py3.12) gets torch/torchaudio cu132, transformers (the same version as the ASR lock), soundfile, soxr, pyloudnorm, numpy and pandas. List them in `envs/data/requirements.in`.

### 3.5 USC supplement (D-016; lower priority)
- `prep/usc.py` reads the ASR project's `data/manifests/usc_train.norm.jsonl` (read-only). Its audio is in `data/wav16k/usc/train/*.flac`, as `audio_filepath` relative to the ASR root.
- It copies the audio into `data/processed/usc/wav16k/`, then applies trim, loudness and SNR the same way as for FeruzaSpeech, with an ASR CER filter on the 1–15 s range.
- It writes 22 kHz copies and `data/manifests/usc_pretrain.jsonl`, with the same schema (`speaker` = the USC speaker id, `source` = `USC`, `license` = `CC-BY-4.0`).
- **Text:** `text_norm` uses ASCII `'`, converted from the ASR forms ʻ (U+02BB) and ʼ (U+02BC). USC text has no punctuation.

## 4. Recipes

### 4.1 `recipes/m4_matcha/` (Matcha-TTS, Track A M4, RQ3 main model)
- `requirements.in` and `setup_env.sh` create `envs/matcha/.venv` (py3.11) on the cluster with torch 2.14.1+cu132 and a pinned Matcha-TTS (PyPI 0.0.7.2 or a git commit). `matcha-tts==0.0.7.2` is known to resolve on py3.11 against torch 2.15 / lightning 2.6.6 / numpy 1.26.4; we pin torch 2.14.1+cu132.
- **Text input:** our tokens. Matcha's text pipeline is replaced by a wrapper that maps space-separated tokens to ids with `frontend.tokenize.build_vocab(variant)` (PAD = 0 = blank), so `n_vocab = len(vocab)`.
- **Audio:** 22050 Hz, 80 mel, n_fft 1024, hop 256, win 1024, fmin 0, fmax 8000 (spec 9.1.3; D-005 resolved to option b).
- **Hyperparameters:** the official LJSpeech recipe. Only batch size and learning rate may be adapted. Any change goes into the report.
- **Filelists** come from the manifests: lines `<abs path to wav22k>|<space-joined tokens>`.
- **CLI:** `python -m recipes.m4_matcha.run train --variant {A,B,C} --subset {full,10h,2h,usc} --seed N --max-steps S --out experiments/<run_id> [--init <ckpt>]`.
  - The run is resumable from the last checkpoint and saves a checkpoint every K steps (keep all of them; they feed the "quality vs GPU-hours" curve).
  - It writes `experiments/<run_id>/run.json`: config hash, git commit, manifest sha256, vocab sha256 and seed.
- **Synthesis:** `python -m recipes.m4_matcha.run synth --ckpt ... --vocoder ... --texts file --out dir --sr 16000` writes wavs resampled to 16 kHz (D-004).
- **Run ids:** `m4_matcha_<variant>_<subset>_s<seed>`.

### 4.2 `recipes/vocoder_hifigan/` (shared HiFi-GAN)
- Fine-tune from the universal V1 checkpoint on FeruzaSpeech train wav22k with ground-truth mels. The mel function must be identical to Matcha's.
- Code: jik876/hifi-gan (MIT), copied into `third_party/hifigan/` with its licence and with patches for torch 2.x.
- **CLI:** `python -m recipes.vocoder_hifigan.run train --out experiments/voc_hifigan_ft --max-steps S`. It is resumable and saves checkpoints every K steps.
- The run uses the same env as Matcha (`envs/matcha`).

## 5. Cluster tools (`tools/cluster/`)

**The admin rule is absolute.** Only one job of ours exists at a time, and none of our jobs is ever PENDING.

### `submit.sh <tag> <queue_dir> [--time D-HH:MM:SS]`
It refuses to submit, printing why and exiting 3, if any of these holds:
- `squeue -u <slurm-user> -h` is non-empty (any of our jobs, any name or state);
- `squeue -p gpu -h` is non-empty (anyone's job, any state, including PENDING);
- either GPU has a compute process (`nvidia-smi --query-compute-apps`) or uses more than 1000 MiB.

Otherwise it runs `sbatch --parsable` with:
- `-p gpu`, 2 GPUs (copy the exact gres/cpus/mem lines from the ASR `tools/cluster/run.sbatch`);
- `-J uztts-<tag>`, `--no-requeue`, `--signal=B:TERM@300`;
- a time limit of at most `3-23:00:00`;
- no `--dependency`, ever.

It then polls `squeue` every 5 s. If the job is not RUNNING after 120 s, it runs `scancel` and exits 4. Every action is logged to `state/cluster/submit.log`.

### `job.sbatch` (generic two-lane queue runner)
- `<queue_dir>/gpu0.txt` and `gpu1.txt` hold one shell command per line (`#` starts a comment).
- Each lane runs its lines sequentially with `CUDA_VISIBLE_DEVICES=<k>`. The two lanes run in parallel.
- A line that succeeds writes a done-marker, `state/queue/<tag>/<lane>.<lineno>.done`, holding the sha256 of the line text. A later job with the same queue skips done lines.
- A failing line stops its lane, with no automatic retry, and is recorded.
- On SIGTERM, the runner forwards TERM to the children, waits up to 240 s for checkpoints, then exits.
- Logs go to `logs/<tag>/<lane>.log` and `logs/slurm-<jobid>.out`.

### Other tools
- **`status.sh`:** our jobs, the gpu partition, the GPUs, per-lane progress (done/total, current line) and log tails.
- **`stop.sh`:** `scancel --signal=TERM` on our uztts job, then waits.
