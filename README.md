# Syllable-boundary marking in Uzbek text-to-speech: A controlled ablation and a descriptive benchmark of open systems

Code, configuration, frozen analysis plan, test set, run registry, result files and model cards of the study

> Umidjon Subxonqulov (Bukhara State University). *Syllable-boundary marking in Uzbek text-to-speech: A controlled ablation and a descriptive benchmark of open systems.* Unpublished manuscript, 2026.

The trained models of the study are in a separate record: https://doi.org/10.5281/zenodo.25778239

This file describes the public release. `RELEASE_NOTES.md` lists every difference between the working tree of the
study and this release.

## 1. The study in brief

The main question (RQ3) is whether a token that marks the syllable boundaries inside a word, added to the input of
a neural text-to-speech (TTS) model, changes the intelligibility of synthesised Uzbek speech. Further questions
concern fine-tuning against training from scratch (RQ2), the amount of training data and pre-training on a
multi-speaker corpus (RQ4, RQ4b), and how different architecture styles trained on the same data compare in
intelligibility and in practical speed (RQ1; descriptive and uncontrolled).

- **Text variants.** A: characters (39 tokens). B: phonemes (40 tokens). C: phonemes plus the token `·` (U+00B7)
  between the syllables inside a word (41 tokens). The syllables come from a rule-based syllabifier.
- **Data.** FeruzaSpeech, one female speaker. After filtering: 36.42 h for training (10,548 utterances), nested
  subsets of 10.00 h and 2.00 h, 211 validation and 200 test utterances. The Uzbek Speech Corpus (USC; 82.85 h
  after filtering) is used for the pre-training experiment only.
- **Systems trained here.** Matcha-TTS from scratch with A, B and C (full data, 3 seeds each) and with B and C on
  the 10 h and 2 h subsets (3 seeds each): 21 runs, all with one shared HiFi-GAN vocoder that was fine-tuned on
  the full training set. Matcha-TTS B and C pre-trained on USC and then fine-tuned on the 2 h and 10 h subsets
  (12 runs). VITS from scratch (M3) and fine-tuned MMS-VITS (M5), one run each. F5-TTS v1 Base fine-tuned with
  character input (A) and with `·` added (A+`·`), one run each.
- **External systems, not trained here (uncontrolled):** MMS zero-shot and OmniVoice in two conditions.
- **Evaluation.** The primary metric is the macro character error rate (CER): the mean, over three speech
  recognition (ASR) judges, of the corpus-level CER on TTS-Eval v1, a set of 1,000 sentences in 11 categories
  written for the study. The secondary set is the FeruzaSpeech test split (200 utterances). Contrasts are paired
  by sentence; intervals come from a two-level bootstrap (sentences and seeds, 10,000 replicates).
- **Prespecified analysis.** Hypotheses, metric, judges, decision rules and the equivalence margin of +/-0.5
  percentage points (pp) were fixed in `docs/PREREG.md` before the first RQ3 training run. Two systems are
  called equivalent when the 90% confidence interval (CI) of their difference lies within the margin.

Prespecified contrasts on TTS-Eval v1 (macro CER; difference a - b in pp):

| Hypothesis | Contrast a - b | CER a / b, % | Difference | 95% CI | 90% CI | Reading under the prespecified rules |
|---|---|---:|---:|---|---|---|
| H3 (primary) | Matcha-TTS C - B, full data, 3 seeds | 1.276 / 1.222 | +0.054 | [-0.130, +0.327] | [-0.117, +0.258] | equivalent within the margin |
| H3a | Matcha-TTS B - A, full data, 3 seeds | 1.222 / 1.334 | -0.112 | [-0.227, +0.002] | [-0.206, -0.017] | equivalent; the 95% CI includes 0 |
| H4 | (C - B at 2 h) - (C - B, full data) | n/a | +3.562 | [+0.280, +5.542] | [+1.684, +5.437] | larger at 2 h under fixed step budgets |
| H4b, B, 2 h | USC pre-training plus fine-tuning - from scratch | 1.927 / 4.073 | -2.146 | [-2.762, -1.487] | [-2.672, -1.629] | lower CER with USC initialisation |
| H4b, B, 10 h | as above | 1.405 / 1.504 | -0.098 | [-0.211, +0.012] | [-0.192, -0.007] | equivalent |
| H4b, C, 2 h | as above | 2.083 / 7.689 | -5.606 | [-7.827, -2.273] | [-7.659, -3.631] | lower CER with USC initialisation |
| H4b, C, 10 h | as above | 1.611 / 2.392 | -0.781 | [-1.650, +0.368] | [-1.543, -0.040] | inconclusive |
| H3-F5 | F5-TTS A+`·` - A, one run each | 3.635 / 3.691 | -0.057 | [-0.117, +0.005] | [-0.108, -0.005] | equivalent between these two runs; the 95% CI includes 0 |
| H2 | MMS-VITS fine-tuned (M5) - VITS from scratch (M3), one run each | 3.035 / 2.919 | +0.116 | [-0.054, +0.286] | [-0.028, +0.259] | equivalent between these two runs at the planned budgets |

The numbers are read from the block `sets.tts_eval` of three files: `results/eval1a/eval1a_stats.json` (H3, H3a,
H4: entries `rq3|two_level`, `h3a|two_level`, `h4|two_level`), `results/train2/train2_stats.json`
(`h2|two_level`, `h4b_<variant>_<size>|two_level`) and `results/f5/f5_stats.json` (`rq3f5|two_level`). The
fields are `delta`, `ci95`, `ci90`, `cer_a` and `cer_b` (the H4 entry has no CER fields), stored as fractions and
multiplied by 100 here. The last column follows the fields `verdict` and `h4b_verdict` (the stored value
`undetermined` is written as inconclusive; the H4 entry stores no verdict) and the wording of the article.

How to read the table, as the article states it:

- H4 and the 2 h rows of H4b are confounded with convergence speed: the 2 h models had not converged within the
  fixed step budget. The H4b statement holds under fixed step budgets, with one USC pre-training run per variant
  and equal fine-tuning steps; all three judges had seen USC audio.
- F5-TTS did not synthesise 9 long sentences in either variant; they count with a CER of 1.0. On the other 991
  sentences the macro CER is 0.796% (A+`·`) and 0.855% (A) (`le30` in `results/f5/f5_stats.json`).
- For H2 the secondary set gives another reading: on the FeruzaSpeech test split the difference is +0.427 pp,
  95% CI [+0.135, +0.726] (`h2|two_level` under `sets.feruza_test`). The two runs also differ in the number of
  training steps.
- Single runs (H3-F5, H2, the external systems): the intervals cover the sampling of sentences only.

Limits of the study:

- **One speaker.** All trained systems use the data of one female speaker. The results do not transfer to other
  speakers or styles.
- **No listening test.** No MOS or AB test was run. Nothing here is a statement about naturalness as judged by
  people; the results concern intelligibility as measured by ASR, and objective measures. Equivalence in
  ASR-measured CER is not equivalence for listeners.
- **ASR judges.** The judges are not independent of one another or of the model used for checkpoint selection, and
  all three had seen USC audio. `results/loo/loo_judges_stats.json` repeats every prespecified contrast with each
  judge left out in turn (added after the results were known; descriptive).
- **Comparisons between model families and with external systems are uncontrolled** and descriptive: pre-training
  data, vocoder, voice and the number of runs differ.
- **Vocoder.** The shared vocoder saw the full training set, so the 10 h and 2 h conditions restrict the acoustic
  model only.
- **Margin.** The margin was fixed in absolute terms and is wide relative to the CER of the full-data systems.
- **Speed.** The speed tables hold for the stated hardware only.

## 2. What is in this repository

| Path | Content |
|---|---|
| `docs/PREREG.md` | The frozen analysis plan, version 1.0, unchanged (SHA-256 `87c1fae8abf1a8e4c4e1438e4e73fe9d5bd0efc1a46e8fdbd4b03038eac7c908`); in English, with a short summary in Uzbek. See the note below the table |
| `data/tts_eval/tts_eval_v1.jsonl` | TTS-Eval v1, unchanged (SHA-256 `0ea34e15087aad78a4e3ff8f6fffe92307f1809960dc773584ef250dbff772ca`): 1,000 sentences with category, text and normalised text. The sentences were drafted with the help of a language model, edited, checked by a rule script and approved by a native speaker; they are not natural corpus text |
| `data/tts_eval/` (other files) | The drafts by category, the list of rejected sentences, the review sheet (in Uzbek), the reports of the rule script, and the sentence lists of the speed measurement |
| `data/manifests/`, `data/raw/feruzaspeech.sha256` | Utterance identifiers of the corpus splits (`feruza_ids.txt`), the 50 identifiers used for checkpoint selection, statistics of the data preparation, the frozen checksums of the manifests, and the SHA-256 list of the 13,256 corpus files. No audio and no transcripts |
| `experiments/registry.csv` | 57 run records (38 main runs, 2 pre-training runs, 15 trial runs, 2 speed probes): variant, subset, seed, steps, GPU hours, hashes of training data and configuration, the selected step and the SHA-256 of the selected checkpoint |
| `results/` | 13 JSON files: the statistics of the prespecified contrasts (`eval1a`, `f5`, `train2`), the contrasts with one judge left out (`loo`), the secondary metrics (`metrics54`, `train2`, `trackc`), the external systems (`trackc`), the CER by category (`categories`), the speed on the cluster of the study (`metrics54/perf_table.json`) and on a laptop (`perf_laptop`), and two post-job check records |
| `model_cards/` | Model cards of the trained model families (in Uzbek) |
| `frontend/` | The text front end: transliteration, normalisation, syllable adapter, grapheme-to-phoneme table, tokenisation, the three vocabularies. `frontend/bogin_ajratish.py` is the author's rule-based syllabifier, unmodified (SHA-256 `51ec03e9f65ca4277d858944a70bf7094ec637762491291b1e6318b162b1f078`) |
| `prep/` | Data preparation for FeruzaSpeech and USC |
| `recipes/` | Training and synthesis: `m4_matcha` (Matcha-TTS), `vocoder_hifigan`, `m3m5_vits` (VITS and MMS-VITS), `m6_f5` (F5-TTS), `trackc` (external systems). Each folder has a README |
| `eval/` | Judges, scoring, checkpoint selection, statistics, secondary metrics and speed measurement |
| `third_party/` | Copied code with its licence files and patch notes: `hifigan`, `finetune_hf_vits`, and `asr_ctc` (the part of the authors' CTC ASR code base that loads the authors' ASR models) |
| `tools/` | The scripts that wrote the result files (`tools/analysis`), the Slurm launch scripts (`tools/cluster`), set-up and download scripts, checks of the front end and of the test set, three helper scripts of the feasibility stage (`tools/feasibility`), and `tools/verify_release.py` |
| `queues/` | The command lines of every job of the study (22 queues) |
| `envs/` | Requirement files, lock files, set-up scripts and check records of the seven Python environments |
| `tests/` | The test suite (pytest, 44 files) |
| `REPRODUCE.md` | The replication guide (in Uzbek) |
| `docs/CONTRACTS.md`, `docs/RUNBOOK_stage4-6.md`, `docs/research/eval_notes.md` | Interface notes, the run book of the later stages, and notes on the evaluation tools |
| `docs/licenses/feruzaspeech_terms_2026-11-24.md` | The terms of use of the corpus as archived on 2026-11-24 |
| `LICENSE`, `NOTICE`, `CITATION.cff`, `RELEASE_NOTES.md`, `RELEASE_FILES.sha256`, `.env.example` | Licence, notices, citation data, release notes, the SHA-256 list of the release, the template of the local `.env` file |

Note on `docs/PREREG.md`: its file name and title use a term for plans that are deposited in an external registry.
This plan was frozen with a checksum inside the project and was not deposited in such a registry, so its date is
not certified by a third party. The article and this release therefore describe the analysis as prespecified.

## 3. What is not in this repository, and why

- **No corpus audio and no transcripts.** The terms of FeruzaSpeech do not allow the recordings or transcripts to
  be redistributed without the prior written permission of the owner (clause 1.1 of the terms, quoted in
  Section 9 of this file). The repository holds identifiers, statistics and checksums only.
- **No run folders.** Of `experiments/` only `registry.csv` is released. The run folders hold configuration
  copies, logs, synthesised audio and score files; the score files contain ASR transcriptions of synthesised
  corpus sentences, which are close to the transcripts. The trained weights are in the model record.
- **No audio samples.** No synthesised audio is released. The listening page of the project is left out;
  `tools/make_samples_page.py` is kept and cannot be run without the audio.
- **No third-party weights.** Base models, judges and metric models are fetched from their distributors by the
  download scripts, at pinned revisions and with checksums (Section 8).
- **The authors' ASR models are not released.** One of the three judges (CORE char) and the model used for data
  filtering and checkpoint selection (LARGE char) were trained by the authors and are not part of this release.
  The folder that holds them is given by the environment variable `UZTTS_ASR_ROOT`.
- **Outputs of the voice-cloning condition** (OmniVoice with a clip of the corpus speaker; exploratory) imitate the
  voice of the speaker. They stayed on the training machine; only aggregate numbers are in `results/trackc/`.
- **Internal working documents** (decision log, work plan, question list, task description, four research notes,
  stage reports and the final report) and the manuscript. Code comments and documents still cite them as
  `docs/DECISIONS.md` or `D-0xx`, `docs/PLAN.md`, `docs/QUESTIONS.md`, `docs/TOPSHIRIQ_tts.md` (also "spec"),
  "research notes" (`f5_notes.md`, `frontend_notes.md`, `recipes_notes.md` and `vits_notes.md` under
  `docs/research/`; `eval_notes.md` in that folder is released) and `reports/...`. The plan says that its SHA-256
  is recorded in the decision log; in this release the value is given in Section 2, in `REPRODUCE.md` and in
  `tools/verify_release.py`.
- **The development history.** This is a fresh repository. The `git_commit` values in `experiments/registry.csv`
  refer to the unpublished history.

## 4. Synthesising speech with a released model

The model record https://doi.org/10.5281/zenodo.25778239 holds 17 zip archives (14.20 GB in total, stored without
compression). The paths inside an archive are relative to the root of this repository: unpack an archive in the
repository root and the files are where the code expects them. Every archive also unpacks
`zenodo_release_info/<archive name>/` with its `README.md`, `LICENSE-WEIGHTS.txt` and `MANIFEST.json`.

| File | Size | Content | Runs |
|---|---:|---|---|
| `uztts_matcha_A_full.zip` | 711.4 MB | Matcha-TTS, text variant A, full training set, seeds 1-3 | `m4_matcha_A_full_s1`, `m4_matcha_A_full_s2`, `m4_matcha_A_full_s3` |
| `uztts_matcha_B_full.zip` | 711.4 MB | Matcha-TTS, text variant B, full training set, seeds 1-3 | `m4_matcha_B_full_s1`, `m4_matcha_B_full_s2`, `m4_matcha_B_full_s3` |
| `uztts_matcha_C_full.zip` | 711.4 MB | Matcha-TTS, text variant C, full training set, seeds 1-3 | `m4_matcha_C_full_s1`, `m4_matcha_C_full_s2`, `m4_matcha_C_full_s3` |
| `uztts_matcha_B_10h.zip` | 711.4 MB | Matcha-TTS, variant B, 10 h subset, seeds 1-3 | `m4_matcha_B_10h_s1`, `m4_matcha_B_10h_s2`, `m4_matcha_B_10h_s3` |
| `uztts_matcha_C_10h.zip` | 711.4 MB | Matcha-TTS, variant C, 10 h subset, seeds 1-3 | `m4_matcha_C_10h_s1`, `m4_matcha_C_10h_s2`, `m4_matcha_C_10h_s3` |
| `uztts_matcha_B_2h.zip` | 711.4 MB | Matcha-TTS, variant B, 2 h subset, seeds 1-3 | `m4_matcha_B_2h_s1`, `m4_matcha_B_2h_s2`, `m4_matcha_B_2h_s3` |
| `uztts_matcha_C_2h.zip` | 711.4 MB | Matcha-TTS, variant C, 2 h subset, seeds 1-3 | `m4_matcha_C_2h_s1`, `m4_matcha_C_2h_s2`, `m4_matcha_C_2h_s3` |
| `uztts_matcha_B_10h_init-usc.zip` | 711.4 MB | Matcha-TTS, variant B, 10 h subset, initialised from the USC model, seeds 1-3 | `m4_matcha_B_10h_s1_init-usc`, `m4_matcha_B_10h_s2_init-usc`, `m4_matcha_B_10h_s3_init-usc` |
| `uztts_matcha_C_10h_init-usc.zip` | 711.4 MB | Matcha-TTS, variant C, 10 h subset, initialised from the USC model, seeds 1-3 | `m4_matcha_C_10h_s1_init-usc`, `m4_matcha_C_10h_s2_init-usc`, `m4_matcha_C_10h_s3_init-usc` |
| `uztts_matcha_B_2h_init-usc.zip` | 711.4 MB | Matcha-TTS, variant B, 2 h subset, initialised from the USC model, seeds 1-3 | `m4_matcha_B_2h_s1_init-usc`, `m4_matcha_B_2h_s2_init-usc`, `m4_matcha_B_2h_s3_init-usc` |
| `uztts_matcha_C_2h_init-usc.zip` | 711.4 MB | Matcha-TTS, variant C, 2 h subset, initialised from the USC model, seeds 1-3 | `m4_matcha_C_2h_s1_init-usc`, `m4_matcha_C_2h_s2_init-usc`, `m4_matcha_C_2h_s3_init-usc` |
| `uztts_matcha_usc_pretrain.zip` | 492.9 MB | Matcha-TTS trained on the Uzbek Speech Corpus only (variants B and C); the initialisation of the `init-usc` runs | `m4_matcha_B_usc_s1`, `m4_matcha_C_usc_s1` |
| `uztts_hifigan_vocoder.zip` | 55.9 MB | HiFi-GAN V1 vocoder (generator), fine-tuned from UNIVERSAL_V1; used by every Matcha-TTS model | `voc_hifigan_ft` |
| `uztts_vits_m3_scratch.zip` | 290.6 MB | VITS trained from scratch (M3): the selected checkpoint and the equal-steps checkpoint | `m3_vits_scratch_s1` |
| `uztts_mms_vits_ft_m5.zip` | 145.3 MB | MMS-VITS fine-tuned (M5): inference weights of the selected checkpoint | `m5_mms_ft_s1` |
| `uztts_f5_A.zip` | 2.70 GB | F5-TTS v1 Base fine-tuned, text variant A (M6) | `m6_f5_A_s1` |
| `uztts_f5_Asyl.zip` | 2.70 GB | F5-TTS v1 Base fine-tuned, text variant A with syllable marks (M6) | `m6_f5_Asyl_s1` |

**Conditions of use.** The models are for non-commercial research (CC BY-NC 4.0 plus the third-party terms in
`LICENSE-WEIGHTS.txt` of the model record; Section 9). The models trained on FeruzaSpeech speak with the voice of
the corpus speaker: do not use them for impersonation, fraud or deception, and label every output as synthetic
speech.

### Matcha-TTS

Every Matcha-TTS archive also holds the vocoder (`experiments/voc_hifigan_ft/checkpoints/g_00200000` and
`config.json`), so one archive is enough.

```bash
git clone https://github.com/UmidjonSubxonqulov/uzbek-tts-benchmark
cd uzbek-tts-benchmark

# 1. download uztts_matcha_B_full.zip and SHA256SUMS.txt from the model record into DOWNLOADS/, then
python tools/verify_release.py --archives DOWNLOADS
python -m zipfile -e DOWNLOADS/uztts_matcha_B_full.zip .       # unpack in the repository root
python tools/verify_release.py --hash-models

# 2. environment: envs/matcha/.venv and the Matcha-TTS source at the pinned commit (Linux, uv, network)
bash recipes/m4_matcha/setup_env.sh --no-tests
PY=envs/matcha/.venv/bin/python

# 3. normalise a sentence (numbers and abbreviations are written out), then synthesise it
$PY -X utf8 -c "from frontend.normalize import normalize; print(normalize('Bugun 2026-yil 27-noyabr, soat 14:30.'))" > my_text.txt
$PY -m recipes.m4_matcha.run synth \
  --ckpt experiments/m4_matcha_B_full_s1/checkpoints/step=00070000.ckpt \
  --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000 \
  --texts my_text.txt --out out_matcha --sr 16000
```

- The result is `out_matcha/00001.wav` (16 kHz, 16-bit PCM) and `out_matcha/synth.json`, which records the
  checksums of the checkpoint, the vocoder and the text file, and the settings. The defaults are those of the
  evaluation: 10 ODE steps, temperature 0.667, length scale 1.0.
- `--texts` takes plain lines of normalised text, a TSV file (`id<TAB>text`) or a JSONL file with `id` and
  `text_norm`. `--texts data/tts_eval/tts_eval_v1.jsonl` synthesises the 1,000 test sentences.
- The text variant is read from the checkpoint. A GPU is used when one is available; `--device cpu` forces the CPU.
- **What the reader must install.** `setup_env.sh` creates the environment with `uv` (Python 3.11, PyTorch
  2.14.1 and torchaudio 2.11.1 built for CUDA 13.2, the pins of `envs/matcha/requirements.in`), downloads the
  Matcha-TTS source at commit `289ef5157814b567400e26ed43b4d708d06a5cf6` into `envs/matcha/src/Matcha-TTS` and
  checks every file against `recipes/m4_matcha/matcha_289ef51.sha256`. Matcha-TTS is not installed from PyPI.
  Without the script, put that source there, or point the variable `MATCHA_ROOT` to it, and install the pins.
- **What was tried for the release.** The two commands of step 3, on Windows 11 with an RTX 4050 Laptop GPU
  (6 GB) and on its CPU, with Python 3.12, PyTorch 2.14.1+cu132, torchaudio 2.11.1+cu132, the run-time pins of
  `envs/matcha/requirements.in`, and the Matcha-TTS source at the pinned commit (all 96 pinned files matched).
  The checkpoint and the vocoder were placed as the archive lays them out. The single sentence and the whole
  test set were synthesised without a failure. Without the compiled alignment extension the recipe prints a
  warning and uses its numpy port. Step 2 was not part of this check: `setup_env.sh` was written for the Linux
  cluster of the study and was not run again for the release. The commands of step 1 and the single sentence of
  step 3 were then repeated with the archive `uztts_matcha_B_full.zip` as it was built for the model record.
- The Matcha-TTS checkpoints are byte-identical to the files evaluated in the study (their SHA-256 are in
  `experiments/registry.csv`); each stores, in its saved hyper-parameters and in the state of the checkpoint
  callback, five absolute paths of the training machine (home-folder paths with account names).
- The checkpoints are Python pickle files and are loaded with `weights_only=False`. Load only files whose
  SHA-256 you have checked.

### VITS (M3) and MMS-VITS (M5)

Download and unpack `uztts_vits_m3_scratch.zip` (M3) or `uztts_mms_vits_ft_m5.zip` (M5) as in step 1 above.
`my_text.txt` is the file written in step 3 above.

```bash
bash envs/vits/setup_env.sh --no-tests            # envs/vits/.venv (Linux, uv, network)
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth \
  --ckpt experiments/m3_vits_scratch_s1/checkpoints/checkpoint-125000 \
  --texts my_text.txt --out out_m3
```

For M5 the checkpoint folder is `experiments/m5_mms_ft_s1/checkpoints/checkpoint-22500`. The M3 archive also holds
`checkpoint-20000`, the checkpoint of the equal-step comparison. The output is 16 kHz, 16-bit PCM; no vocoder and
no download are needed. The text is transliterated to Cyrillic script inside the recipe; a character outside
the vocabulary stops the command (`--oov drop` leaves it out). Both models were tried for the release on the
Windows computer named above (Python 3.12, PyTorch 2.14.1+cu132, transformers 4.46.3, with `HF_HUB_OFFLINE=1`),
with one sentence and with the 1,000 test sentences, without a failure; `envs/vits/setup_env.sh` was not run
again. Both archives hold inference weights only. For M5 the files needed to resume training were left out for
the release, and `state.json` is written as the pruning step of the recipe writes it.

### F5-TTS

The F5-TTS checkpoints cannot be used as in the study without access to the corpus. Synthesis is conditioned on
one fixed clip of the corpus speaker and on its text, and neither can be released. `recipes/m6_f5/synth.py` reads
the record of that clip (`audio_24k`, `text_norm`) from `data/manifests/feruza_train.jsonl` and the 24 kHz audio
file named there; both are products of the data preparation. The identifier of the clip is `F5_REF_ID` in
`recipes/trackc/pins.py`.

A reader who has been granted access to FeruzaSpeech has to prepare that clip as `prep/` does (silence trimmed,
loudness normalised, resampled to 24 kHz), provide the manifest record, create `envs/f5`
(`bash envs/f5/setup_env.sh`), fetch the Vocos vocoder (`python -m recipes.m6_f5.run download`, which refuses to
run on Windows), and then call `python -m recipes.m6_f5.run synth --ckpt <step=NNNNNNNN.pt> --weights online
--ref-id <identifier> --texts <file> --out <folder>`. `--weights online` is the setting of the study. Each
archive holds the checkpoint and `data/processed/f5/vocab.txt`. This path was not tried for the release.

## 5. Checking the release

```bash
python tools/verify_release.py                      # standard library only
python tools/verify_release.py --hash-models        # also hashes every downloaded checkpoint
python tools/verify_release.py --archives DIR       # checks downloaded zip files in DIR
```

The script checks every file of the repository against `RELEASE_FILES.sha256`; the SHA-256 of the syllabifier,
of the frozen plan and of the test set against the values recorded in the documents; and the shape of the
registry. With `--hash-models` it checks every downloaded checkpoint against the registry; the registry holds no
checksum for the vocoder, so the vocoder file is checked against the value printed in
`model_cards/hifigan_vocoder.md`. With `--archives DIR` it checks the downloaded zip files against
`SHA256SUMS.txt` of the model record, which must be in the same folder.

Run the check before a set-up script. Each `setup_env.sh` writes files of its environment under `envs/` again
(the check record `check_env.json` and the list of installed packages), and a released file that then differs
from `RELEASE_FILES.sha256` is reported as a failure.

## 6. Tests

```bash
python -m pytest tests -q
```

The suite needs no GPU, no network and no model weights. The repository has no requirements file for the test
environment. `docs/CONTRACTS.md` (Section 0, "Local Python") names the environment of the study: CPython 3.12
with numpy, scipy, soundfile, soxr, pyloudnorm, pandas, pyyaml, pytest and the CPU builds of PyTorch 2.14.1 and
torchaudio 2.11.1; `REPRODUCE.md` (Section 1) points to that list. The environment used for the result below
also held transformers 5.21.0, tokenizers, safetensors, huggingface_hub and rapidfuzz.

On this release tree the suite gives 1,730 passed and 13 skipped (Windows 11, Python 3.12.10, 30 December 2026).
Three runs on a laptop took between about three and about nine minutes; the machine was doing other work
during the longest one. Tests are skipped when they need a package of a recipe environment that the test
environment does not hold (in these runs: transformers below version 5, hydra, jiwer, librosa, speechbrain,
utmosv2, pyworld, omnivoice, lightning and datasets), or when `bash` is not found. Two slow tests run only
with `UZTTS_SLOW=1` and the authors' ASR models. Each `setup_env.sh` runs the tests of its own environment
unless `--no-tests` is given.

## 7. Re-running the study

`REPRODUCE.md` gives the full order with every command. Heavy work ran as queue lines inside Slurm jobs:
`bash tools/cluster/submit.sh <tag> <queue folder> --time <limit>`. The stages below were not run again for the
release.

| Stage | Command or queue | Needs |
|---|---|---|
| Environments | `bash recipes/m4_matcha/setup_env.sh`; `bash envs/<name>/setup_env.sh` for `vits`, `f5`, `eval`, `metrics`, `trackc/omnivoice`; `envs/data` by the commands in `prep/README.md` | Linux, `uv`, network, a C compiler |
| Corpus download | `bash tools/download_feruza.sh` | granted access to FeruzaSpeech; a Hugging Face token in `.env` |
| Base models, judges, metric models | `python -m recipes.vocoder_hifigan.run download`, `-m recipes.m3m5_vits.run download`, `-m recipes.m6_f5.run download`, `-m eval.download --what gigaam navai core_char`, `-m eval.metrics54_download --what utmosv2 backbones ecapa`, `-m recipes.trackc.run download --model omnivoice` | network; `core_char` copies one of the authors' ASR models |
| Data preparation | `queues/prep`, then `queues/prep_redo` | the corpus; the LARGE char model (forced alignment, CER filter); the authors' prepared copy of USC |
| Trial runs and step budgets | `queues/m4_smoke2`, `queues/m4_threadprobe`, `queues/stage4_smoke`, `queues/f5smoke`, `queues/uscprobe` | prepared data, GPU |
| Training | `queues/train1` (Matcha-TTS, vocoder), `queues/train2` (VITS, MMS-VITS, USC pre-training and fine-tuning), `queues/f5train` | prepared data, GPU |
| Checkpoint selection | `queues/stage4a`; inside `train2` and `f5train`; `python -m eval.select pick --run <run folder>` | the LARGE char model; the run folders |
| Evaluation | `queues/eval1a`, `queues/eval2`; inside `train2` and `f5train` | the three judges, among them CORE char |
| Secondary metrics and external systems | `queues/metrics54a_ovl`, `queues/trackc1_ovl`, `queues/trackc54_ovl`, started with `tools/cluster/overlap_queue.sh` inside a running job | the synthesised audio; the metric models |
| Speed | `queues/perf54`, then `python -m eval.perf54 table` with the option given in `REPRODUCE.md`, Section 7; on a laptop `python -m eval.perf54_laptop run --system <system> --device <cuda or cpu>`, then `python -m eval.perf54_laptop table` | an otherwise idle GPU; the checkpoints |
| Statistics, registry and samples page | the twelve commands of `REPRODUCE.md`, Section 4.9 (`tools/analysis/*.py`, `eval.metrics54_table`, `tools/make_samples_page.py`); for `results/loo/`, which that list does not name, `python -I -B tools/analysis/analysis_loo_judges.py` | the score folders under `experiments/`; the sample audio for the last command of the list |
| Tests | `python -m pytest tests -q` | the test environment (Section 6) |

What this means for a reader of the release:

- **Works as released:** the tests; `tools/verify_release.py`; the text front end (`frontend/`, and
  `python -m doctest frontend/bogin_ajratish.py`); synthesis with the released Matcha-TTS, VITS and MMS-VITS
  models, including the 1,000 test sentences (Section 4).
- **Needs access to the corpus** (FeruzaSpeech, access on request from its owner): training of any model, and
  F5-TTS synthesis.
- **Needs a Slurm cluster as written:** the queue files and `tools/cluster/`. The scripts allow one job at a time
  and take the Slurm user and the GPU node from `UZTTS_USER` and `UZTTS_NODE`. The command lines inside the queue
  files can also be run one by one.
- **Cannot be re-run from the release:** every step that needs the authors' ASR models or the unreleased run
  folders. These are the data preparation as in the study (forced alignment and CER filter with LARGE char, so
  the splits of the study cannot be rebuilt exactly), checkpoint selection, the macro CER over three judges, and
  the statistics scripts, which read the score folders. Their outputs are the files under `results/` and the
  registry. A re-run with other hardware would also differ in the checkpoints (`REPRODUCE.md`, Section 6).

Documents in Uzbek: `REPRODUCE.md`, the six files under `model_cards/`, and the review sheet
`data/tts_eval/tts_eval_v1_review.md`. The frozen plan `docs/PREREG.md` is in English and opens with a short
summary in Uzbek. The other documents (the READMEs under `recipes/`, `eval/`, `prep/` and `tools/cluster/`, and
the files under `docs/`) are in English.

Environments: `envs/matcha`, `envs/vits` and `envs/f5` use Python 3.11; `envs/data`, `envs/eval`, `envs/metrics`
and `envs/trackc/omnivoice` use Python 3.12; all use PyTorch 2.14.1 built for CUDA 13.2 (`REPRODUCE.md`,
Section 1). A Hugging Face token belongs only in a local `.env` file; `.env.example` is the template.

## 8. Data sources and credits

| Source | Use in the study | Licence or terms | Where to get it |
|---|---|---|---|
| **FeruzaSpeech** (K2Speech; Povey and Povey, 2024) | training, validation and test data of every system trained here; one training clip as the reference of F5-TTS and of the cloning condition | K2Speech Terms of Usage, archived copy in `docs/licenses/`: academic research and non-commercial use; recordings and transcripts may not be redistributed | Hugging Face dataset `k2speech/FeruzaSpeech` (access on request), revision `9e37b385d9b11c7cfaa042ee16db389c2f74c82c` |
| **USC, Uzbek Speech Corpus** (Musaev et al., 2021) | pre-training of Matcha-TTS B and C (RQ4b) | CC BY 4.0, as recorded in `prep/usc.py`; not checked again at the distributor for this release | its distributor; this repository has no download command for it |
| **Matcha-TTS** (Mehta et al., 2024) | code of the Matcha-TTS runs; no weights taken | MIT (`recipes/m4_matcha/LICENSE.Matcha-TTS`) | GitHub `shivammehta25/Matcha-TTS`, commit `289ef5157814b567400e26ed43b4d708d06a5cf6` |
| **HiFi-GAN** (Kong et al., 2020) | vocoder code; the UNIVERSAL_V1 checkpoint as the starting point of the vocoder | code MIT (`third_party/hifigan/LICENSE`); UNIVERSAL_V1 is a checkpoint of the same repository, whose README names no separate licence for the weights (`model_cards/hifigan_vocoder.md`, Section 8) | GitHub `jik876/hifi-gan`, commit `4769534d45265d52a904b850da5a622601885777`; checkpoint sources in `recipes/vocoder_hifigan/download.py` |
| **finetune-hf-vits** | training code of M3 and M5 | MIT; one file under Apache-2.0 (`third_party/finetune_hf_vits/`) | GitHub `ylacombe/finetune-hf-vits`, commit `6f3f51f4d667f5c3eef89484d151ffd39d2c2b89` |
| **MMS-TTS, Uzbek** (Pratap et al., 2024) | initial weights of M5; configuration and tokeniser files of M3 and M5; external system (zero-shot) | CC-BY-NC-4.0 (`recipes/m3m5_vits/pins.py`) | Hugging Face `facebook/mms-tts-uzb-script_cyrillic`, revision `a78336f13aa2fccf66a214223917a3d3981ef5fa`; discriminator from `facebook/mms-tts`, revision `44cc7fb408064ef9ea6e7c59130d88cac1274671` |
| **F5-TTS** (Chen et al., 2025) | code and initial weights (`F5TTS_v1_Base`) of the two F5-TTS runs | code MIT (`recipes/m6_f5/LICENSE.F5-TTS`); weights CC-BY-NC-4.0 (`recipes/m6_f5/common.py`) | GitHub `SWivid/F5-TTS`, version 1.2.0, commit `e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac`; Hugging Face `SWivid/F5-TTS`, revision `84e5a410d9cead4de2f847e7c9369a6440bdfaca` |
| **Vocos** (Siuzdak, 2024) | vocoder of F5-TTS | MIT (`recipes/m6_f5/common.py`) | Hugging Face `charactr/vocos-mel-24khz`, revision `0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21` |
| **OmniVoice** (Zhu et al., 2026) | external system, two conditions | code Apache-2.0; weights CC-BY-NC; the bundled audio tokeniser under the Boson Higgs Audio 2 Community License (`recipes/trackc/pins.py`) | Hugging Face `k2-fsa/OmniVoice`, revision `3fc979d1cd72492cd679c5ac2611e0d7ac047ba1`; package `omnivoice` 0.2.1 |
| **GigaAM Multilingual**, `large_ctc` (Kuzmenko et al., 2026) | ASR judge | MIT (`eval/download.py`) | Hugging Face `ai-sage/GigaAM-Multilingual`, revision `3905cd51c3ed4e88c8edf33f3302969ba480a327` |
| **navai Whisper medium Uzbek** (Whisper: Radford et al., 2023) | ASR judge | Apache-2.0 (`eval/download.py`) | Hugging Face `navai-uz/whisper-medium-uzbek`, revision `9c67dea55c8ac11f237d60ca0c32e5dc5a8c3de5` |
| **CORE char** and **LARGE char** (wav2vec 2.0 CTC; Baevski et al., 2020) | ASR judge; data filter and checkpoint selection | trained by the authors | not released |
| **UTMOSv2** (Baba et al., 2024) | secondary metric (out of domain for Uzbek; auxiliary only) | MIT; the two backbones Apache-2.0 (`eval/metrics54_download.py`) | Hugging Face `sarulab-speech/UTMOSv2`, revision `506474f2b33dc77c234d668cc419be1861899cad`; code commit `cc2700db57bb83ee13dc31ebe1b868c254e15d09` |
| **ECAPA-TDNN speaker model** (Desplanques et al., 2020) | secondary metric (speaker similarity) | Apache-2.0 (`eval/metrics54_download.py`) | Hugging Face `speechbrain/spkrec-ecapa-voxceleb`, revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` |

The licences in this table are those recorded in the named files of the repository at the time of the study; they
were not checked again at the sources for this release. The signal-based metrics use pyworld 0.3.5 and pysptk
1.0.1 (`envs/metrics`).

## 9. Licence

The code, configuration and documents of this repository are released under the Apache License 2.0 (`LICENSE`,
`NOTICE`). The result files and the run registry may be used under the same licence, and so may the test set
TTS-Eval v1 and the other files under `data/` that the authors wrote (identifier lists, checksum lists and
statistics). Third-party code and files in the tree keep their own licences; `NOTICE` lists them. The archived
terms of the corpus in `docs/licenses/` are the text of their owner.

The model weights in the model record are released under CC BY-NC 4.0, together with a notice of the third-party
terms that apply to them (`LICENSE-WEIGHTS.txt` in the model record): the terms of the corpus and the licences
of the base models named in Section 8. The corpora and the base models keep the licences and terms of their
distributors. Clause 1.1 of the corpus terms, as archived on 2026-11-24:

> 1.1 Permitted Research Use and Restrictions
>
> The Content is provided for academic research purposes and permitted internal,  non-commercial use. Authorized Users may access, analyze, preprocess, and use the Content to train and evaluate machine learning models, including automatic speech recognition (ASR), text-to-speech (TTS), and voice synthesis models. Researchers may publish research findings and distribute model weights developed using the Content, including weights for speech synthesis and voice cloning models, provided they do not redistribute the original recordings, transcripts, or other protected dataset materials without prior written permission from K2Speech.
>
> Access to the Content and permission to publish model weights do not grant commercial rights to use the Content or resulting models. Commercial use, including commercial TTS services, synthetic speech generation, voice cloning, and production deployment, requires a separate written commercial license from K2Speech, LLC.
>
> Users must not use the Content or resulting models for unlawful impersonation, fraud, or deceptive activities. All uses remain subject to applicable speaker-consent requirements and other applicable rights.

## 10. How to cite

```bibtex
@unpublished{subxonqulov2026uztts,
  author = {Subxonqulov, Umidjon},
  title  = {Syllable-boundary marking in Uzbek text-to-speech: A controlled ablation and a descriptive benchmark of open systems},
  year   = {2026},
  note   = {Unpublished manuscript}
}
```

`CITATION.cff` holds the same information.
