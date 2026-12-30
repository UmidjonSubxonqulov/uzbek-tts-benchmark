# Pre-registration: syllable-boundary input tokens in Uzbek TTS (RQ3), with data-size and pretraining factors

> **Qisqacha (o'zbekcha).** Bu hujjat birinchi o'qitishdan oldin muzlatiladi. Uning sha256 qiymati `docs/DECISIONS.md` ga yoziladi va shundan keyin o'zgartirilmaydi; har qanday chetga chiqish sana va sabab bilan alohida yoziladi.
> - **Asosiy savol (H3):** fonemalar orasiga bo'g'in chegarasi `·` qo'shish (C) Matcha-TTS nutqining tushunarliligini fonemalarning o'ziga (B) nisbatan o'zgartiradimi?
> - **Asosiy metrika:** 3 ta mustaqil ASR baholovchisi bo'yicha o'rtacha CER. Hisoblash ~1000 gaplik "Uzbek TTS-Eval" maqsadli test to'plamida, 3 seed bilan.
> - **Statistika:** ikki darajali bootstrap. Ekvivalentlik chegarasi ±0.5 foiz punkt (TOST).
> - **Nol natija** ham nashr qilinadi.

| | |
|---|---|
| Version | 1.0, 2026-11-26 |
| Frozen | before the first RQ3 training run; sha256 recorded in `docs/DECISIONS.md` |
| Project | `uzbek-tts-benchmark` (spec `docs/TOPSHIRIQ_tts.md`, plan `docs/PLAN.md`, interfaces `docs/CONTRACTS.md`) |

## 1. Research questions and hypotheses

**Primary**
- **H3 (C vs B).** With identical data, frontend normalization, model, steps and inference settings, Matcha-TTS trained on phonemes plus syllable-boundary tokens (variant C) produces speech whose intelligibility differs from Matcha-TTS trained on phonemes only (variant B).
- The test is two-sided, with an equivalence test alongside (§5.3).
- Prior expectation, stated so it can be checked: a null or small effect is the most likely outcome, because `·` is fully determined by the letters (feasibility report, `reports/00_feasibility.md`).

**Secondary** (a separate Holm family for each item)
- **H3a (B vs A):** phonemes vs letters, Matcha, full data.
- **H4 (data size):** the C − B contrast at 2 h, 10 h and full data. We test whether the contrast differs between 2 h and full data, as a difference-of-differences.
- **H4b (USC pretraining, D-016):** at 2 h and 10 h, Matcha pretrained on the filtered USC multi-speaker corpus and then fine-tuned, against Matcha trained from scratch, for variants B and C.
- **H3-F5:** F5-TTS v1 fine-tuned on characters (A) vs characters plus `·` (A+`·`). Durations are fixed at inference to the same value for both variants (`docs/DECISIONS.md` D-006).
- **H2:** VITS from scratch vs MMS-VITS fine-tuned, with the same code and configuration; only the initial weights differ.

Exploratory analyses (reported as exploratory):
- per-category CER on the 11 spec Appendix D categories;
- syllable-type error analysis;
- UTMOSv2;
- prosody statistics;
- the AB listening test (depends on recruiting at least 30 listeners, Q6).

## 2. Data

- **Training data:** FeruzaSpeech (k2speech, revision `9e37b385d9b11c7cfaa042ee16db389c2f74c82c`), one female speaker, 16 kHz. It is processed by the frozen pipeline in `prep/` (CONTRACTS §3):
  - loudness −23 LUFS;
  - silence trimmed to 100 ms;
  - long segments re-segmented by CTC forced alignment;
  - filters: duration 1–20 s, clipping, SNR, and ASR CER > 0.15 with the LARGE char model.
- **Splits:** train = filtered official train; val = 2% from official dev; test = 200 from official test; seed 20261126. The manifests are frozen before training (their sha256 values go in DECISIONS).
- **Nested subsets:** 2 h ⊂ 10 h ⊂ full.
- **USC pretraining corpus (H4b):** the ASR project's USC train (CC BY 4.0) with the same audio processing, an SNR filter, ASR CER ≤ 0.15 and durations 1–15 s. It is treated as one "average voice" (n_spks = 1).

## 3. Test sets and references

**Primary test set: Uzbek TTS-Eval**
- About 1000 sentences, built in stage 3 by this procedure:
  - spec Appendix D categories 1–11, with at least 50 sentences in each targeted category (1, 2, 3, 8, 11);
  - open-licence text sources or sentences written for the project;
  - no exact or near duplicate (char 4-gram Jaccard ≥ 0.8) of any FeruzaSpeech, Common Voice, USC or FLEURS sentence.
- The set is frozen (sha256 in DECISIONS) before any synthesis for evaluation. It is selected without looking at any model output.

**Secondary test set:** the FeruzaSpeech test split (200 utterances).

**References:** the frontend's `text_norm` (spoken form) of each sentence. Reference and hypothesis are both normalized the same way before scoring:
- lowercase;
- apostrophes unified;
- punctuation removed;
- whitespace collapsed.

## 4. Models, training and inference (fixed for every variant within a contrast)

**Matcha-TTS** (`recipes/m4_matcha`)
- Code: matcha-tts at the version pinned in `envs/matcha/requirements.lock`.
- Recipe: the official LJSpeech recipe; only the input vocabulary and the paths differ.
- Audio: 22.05 kHz (upsampled from 16 kHz), 80 mel, n_fft 1024, hop 256, fmax 8000.
- Steps: the step budget per data size is set once from the smoke test and written to DECISIONS before the first RQ3 run. It is identical for A, B and C.
- Seeds: 1, 2 and 3 for every RQ3 cell.

**Vocoder:** one shared HiFi-GAN, fine-tuned once on the FeruzaSpeech train split from the universal V1 checkpoint. It is used unchanged by all Matcha runs.

**Checkpoint selection (all runs, the same rule)**
- Checkpoints are saved at fixed step intervals.
- After training, the checkpoint with the lowest CER on 50 fixed val sentences is selected. The CER is scored by the selection ASR (the LARGE char model, which is not a judge).
- Ties go to the lower val loss, then the later step.

**Inference**
- Matcha defaults: 10 ODE steps, temperature 0.667, length scale 1.0.
- The noise seed per sentence is a function of the sentence id.
- Output is resampled to 16 kHz before any metric (D-004).

**Failures:** an empty or non-finite output counts as CER 1.0 for that sentence.

## 5. Outcomes and analysis

### 5.1 Judges and the primary outcome
- **Judges:** three ASR families that did not see the training audio and played no part in training or selection:
  - GigaAM-Multilingual `large_ctc`;
  - `navai-uz/whisper-medium-uzbek`;
  - the ASR project's CORE char wav2vec2-CTC model (`core_char_s1`).
- **Primary outcome:** corpus-level CER per judge on TTS-Eval, then the macro average over the three judges.
- **Conclusion rule:** a directional conclusion needs the same sign in at least 2 of the 3 judges.

### 5.2 Contrast and uncertainty
- **Contrast:** Δ = CER(C) − CER(B). It is paired by sentence and computed over the 3 seeds.
- **Uncertainty:** a two-level bootstrap:
  - sentences are resampled with the same weights for all models;
  - seed positions are resampled with replacement, pairing seed k of C with seed k of B.
- **Settings:** B = 10 000 replicates, a percentile CI, and a stable rng key per analysis.
- **Code:** a copy of the ASR project's `src/eval/stats.py` (two-level contrast, Holm), unchanged apart from the provenance header.

### 5.3 Decision rules (H3)
- **Superiority:** the 95% CI of Δ excludes 0.
- **Equivalence (TOST):** the 90% CI of Δ lies inside ±0.005 (0.5 percentage points of absolute macro CER).
- **Undetermined:** neither superiority nor equivalence holds.
- **Reporting:** Δ, both CIs, the per-judge Δ, the per-seed values and the relative change are reported in every case.

**Secondary hypotheses**
- They use the same machinery.
- Holm correction is applied within each family listed in §1.
- H4 uses the interaction contrast (C − B at 2 h) − (C − B at full).

### 5.4 Secondary metrics (reported for all systems)
- WER;
- SylER (syllable error rate, from the user's syllabifier applied to reference and hypothesis);
- the per-sentence failure rate (CER > 0.5);
- UTMOSv2;
- duration ratio;
- on the FeruzaSpeech test only: MCD-DTW, log-F0 RMSE, V/UV error and ECAPA speaker similarity;
- RTF, peak VRAM and parameter count.

## 6. Power and sample size

The study uses 1000 sentences × 3 seeds per cell. Run-to-run (seed) variance is the expected dominant source of noise. With 3 seeds the seed level of the bootstrap is coarse; this is a stated limitation. If the ±0.5 pp margin turns out to be unreachable because seed variance is too large, the result is reported as undetermined. Neither the margin nor the number of seeds is changed after the results are seen.

## 7. What is fixed and what may change

- **Frozen by this document:** hypotheses, primary outcome, judges, contrast, decision rules, margin, seeds, selection rule and inference settings.
- **Fixed later, but before the first RQ3 run (recorded in DECISIONS):** step budgets, checkpoint interval, and the manifest and vocab sha256 values.
- **Fixed before any evaluation synthesis:** the TTS-Eval sentence list (sha256 recorded).
- **Deviations:** any later change is a deviation. It is written to DECISIONS with date and reason and reported in the paper; results under both the registered and the deviating analysis are shown where possible.
- **Nulls:** null and negative results are reported in full.
