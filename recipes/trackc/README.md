# recipes/trackc: Track C, the uncontrolled comparison (D-034)

Track C compares our trained systems with existing open Uzbek TTS systems. D-034 fixed the scope: MMS zero-shot plus 1 or 2 open checkpoints whose licence is clear. This folder holds the code for that comparison.

**Status (2026-12-04).** D-046 is the DECISIONS entry for Track C. It was written before any Track C scoring (D-039 §4). The env and weights are on the cluster, the text checks gave 0 OOV and the system cards are written. `queues/trackc1_ovl/ovl.txt` (31 lines) started on 2026-12-04 07:50 UTC as overlap steps of train2 (job 3880) on GPU 1.

**Status (2026-12-06).** `trackc1_ovl` finished 31/31 (exit 0, 09:49 UTC). The section 12 checks are `tools/analysis/postcheck_trackc.py` (410/410), the section 13 analysis is `tools/analysis/analysis_trackc.py` → `results/trackc/trackc_stats.json`, and the results and caveats are DECISIONS D-049. The PREREG 5.4 queue for Track C (`queues/trackc54_ovl/ovl.txt`; raw primary, −23 LUFS sensitivity with the anchors) finished 23/23 (steps 3880.80–3880.102, 2026-12-05 14:42–18:34 UTC). Its table is `tools/analysis/metrics54_trackc.py` → `results/trackc/metrics54_trackc.json` (D7 flags on MMS and P0, P1 ECAPA as unranked prompt-cloning similarity, lufs23 − raw shifts); results and caveats are DECISIONS D-050.

Where this README differs from D-046, D-046 wins:
- **Systems.** F5-uz (`trackc_f5uz_fzref`) is excluded (D-046 §1). Sections 2, 3.3, 9 and 13 still describe the four-system plan, including the `trackc_f5uz_fzref` vs `m6_f5_A` contrast. That contrast is dropped.
- **Scheduling.** The queue runs as overlap steps via `tools/cluster/overlap_queue.sh` (D-046 §6), not as a separate `submit.sh trackc1` job (D6 option A in sections 1 and 8).
- **Memory check.** It is `CommitLimit − Committed_AS ≥ 30 GiB` before each overlap queue (D-046 §6), not the 16 GiB in section 10.
- **Retry.** The overlap lines have no retry wrapper. A failed line stops the queue, and a manual restart resumes from the done-markers.
- **Determinism.** The smoke's `determinism` field is recorded but does not gate `passed`. Check it by hand after each smoke line (section 12).

The facts below were checked on 2026-12-03 against public sources only:
- the Hugging Face API at the pinned revisions;
- the small files at `resolve/<rev>`;
- the safetensors headers, read with an HTTP range request (header only, no weights);
- PyPI;
- the omnivoice 0.2.1 wheel's source and RECORD.

No FeruzaSpeech or TTS-Eval text was printed.

Every Track C result goes into its own **"uncontrolled comparison"** table (TOPSHIRIQ, Track C). There is no "best Uzbek TTS" claim.

---

## 1. Decisions (proposed; the operator records them in DECISIONS.md)

| # | Question | Proposed decision | Why |
|---|---|---|---|
| D1 | OmniVoice as the open checkpoint | **Approve** `k2-fsa/OmniVoice` @ `3fc979d1cd72492cd679c5ac2611e0d7ac047ba1` with code `omnivoice==0.2.1` (wheel sha256 `23f113ef…3ccc`, tag commit `5ba967c4`). **Fact correction (same kind as D-007):** TOPSHIRIQ calls OmniVoice "Apache-2.0", but only the code is Apache-2.0. The weights are CC-BY-NC "due to constraints from its training data (e.g., Emilia)", and the bundled `audio_tokenizer/` is under the Boson Higgs Audio 2 Community License. | The licence is explicit and, as we read the terms, allows non-commercial research, which the whole project already is. The repo is ungated. It supports Uzbek (115 h). FeruzaSpeech is not among its listed training sets. It has a prompt-free mode (P0). |
| D2 | A second checkpoint | **Include** `mrmuminov/f5-tts-uzbek` @ `b7582f2b` as `trackc_f5uz_fzref`, flagged in the report. | Not used in this study: this proposal was not adopted (D-046 §1). The checkpoint needs no new env and no new code. It gives the nearest thing to a controlled F5-family contrast: the same base, prompt, durations and settings, and a different fine-tune set. **If it is declined,** Track C is MMS + OmniVoice (`plan-queue` without it). The reserve is the Chatterbox LoRA (MIT), which would need a new DECISIONS entry and a new adapter. |
| D3 | Prompt policy | **P0 primary** (no audio of a real person; OmniVoice voice design with `instruct="female"`). **P1 allowed** as an exploratory OmniVoice condition, and as the only condition for F5-uz. | As we read the terms, P1 is covered by K2Speech terms §1.1 (training *and evaluating* TTS and voice-synthesis models for non-commercial research). The clip is from the train split, so the test set does not leak, and it is the same prompt as `m6_f5_*`. Constraints: P1 audio stays on the cluster, never goes into `samples/` or a listening page, and its ECAPA value is reported only as "prompt-cloning similarity" (section 4). |
| D4 | Loudness | **Primary `eval.score --lufs -23`** into `<set>_scores_lufs23`. **Sensitivity: raw**, into `<set>_scores`. The same rule applies to every Track C system. The 11 anchor folders are **rescored at −23 LUFS** into new `_scores_lufs23` folders. | Track A/B learned −23 LUFS data. OmniVoice P0 peak-normalises each utterance to 0.5 and MMS keeps its Bible-data level, so only Track C has a level nuisance. −23 LUFS removes it without touching any frozen A/B folder (section 7). |
| D5 | MMS OOV rule | Run `check-text` on both sets. If both have 0 OOV items, keep the default `--oov error`. Otherwise use `--oov drop` on **both** sets and report the affected count and characters. | TTS-Eval v1 is already known to have 0 OOV items (a laptop test asserts it). FeruzaSpeech test can only be checked on the cluster. `plan-queue` refuses an `--mms-oov` value that contradicts the stored checks. |
| D6 | Scheduling | **(A)** A separate `trackc1` job: relaxed D-038 check, `--time 0-04:00:00`, about 2.3 h (lane 0) and 2.9 h (lane 1). It runs at the first window in which env + downloads + DECISIONS are ready and no job of ours exists. That can be before train2 if train2 is not ready, which follows D-043's "Track C first". **(B)** As a fallback, append the lane-0 lines to the end of `queues/train2/gpu0.txt` before train2 is submitted, if train2 has to go first. | (A) gives results in hours. (B) costs about 3 days of latency, but it uses an otherwise idle GPU0 and cannot block training. Never overlap steps on GPUs that are training. |
| D7 | Reference metrics (MCD-DTW, log-F0 RMSE, V/UV, ECAPA) for P0 rows | **Compute and flag** `speaker_mismatched=true`. Draw no cross-system conclusion from them. | PREREG 5.4 says "all systems", so N/A would be a deviation. Duration ratio and UTMOSv2 stay comparable. |
| D8 | Gapiring v2 | **No action now.** Not used in this study. Re-admission would need a new DECISIONS entry before any of its outputs exist. | D-034 is already met without it. |
| D9 | transformers 5.21.0 vs the upstream 5.3.0 | **Accept 5.3.0 as the documented fallback** if `check-env` or the smoke fails with 5.21.0: `bash envs/trackc/omnivoice/setup_env.sh --transformers 5.3.0` (uv then resolves huggingface-hub / tokenizers for it). `check-env` records `transformers_pin: "fallback (D9)"`. | 5.21.0 is the version proven in envs/eval, and the laptop shows it has every API omnivoice imports (`HiggsAudioV2TokenizerModel`, `AttentionInterface`, `DacFeatureExtractor`, `qwen3` / `higgs_audio_v2_tokenizer` configs). 5.3.0 is upstream's own lock. |

---

## 2. Systems

System names are fixed now because they enter the analysis rng keys (D-039 §7). The single source of truth for each system's settings is `pins.SYSTEMS`.

| System | Model @ pin | Prompt | Env | Synthesis |
|---|---|---|---|---|
| `trackc_mms_zeroshot` | `facebook/mms-tts-uzb-script_cyrillic` @ `a78336f13aa2fccf66a214223917a3d3981ef5fa`, already in `models/mms_tts_uzb_cyrillic/hf` (D-027) | none (its single voice) | `envs/vits` (existing) | `recipes.m3m5_vits.run synth --ckpt models/mms_tts_uzb_cyrillic/hf` (existing, unchanged) |
| `trackc_omnivoice_design` | `k2-fsa/OmniVoice` @ `3fc979d1cd72492cd679c5ac2611e0d7ac047ba1`, code `omnivoice==0.2.1` | **P0**: `instruct="female"` | `envs/trackc/omnivoice` (new) | `recipes.trackc.run synth` (new adapter) |
| `trackc_omnivoice_fzref` | same | **P1**: clone of the D-F5-6 clip `fz_train_023-115_0` | same | same |
| `trackc_f5uz_fzref` | `mrmuminov/f5-tts-uzbek` @ `b7582f2b372a7ca889b63da073e0d0730b72a73c` | **P1** (the only legitimate prompt we hold with an exact transcript) | `envs/f5` (existing) | `recipes.m6_f5.run synth --ckpt models/trackc/f5_uzbek/hf/model.safetensors --weights ema --variant A` (existing, unchanged) |

MMS and F5-uz get **no new env** and no new synthesis code. Only OmniVoice needs `envs/trackc/omnivoice` and the adapter `recipes/trackc/omnivoice_synth.py`. `recipes/m3m5_vits`, `recipes/m6_f5`, `eval/` and `frontend/` are untouched; their sha256 values are frozen by D-039/D-041.

---

## 3. Models, licences, training data

### 3.1 MMS-TTS Uzbek (Cyrillic)
- **Model:** VITS with 36,285,936 parameters, 16 kHz, 145 MB. The weights sha256 is `ef0592f8…fcc7` (`recipes/m3m5_vits/pins.py`; no new pins here).
- **Licence:** CC-BY-NC-4.0.
- **Training data:** MMS-lab New Testament readings by one speaker. The model was released in 2023-09, before FeruzaSpeech (2024-10), so FeruzaSpeech contamination is impossible.
- `facebook/mms-tts-uzb-script_latin` does not exist (the API answers 401), so MMS Uzbek is Cyrillic only.

### 3.2 OmniVoice
- **Architecture:** a diffusion language model over a Qwen3-0.6B backbone, plus the 8-codebook Higgs Audio v2 tokenizer.
  - Main model: 612,577,288 elements in 313 tensors.
  - `audio_tokenizer/`: 201,400,553 elements in 527 tensors; it equals bosonai/higgs-audio-v2-tokenizer @ `815a03f1`.
  - Decoding: 32 unmasking steps, CFG 2.0, 24 kHz.
- **Files** (`pins.OMNIVOICE_FILES`, 11 files, about 3.27 GB): `model.safetensors` (2,450,344,112 B, `73083931…f6aa`), `audio_tokenizer/model.safetensors` (805,665,628 B, `fe7c5e87…cfb0d`), the tokenizer, configs, chat template, the README (licence evidence), and the tokenizer's LICENSE and README. All were re-checked on 2026-12-03.
- **Code:** `omnivoice==0.2.1`, installed from the hash-pinned wheel with `--no-deps`.
  - The 46 files of its RECORD hash to `0f21ab71…538b`; `check-env` verifies the installed package against it.
  - HEAD `4d5ed0f0` adds FlashInfer, LoRA and a change to the tokenizer-repo fallback. None of these are used.
- **Licences:** CC-BY-NC (weights) + Boson Higgs Audio 2 Community License (tokenizer; Llama-3 based; as we read the terms, research use is allowed and redistribution needs attribution) + Apache-2.0 (code). The HF metadata `license` field is empty. The evidence is the model card `README.md` sha256 `b5d645a1…87fd3` and `audio_tokenizer/LICENSE` `ac933dc0…a049`.
- **Uzbek:** `uz` 115.28 h and `uzn` (Northern Uzbek) 15.23 h (`docs/languages.md`). The input is Latin script.
- **Training data:** 581k h from about 50 open datasets (arXiv 2604.00688, App. A).
  - The listed sets include Emilia, Emilia-YODAS, LibriTTS, Common Voice, VoxBox, the Meta Omnilingual ASR Corpus, FLEURS, GigaSpeech 2, YODAS-Granary, KSC2 and KazakhTTS2.
  - **FeruzaSpeech and USC are not listed**, and no per-language sources are given.
  - Residual risk: YODAS-Granary and Omnilingual are web scale, so audio overlap cannot be excluded beyond the paper's list.
  - FLEURS is in its training data, so a FLEURS evaluation of OmniVoice would be contaminated.
  - Its self-reported FLEURS-uz CER is 2.23 (ground truth 3.31).

### 3.3 F5-TTS Uzbek (mrmuminov)
- **Model:** F5TTS_v1_Base, 337,096,836 parameters, Vocos 24 kHz. Only the EMA weights are published: `model.safetensors` (1,348,435,616 B, `792532b5…0ec6`) holds 364 fp32 tensors, all prefixed `ema_model.`, with a text embedding of 2546 × 512. That is exactly what `recipes.m6_f5.compat.load_weights(use_ema=True)` loads.
- **Vocab:** `vocab.txt` is **byte-identical to the F5 base vocab** (sha256 `2a05f992…fa3c`, 2545 tokens, CRLF). A test checks it against `recipes.m6_f5`'s pin.
- **Licence:** CC-BY-NC-4.0 (card `README.md` `80c60efc…ab6d`). F5-TTS code is MIT.
- **Training data** (card): "14.6 hours, 12,327 clips from two speakers (one female, one male, both Samarqand region) of the crowd-sourced UzbekVoice corpus". There is no FeruzaSpeech in it. Not used in this study (D-046 §1).
- **Note:** the F5 recipe's synth.json carries its own fixed `license` text, written for our fine-tunes. For this system, the system card (`trackc.json`) holds the correct licence.

### 3.4 Candidates rejected or held in reserve

| Candidate | Verdict | Reason |
|---|---|---|
| `islomov/gapi-uz-gapiring-v2` @ `71708521` (CC-BY-4.0, Pocket-TTS ONNX, CPU) | exclude | Not used in this study (D8). |
| `aisha-org/navoiy-tts` @ `9445f41e` | exclude | Not used in this study. It needs a CosyVoice checkout. |
| `mrmuminov/Qwen3-TTS-12Hz-0.6B-Uzbek` @ `7ab3d468` | reserve / exclude | Not used in this study. It is auto-gated and needs a new runtime. |
| `UAzimov/Uzbek-tts-chatterbox` @ `23d08097` (MIT LoRA) | **reserve** | Not used in this study. The integration cost is high: a third-party toolkit and a 119-package freeze. |
| `Anadilorg/Anadil_Uzbek_TTS` (VoxCPM2 LoRA) | exclude | Not used in this study. |
| `uzlm/sayro-tts-1.7B` | exclude | Not used in this study. Manual gate; custom terms. |
| others (`Abduqayum/…chatterbox`, `MuzaffarSharofitdinov/mms-tts-uzbek-girl-voice_cyrillic`, `repli-ai/lumo-uzbek-tts` / `nano-uzbek-tts`, `Inomjonov/tiny-voca-uzbek-navoiy`, `openlimi/*`, `Tohirju/*`, `BaseLayer/audio8-uzbek-lora-v4`) | exclude | Not used in this study. |

---

## 4. Speaker / prompt policy (fixed; recorded in each system card)

- **P0 (primary): no audio of any real person.**
  - MMS: its only voice.
  - OmniVoice: voice design with `instruct="female"` only. Female matches the FeruzaSpeech speaker and every Track A/B voice, so the F0-based metrics are not dominated by gender. No age or pitch attribute is set; that would be tuning. Each utterance samples its own voice under its own seed.
  - A synthetic "anchor voice" is **not** used, because choosing one designed clip as a reusable clone prompt would be a selection on outputs.
- **P1 (exploratory; cloning models only): the D-F5-6 clip `fz_train_023-115_0`.**
  - The clip: train split, 5.695 s, the processed 24 kHz `audio_24k`, audio sha256 starting `42d3dcc7`, read through `data/processed/f5/reference.json`.
  - `common.load_f5_reference` refuses anything else. That includes another id or sha prefix, a record that is not in `feruza_train.jsonl`, a sha mismatch, audio that is not 24 kHz mono, and a missing transcript.
  - Its transcript is the record's `text_norm`. It is passed to the model only, and is stored only as `text_sha256`.
  - **Constraints:**
    - P1 outputs imitate the FeruzaSpeech speaker, so they stay on the cluster (D-026, D-039 §9).
    - They never enter `samples/` or a listening page without K2Speech's written permission (the terms' speaker-consent requirements; commercial cloning needs a licence).
    - Their ECAPA value is "prompt-cloning similarity", in its own column, and is never ranked against trained systems.
- **Never used as a prompt:** Common Voice (MDC terms, D-016), USC speakers (consent for cloning), FLEURS (evaluation only, D-016), UzbekVoice, celebrity or other web audio.
- **Metric implication (D7):** on FeruzaSpeech test, MCD-DTW, log-F0 RMSE, V/UV and ECAPA of P0 rows are speaker-mismatched. They are computed and flagged `speaker_mismatched=true`.
- **OmniVoice clone mode never auto-transcribes.** Without `ref_text`, upstream would download and run whisper-large-v3-turbo. The adapter always passes the transcript, errors before any model call if it is missing, and aborts a run in which `model._asr_pipe` was ever set.

## 5. Text rules (input = `text_norm`, CONTRACTS 1; check with `check-text`, counts only)

| System | Rule | Unknown characters | Status |
|---|---|---|---|
| MMS | `recipes.m3m5_vits.text.mms_text`: `lat2cyr(text_norm)`, lowercase, the hyphen and `, . ? ! : ;` become spaces, whitespace is collapsed, `—` stays, every character must be in the 45-entry vocab, digits are refused | `--oov error` (default) stops the run before any synthesis; `--oov drop` reads the text without those characters and records `oov_dropped` (characters only) | **TTS-Eval v1:** 1000 items, 0 OOV, 0 empty. Marks turned into spaces: `.` 931, `,` 490, `-` 131, `?` 62, `!` 7, `:` 2 (asserted by `tests/test_trackc_text.py`). **FeruzaSpeech test:** cluster check (section 8, step 3; D5) |
| OmniVoice | `text_norm` **verbatim** (lowercase, ASCII `'`, punctuation including `—`, hyphens kept), `language="uz"`, `normalize_text=False`. No transliteration, case restoration or per-model edit | none possible (byte-level BPE); `check-text` reports characters outside `a-z ' , . ? ! : ; — -` and space, and `decode(encode(t)) != t` mismatches | TTS-Eval v1 is inside the inventory (test). The round trip is checked on the cluster with the real tokenizer |
| F5-uz | `recipes.m6_f5.text` A strings (= `text_norm` characters; hyphen kept; `;` its own token; `convert_char_to_pinyin` bypassed), as D-F5-2 | every character must be in the 2545-token vocab (upstream would silently map it to a space; the recipe refuses) | D-F5-5 found 0 text errors on val50, test and TTS-Eval with the same token set. `check-text` also asserts that the model vocab equals `data/processed/f5/vocab.txt` |

The same rule holds for every Track C model: the same `text_norm` input as Track A/B, each model's default inference settings "as released", and only the seeds fixed. Every setting is written to `synth.json` `params`.

## 6. Inference settings and seeds

- **OmniVoice** (`pins.OMNIVOICE_GEN`). These are the 0.2.1 `OmniVoiceGenerationConfig` defaults, identical at the tag and at HEAD and equal to the CLI defaults. The AST of the wheel source was compared with the pins, and `check-env` compares the installed class:
  - `num_step 32`, `guidance_scale 2.0`, `t_shift 0.1`, `layer_penalty_factor 5.0`;
  - `position_temperature 5.0`, `class_temperature 0.0`;
  - `denoise`, `preprocess_prompt` and `postprocess_output` all True;
  - `audio_chunk_duration 15.0`, `audio_chunk_threshold 30.0`, `pad_duration 0.1`, `fade_duration 0.1`.

  Other settings (`pins.OMNIVOICE_CALL`): speed and duration are left to the model's own estimator, fp16, batch 1. Utterances whose estimate exceeds 30 s take upstream's chunked path; the row flag `est_long` records it.
- **MMS:** the VITS inference defaults 0.667 / 0.8 / 1.0 (as D-036 for RQ2), seed 1234.
- **F5-uz:** the D-F5-9 settings (32 NFE, CFG 2.0, sway −1, target RMS 0.1), the D-F5-5 durations (`experiments/m6_f5_durations/<set>.json`), and `--weights ema`. EMA is the only published form, while our m6_f5 runs used online weights (D-F5-4).
- **Seeds:** before every utterance, `random`, numpy and torch (all devices) are seeded with `int(sha256(f"{seed}:{id}")[:8], 16) & 0x7FFFFFFF`. This is the Matcha / VITS / F5 rule. Each file is reproducible on its own and independent of the synthesis order (tested).

## 7. Loudness (D4; D-039 §4: decided before Track C is scored)

**Facts:**
- Track A/B learned −23 LUFS data (prep, CONTRACTS §3).
- F5 scales its output to the reference RMS; the reference is a −23 LUFS processed clip.
- OmniVoice **without a prompt** peak-normalises each utterance to 0.5 (−6 dBFS). This is the `ref_rms is None` branch of `_post_process_audio` in 0.2.1. Its loudness therefore varies with the crest factor and is probably well above −23 LUFS (not measured).
- OmniVoice with a prompt scales to the prompt RMS when that RMS is below 0.1.
- MMS outputs the level of its Bible data, unnormalised.
- The judges' front ends are not all level-invariant: GigaAM's log-mel is not level-normalised, and Whisper's is only partly relative. CORE normalises per utterance.

So a level difference is a nuisance for the judges, not intelligibility, and only Track C has it.

**Rule, applied identically to every Track C system and stated in the report:**
1. **Primary:** `eval.score --lufs -23` into `experiments/<system>/eval/<set>_scores_lufs23`. It uses pyloudnorm, applies gain only, and never clips (the judges get float). Clips shorter than 0.4 s or silent are left unchanged and flagged `loudness_skipped`.
2. **Sensitivity:** unnormalised (the D-039 §4 default) into `<set>_scores`. This is the configuration of every A/B/GT folder, so `load_counts` can combine Track C with all of A/B under it.
3. **Anchors rescored at −23 LUFS** into **new** `<set>_scores_lufs23` folders: ground truth (FeruzaSpeech test), `m4_matcha_B_full_s1..s3`, `m6_f5_A_s1`, `m6_f5_Asyl_s1` (11 lines).
   - Existing `_scores` folders and all D-040/D-042 results stay untouched; a test asserts that no queue line writes one.
   - This gives one same-configuration table at −23 (Track C + anchors) and one raw table (Track C + all A/B).
4. **`levels` audit** (numbers only) on every Track C and anchor wav folder, reported next to the tables. It is descriptive only.
5. The `lufs` value is in every `config.json`, and `load_counts` never mixes configurations.
6. **For the PREREG 5.4 work:** one global loudness rule for UTMOSv2 across all systems, ground truth included (a decision of that work). MCD without c0, F0 and ECAPA are essentially level-invariant.

---

## 8. Login-node steps (one process at a time, CPU only; from the repository root, `$ROOT`)

```bash
# 1. env (about 10 min; includes the CPU tests). D9 fallback: add --transformers 5.3.0
bash envs/trackc/omnivoice/setup_env.sh

# 2. weights (background, with logs; ungated repos, token=False; every file size + sha256 checked)
nohup envs/eval/.venv/bin/python -m recipes.trackc.run download --model omnivoice > logs/trackc_download_omnivoice.log 2>&1 &
#    after it has finished (3.27 GB), and only if D2 is approved (1.35 GB):
nohup envs/eval/.venv/bin/python -m recipes.trackc.run download --model f5uz > logs/trackc_download_f5uz.log 2>&1 &

# 3. text checks (counts only; D5). MMS on both sets:
envs/vits/.venv/bin/python -m recipes.trackc.run check-text --system trackc_mms_zeroshot --texts data/manifests/feruza_test.jsonl --write experiments/trackc/text_check/mms_feruza_test.json
envs/vits/.venv/bin/python -m recipes.trackc.run check-text --system trackc_mms_zeroshot --texts data/tts_eval/tts_eval_v1.jsonl --write experiments/trackc/text_check/mms_tts_eval.json
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run check-text --system trackc_omnivoice_design --texts data/manifests/feruza_test.jsonl --write experiments/trackc/text_check/omnivoice_feruza_test.json
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run check-text --system trackc_omnivoice_design --texts data/tts_eval/tts_eval_v1.jsonl --write experiments/trackc/text_check/omnivoice_tts_eval.json
envs/f5/.venv/bin/python -m recipes.trackc.run check-text --system trackc_f5uz_fzref --texts data/manifests/feruza_test.jsonl --write experiments/trackc/text_check/f5uz_feruza_test.json
envs/f5/.venv/bin/python -m recipes.trackc.run check-text --system trackc_f5uz_fzref --texts data/tts_eval/tts_eval_v1.jsonl --write experiments/trackc/text_check/f5uz_tts_eval.json
#    D5: both MMS files show items_with_oov 0 -> --mms-oov error (default); otherwise --mms-oov drop on both sets.

# 4. system cards (experiments/<system>/trackc.json; numbers, hashes, licences; never text)
envs/vits/.venv/bin/python -m recipes.trackc.run card --system trackc_mms_zeroshot --decision D-0NN
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run card --system trackc_omnivoice_design --decision D-0NN
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run card --system trackc_omnivoice_fzref --decision D-0NN
envs/f5/.venv/bin/python -m recipes.trackc.run card --system trackc_f5uz_fzref --decision D-0NN

# 5. queue for the approved systems (review it; files are append-only once submitted)
envs/eval/.venv/bin/python -m recipes.trackc.run plan-queue --systems trackc_mms_zeroshot trackc_omnivoice_design trackc_omnivoice_fzref trackc_f5uz_fzref --decision D-0NN --out queues/trackc1

# 6. the DECISIONS entry (operator) BEFORE submitting; then, when the cluster is free (D6 option A):
UZTTS_FOREIGN_GPU_OK_MIB=8192 bash tools/cluster/submit.sh trackc1 queues/trackc1 --time 0-04:00:00
```

Notes on these steps:
- **Which env runs what.** Every command runs in the env named for it. `download`, `levels` and `plan-queue` import no torch. `card` for P1 systems reads the reference clip (numpy and soundfile).
- **Checks inside the steps.** `setup_env.sh` step 5 (`check-env`) checks:
  - torch `2.14.1+cu132`;
  - transformers 5.21.0, or 5.3.0 under D9;
  - `HiggsAudioV2TokenizerModel`;
  - omnivoice 0.2.1 and its generation defaults;
  - the `generate` arguments;
  - `_resolve_instruct("female")` and `_resolve_language("uz")`;
  - every installed omnivoice file against the wheel RECORD (`omnivoice_source.json`).

  It needs no weights. The `card` checks the safetensors headers (tensor count, elements, F5 key prefix and embedding rows) against the pins once the weights are on disk.
- **Optional `--retry ATTEMPTS WAIT_S`.** `plan-queue --retry 3 600` wraps every line in `tools/cluster/retry.sh`, as D-041 did after training. The default has no wrapper, like eval1a. The adapter's own abort on a CUDA error exits 1, so a retry resumes it.

## 9. Queue `queues/trackc1` (generated by `plan-queue` for all four systems)

`gpu0.txt`:
```text
# Track C evaluation (D-04x, recipes/trackc/README.md), lane 0: MMS zero-shot, anchors ground truth + Matcha B_full at -23 LUFS, then OmniVoice smoke + voice design (P0).
# TTS-Eval = data/tts_eval/tts_eval_v1.jsonl (D-037). Primary scoring --lufs -23 (<set>_scores_lufs23), sensitivity raw (<set>_scores). Relaxed check (D-038):
#   UZTTS_FOREIGN_GPU_OK_MIB=8192 bash tools/cluster/submit.sh trackc1 queues/trackc1 --time 0-04:00:00
# Planned lane time ~2.27 h (generated by python -m recipes.trackc.run plan-queue).
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth --ckpt models/mms_tts_uzb_cyrillic/hf --texts data/tts_eval/tts_eval_v1.jsonl --out experiments/trackc_mms_zeroshot/eval/tts_eval
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_mms_zeroshot/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 --out experiments/trackc_mms_zeroshot/eval/tts_eval_scores_lufs23 --system trackc_mms_zeroshot
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_mms_zeroshot/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --out experiments/trackc_mms_zeroshot/eval/tts_eval_scores --system trackc_mms_zeroshot
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth --ckpt models/mms_tts_uzb_cyrillic/hf --texts data/manifests/feruza_test.jsonl --out experiments/trackc_mms_zeroshot/eval/feruza_test
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_mms_zeroshot/eval/feruza_test --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/trackc_mms_zeroshot/eval/feruza_test_scores_lufs23 --system trackc_mms_zeroshot
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_mms_zeroshot/eval/feruza_test --refs data/manifests/feruza_test.jsonl --out experiments/trackc_mms_zeroshot/eval/feruza_test_scores --system trackc_mms_zeroshot
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs data/processed/feruza/wav16k --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/reference_audio/feruza_test_scores_lufs23 --system ground_truth
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m4_matcha_B_full_s1/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 --out experiments/m4_matcha_B_full_s1/eval/tts_eval_scores_lufs23 --system m4_matcha_B_full_s1
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m4_matcha_B_full_s1/eval/feruza_test --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/m4_matcha_B_full_s1/eval/feruza_test_scores_lufs23 --system m4_matcha_B_full_s1
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m4_matcha_B_full_s2/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 --out experiments/m4_matcha_B_full_s2/eval/tts_eval_scores_lufs23 --system m4_matcha_B_full_s2
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m4_matcha_B_full_s2/eval/feruza_test --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/m4_matcha_B_full_s2/eval/feruza_test_scores_lufs23 --system m4_matcha_B_full_s2
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m4_matcha_B_full_s3/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 --out experiments/m4_matcha_B_full_s3/eval/tts_eval_scores_lufs23 --system m4_matcha_B_full_s3
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m4_matcha_B_full_s3/eval/feruza_test --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/m4_matcha_B_full_s3/eval/feruza_test_scores_lufs23 --system m4_matcha_B_full_s3
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run smoke --system trackc_omnivoice_design --device cuda --out experiments/trackc_smoke/trackc_omnivoice_design
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run synth --system trackc_omnivoice_design --device cuda --texts data/tts_eval/tts_eval_v1.jsonl --out experiments/trackc_omnivoice_design/eval/tts_eval
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_omnivoice_design/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 --out experiments/trackc_omnivoice_design/eval/tts_eval_scores_lufs23 --system trackc_omnivoice_design
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_omnivoice_design/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --out experiments/trackc_omnivoice_design/eval/tts_eval_scores --system trackc_omnivoice_design
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run synth --system trackc_omnivoice_design --device cuda --texts data/manifests/feruza_test.jsonl --out experiments/trackc_omnivoice_design/eval/feruza_test
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_omnivoice_design/eval/feruza_test --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/trackc_omnivoice_design/eval/feruza_test_scores_lufs23 --system trackc_omnivoice_design
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_omnivoice_design/eval/feruza_test --refs data/manifests/feruza_test.jsonl --out experiments/trackc_omnivoice_design/eval/feruza_test_scores --system trackc_omnivoice_design
```

`gpu1.txt`:
```text
# Track C evaluation (D-04x), lane 1: F5 Uzbek (mrmuminov, P1 = D-F5-6 reference, D-F5-5 durations, D-F5-9 settings, EMA weights), anchors m6_f5 A/Asyl at -23 LUFS, then OmniVoice with the P1 reference.
# Planned lane time ~2.92 h (generated by python -m recipes.trackc.run plan-queue).
envs/f5/.venv/bin/python -m recipes.m6_f5.run synth --ckpt models/trackc/f5_uzbek/hf/model.safetensors --weights ema --variant A --vocab models/trackc/f5_uzbek/hf/vocab.txt --device cuda --texts data/tts_eval/tts_eval_v1.jsonl --durations experiments/m6_f5_durations/tts_eval.json --out experiments/trackc_f5uz_fzref/eval/tts_eval --sr 16000
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_f5uz_fzref/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 --out experiments/trackc_f5uz_fzref/eval/tts_eval_scores_lufs23 --system trackc_f5uz_fzref
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_f5uz_fzref/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --out experiments/trackc_f5uz_fzref/eval/tts_eval_scores --system trackc_f5uz_fzref
envs/f5/.venv/bin/python -m recipes.m6_f5.run synth --ckpt models/trackc/f5_uzbek/hf/model.safetensors --weights ema --variant A --vocab models/trackc/f5_uzbek/hf/vocab.txt --device cuda --texts data/manifests/feruza_test.jsonl --durations experiments/m6_f5_durations/feruza_test.json --out experiments/trackc_f5uz_fzref/eval/feruza_test --sr 16000
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_f5uz_fzref/eval/feruza_test --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/trackc_f5uz_fzref/eval/feruza_test_scores_lufs23 --system trackc_f5uz_fzref
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_f5uz_fzref/eval/feruza_test --refs data/manifests/feruza_test.jsonl --out experiments/trackc_f5uz_fzref/eval/feruza_test_scores --system trackc_f5uz_fzref
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m6_f5_A_s1/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 --out experiments/m6_f5_A_s1/eval/tts_eval_scores_lufs23 --system m6_f5_A_s1
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m6_f5_A_s1/eval/feruza_test --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/m6_f5_A_s1/eval/feruza_test_scores_lufs23 --system m6_f5_A_s1
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m6_f5_Asyl_s1/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 --out experiments/m6_f5_Asyl_s1/eval/tts_eval_scores_lufs23 --system m6_f5_Asyl_s1
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/m6_f5_Asyl_s1/eval/feruza_test --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/m6_f5_Asyl_s1/eval/feruza_test_scores_lufs23 --system m6_f5_Asyl_s1
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run smoke --system trackc_omnivoice_fzref --device cuda --out experiments/trackc_smoke/trackc_omnivoice_fzref
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run synth --system trackc_omnivoice_fzref --device cuda --texts data/tts_eval/tts_eval_v1.jsonl --out experiments/trackc_omnivoice_fzref/eval/tts_eval
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_omnivoice_fzref/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 --out experiments/trackc_omnivoice_fzref/eval/tts_eval_scores_lufs23 --system trackc_omnivoice_fzref
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_omnivoice_fzref/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --out experiments/trackc_omnivoice_fzref/eval/tts_eval_scores --system trackc_omnivoice_fzref
envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run synth --system trackc_omnivoice_fzref --device cuda --texts data/manifests/feruza_test.jsonl --out experiments/trackc_omnivoice_fzref/eval/feruza_test
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_omnivoice_fzref/eval/feruza_test --refs data/manifests/feruza_test.jsonl --lufs -23 --out experiments/trackc_omnivoice_fzref/eval/feruza_test_scores_lufs23 --system trackc_omnivoice_fzref
envs/eval/.venv/bin/python -m eval.score --device cuda --wavs experiments/trackc_omnivoice_fzref/eval/feruza_test --refs data/manifests/feruza_test.jsonl --out experiments/trackc_omnivoice_fzref/eval/feruza_test_scores --system trackc_omnivoice_fzref
```

How the queue is built:
- In each lane, a synthesis line comes first and its two scoring lines follow it.
- **OmniVoice comes last in both lanes.** In lane 0 its smoke and synthesis follow MMS and the ground-truth / Matcha anchors; in lane 1 they follow F5-uz and the m6_f5 anchors. A failing smoke or an aborted OmniVoice run exits 1, and job.sbatch stops a lane at its failing line, so this order means OmniVoice can only stop OmniVoice lines.
  - **Deviation from the design draft (§7.3):** the draft put the lane-0 smoke first, which would let an OmniVoice smoke failure block MMS and every lane-0 anchor. It was moved for the reason the draft itself gives for lane 1. Every line is unchanged; only the order differs, and a test enforces it.
- `--mms-oov drop` appends `--oov drop` to both MMS synthesis lines.
- Without F5-uz or the P1 condition, `plan-queue` drops those lines. The m6_f5 anchors then stay alone in lane 1.
- The F5-uz line uses the D-F5-6 reference through `data/processed/f5/reference.json`, the default of `recipes.m6_f5.run synth`. `use_durations` checks that reference against the durations file.

## 10. Time, memory, offline (D-023, D-024, D-030, D-038)

- **Time.** eval1a ran 85 lines in 75 min. F5 TTS-Eval synthesis takes about 30 min, and OmniVoice about 10–25 min per set. The planning figure is about 2.3 h for lane 0 and 2.9 h for lane 1 (a test keeps each lane ≤ 3.5 h). The time limit is `--time 0-04:00:00`.
- **Memory.** Each queue line is one process. Models load one at a time, and there are **no DataLoaders or worker processes**. job.sbatch sets OMP/BLAS to 4.
  - Expected commit: OmniVoice ≲ 5 GB, F5-uz ≲ 4 GB, MMS ≲ 2 GB, eval.score ≲ 6 GB (navai). Two lanes come to ≲ 12 GB.
  - Before submitting, check `CommitLimit − Committed_AS ≥ 16 GiB`.
  - VRAM: OmniVoice fp16 at batch 1 is well under 10 GB (the smoke records it), and navai uses 9.8 GiB.
- **Offline.**
  - Queue lines already run with `HF_HUB_OFFLINE=1` and `HF_HOME=.cache/hf`. The adapter also sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before loading.
  - The adapter refuses a model folder without `audio_tokenizer/`, or one that does not match `download.json` and the pins (sizes always; the two safetensors are re-hashed once per process; every file with `--verify`).
  - It never calls clone mode without the transcript, and it aborts if `_asr_pipe` was loaded.
- **RTF, VRAM and parameter counts.** The values in `synth.json` / `smoke.json` may come from a shared GPU (relaxed D-038 mode). They are not used for the PREREG 5.4 table, which needs a clean measurement later (D-039 §9).
- **Abort policy of the OmniVoice adapter.** All labels are written without any message text.
  - CUDA out of memory or a device error → status `aborted`, exit 1, wavs kept; a rerun resumes.
  - Any other exception → failure `error_<type>`.
  - Empty or non-finite output → failure `empty` / `non-finite output`, no file.
  - 10 failures in a row, or more than max(10, 5 % of items) failures → `aborted` (a broken-setup guard; `--max-fail-frac` raises it only after a DECISIONS entry).
  - SIGTERM → status `stopped`, exit 143.

## 11. OmniVoice `synth.json` (read by `eval.score`)

`failures` is a list of `{"id", "reason"}`, the VITS / Matcha format that `eval.score.synth_failures` reads. The labels pass through `eval.audio.safe_reason`, and a test runs `eval.score` on the adapter's output raw and at −23 LUFS. MMS and F5-uz keep their recipes' own `synth.json` (VITS: list; F5: `{id: reason}`), which eval.score already reads.

The other keys:
- **Model provenance:** `system`, `model_repo`, `model_revision`, `model_dir`, `model_files_sha256` (from download.json), `model_info` (parameter counts, attention implementation, sampling rate, load time).
- **Code:** `code` (installed omnivoice version, wheel sha256, tag commit, `adapter_sha256` of every `recipes/trackc/*.py`).
- **Environment and licence:** `env` (versions, GPU, lock sha256), `licence`.
- **Inputs:** `texts`, `texts_sha256`, `ids_file`, `ids_sha256`, `n_items`.
- **Settings:** `params` (mode, instruct, language, `gen`, speed / duration / normalize_text, dtype, batch size, seed, seed rule, text rule, `ref` provenance for P1, sample rates, resampler, clip rule, subtype, estimate rule), `limits`.
- **Run state:** `status` (`running` / `done` / `aborted` / `stopped`), `abort_reason`, `n_written` (wavs present), `n_written_session`, `n_skipped`, `n_failed`.
- **Per utterance:** `utterances` with `id`, `duration_s`, `rtf`, `n_chars`, `peak_pre_clip`, `clipped_frac`, `est_s`, `est_long` and `seed`.
- **Session facts:** `asr_pipe_loaded`, `peak_vram_gib`, `rtf_total`, `wall_s`, `fail_limit`, `started_at` / `finished_at`, and `sessions` (one entry per run).

A rerun resumes only if `system`, `model_files_sha256`, `params`, `texts_sha256` and `ids_sha256` are all unchanged; otherwise use a new `--out` or `--overwrite`. Wavs without a synth.json are refused. synth.json exists with status `running` before the first wav and is rewritten every 20 items.

## 12. Post-job checks (login node, JSON only)

- Every `synth.json` has a final status (`done` for OmniVoice, `completed` for F5-uz, and VITS writes its summary at the end), and `n_written + len(failures) == n_items`.
- **OmniVoice:**
  - `model_files_sha256` equals `download.json`;
  - `params` equals `pins.SYSTEMS` + `OMNIVOICE_GEN`;
  - `asr_pipe_loaded == false`;
  - the smoke's `passed == true`.
- **MMS:** `weights_sha256 == ef0592f8…fcc7`; params 0.667 / 0.8 / 1.0, seed 1234; `oov` as decided under D5.
- **F5-uz:**
  - `ckpt_sha256 == 792532b5…`, `params.weights == "ema"`, `variant A`, and `ref_audio_sha256` starting with `42d3dcc7`;
  - `durations_sha256` equal to the D-041 internal values (tts_eval `42790ebf…`, feruza_test `6e892b9f…`);
  - failures are **exactly the 9 `too_long` ids** on TTS-Eval and 0 on test.
- Every score `config.json` has `lufs == -23` for `_scores_lufs23` folders and `null` for `_scores` folders, with the judge identity of D-039 §2.
- Run `levels` on every Track C and anchor wav folder (section 7, item 4), for example:
  `nice -n 10 envs/eval/.venv/bin/python -m recipes.trackc.run levels --wavs experiments/trackc_omnivoice_design/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --write experiments/trackc/levels/trackc_omnivoice_design_tts_eval.json`
- **Privacy:** the `utterances.jsonl` of every `feruza_test_*` folder and all P1 wavs stay on the cluster. Only numbers go to git (RUNBOOK §7 count-only scan).

## 13. Analysis keys (fixed now; descriptive, no prespecified tests, no Holm)

The analysis script will be `tools/analysis/analysis_trackc.py`, written after the job. It reads score folders only and writes `results/trackc/trackc_stats.json`, numbers only.

- **Per system and set.** For each system *s*, each set *X* ∈ {`tts_eval`, `tts_eval_le30` (the 991 ids, list sha `c70d637b…`, D-041 §7), `feruza_test`} and each form *F* ∈ {`lufs23` (primary), `raw`}, it reports:
  - macro CER over the 3 judges and the per-judge CER;
  - WER, SylER, and the failure rate (CER > 0.5);
  - synthesis failures, and the counts of `duration_s > 25` and of `long` clips;
  - a sentence-bootstrap 95% CI (B = 10 000) with rng key `trackc|<X>|cer|<F>|<s>` and seeds `(1,)`.
- **Descriptive paired contrasts** use `eval.decision.contrast` with seeds `(1,)` on both sides, so the bootstrap is sentence-paired:
  - `trackc|tts_eval_le30|cer|lufs23`, a=`trackc_f5uz_fzref`, b=`m6_f5_A`. They share the base, prompt, durations and settings, and differ in the fine-tune data and in EMA vs online weights.
  - `trackc|<X>|cer|lufs23`, a=`trackc_omnivoice_fzref`, b=`trackc_omnivoice_design` (the prompt effect).
- The Matcha anchors (3 seeds) appear as per-system rows only. There is no Track C vs Matcha contrast, because the seed structure differs.
- **Reporting rules:**
  - every table is labelled "uncontrolled comparison";
  - no "best Uzbek TTS" claim;
  - P0 rows carry the voice-mismatch caveat on FeruzaSpeech-test numbers (judge familiarity with the Feruza voice, D-007 / D-039 §8);
  - the 991-id subset is used for any comparison that involves an F5-family row.

## 14. Privacy

- Logs, `synth.json`, `smoke.json`, `trackc.json`, `check-text` and `levels` outputs hold ids, characters, code points, counts, hashes and numbers only.
- Exception messages are never stored or printed, because they can contain the input; only `error_<type>` labels are kept.
- The omnivoice logger is held at WARNING, because its DEBUG lines print the text.
- The P1 transcript reaches the model only and is stored as `text_sha256`.
- Tests put a sentinel into input and reference texts and assert that it appears in no output file and on neither stdout nor stderr.
- The smoke sentences are our own (`pins.SMOKE_SENTENCES`). A test asserts that they share no 6-gram with TTS-Eval; it computes a count only.

## 15. Files and tests

| File | Content |
|---|---|
| `pins.py` | repos, revisions, file sizes and sha256 values, safetensors header facts, the code pin and RECORD fingerprint, `OMNIVOICE_GEN` / `OMNIVOICE_CALL`, `SYSTEMS`, training-data statements, anchors, smoke sentences |
| `common.py` | items / ids, seeds, `to_out` (soxr VHQ + clip), atomic PCM16 writes, `SynthDir` (resumable synth.json), `load_f5_reference` / `provenance`, `env_info`, `safe_label`, `is_device_error` |
| `omnivoice_synth.py` | `check_model_dir`, `load`, `build_voice`, `synthesize`, `smoke` |
| `text.py` | `check_mms`, `check_omnivoice`, `check_f5uz`, `run_check`, `collect_checks`, `oov_decision` |
| `download.py` | the login-node downloader (`token=False`, verification, `download.json`) |
| `envcheck.py` | `check_env`, `gen_config_mismatches`, `verify_record` |
| `card.py` | system cards and `safetensors_summary` |
| `levels.py` | the loudness / level audit |
| `plan.py` | queue lines, lane time, append-only `write_queue` |
| `run.py` | the CLI (`build_parser()` exposed for the queue tests) |
| `testing.py` | `FakeOmniVoice`, `FakeGenConfig` and fake model / reference trees for the tests |
| `envs/trackc/omnivoice/` | `requirements.in`, `omnivoice.hashes.txt`, `setup_env.sh` (generated on the cluster: `.venv/`, `requirements.lock`, `check_env.json`, `omnivoice_source.json`) |

The tests are `tests/test_trackc_{pins,common,omnivoice,text,download,levels,plan,env}.py`. They use fakes only (no weights, no network, no GPU), and `omnivoice` is never imported on the laptop. Run them on the laptop with:

`.venv/Scripts/python.exe -m pytest tests/test_trackc_*.py tests/test_eval_score.py -q`

## 16. Not done here

- **The PREREG 5.4 metrics.** UTMOSv2 (with the eval_notes §5 pins), MCD-DTW, log-F0 RMSE, V/UV, ECAPA and the duration ratio are a separate task. The Track C wav folders are its input. P0 rows are flagged speaker-mismatched, and P1 ECAPA is "prompt-cloning similarity".
- A clean RTF / VRAM / parameter-count measurement for the PREREG 5.4 table (D-039 §9).
- `tools/analysis/analysis_trackc.py`, which is written after the job (section 13).
- Re-admitting Gapiring or the Chatterbox LoRA. Either would need a new DECISIONS entry before any of its outputs exist.
