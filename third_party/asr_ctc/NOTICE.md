# third_party/asr_ctc: provenance

Minimal copies of code from the authors' CTC ASR code base, needed to load and run its LARGE char CTC model (`experiments/large_char_s1`, XLS-R 300M + linear CTC head) and its text normalizer. The same code loads the CORE char model (`experiments/core_char_s1`), one of the evaluation judges. The code is copied into this repo and is never imported from the ASR folder at runtime (CONTRACTS 3.4, DECISIONS D-002). The ASR folder is read-only. Nothing in it was written, created or deleted.

The sources are the laptop copies under `$ASR_ROOT/` (the ASR folder; environment variable `UZTTS_ASR_ROOT`). The run's `experiments/large_char_s1/code_snapshot.zip`, written on the cluster when training started, holds byte-identical copies of `src/text/normalize.py`, `src/units/base.py`, `src/units/char.py`, `src/train.py`, `src/data/loader.py`, `src/models/ctc.py` and `configs/respellings.yaml` (checked 2026-11-27 by sha256). `src/eval/evaluate.py` was written after training and is not in the snapshot; only its `load_run` checks are used here.

| File here | Source file | Source sha256 | What was copied | Changes |
|---|---|---|---|---|
| `normalize.py` | `src/text/normalize.py` | `6e4ae383544ecb26fab4054b3a0f23e53e1355b9eaf5beac80e0786137286dc5` | Normalization steps 0–9: character classes, `_fix_apostrophes`, `_normalize_base`, `_respell_with`, `normalize`, `normalize_hypothesis` | Manifest/CLI machinery and report-only bookkeeping (`_hit`, diagnostics) removed. The step-9 respelling table is a constant `{}`, the value of the ASR `configs/respellings.yaml` (`respellings: {}`, `final: true`; file sha256 `67c33d85c5e4662909fc18dc0f8003d80267de0d73acfbf061a5a552914f1ce8`). Step 10 (loanword exclusion) is not used, because it applies to ASR manifests only. |
| `units.py` | `src/units/base.py` | `83e3c90fb3e9a82c93ac8fc4faa819566d372a18d483d0a442a1bc490397fea3` | `BLANK`, `WORD_SEP`, `conv_output_frames`, `ctc_required_frames`, `decode_tokens`, `VocabTokenizer`, `read_meta`, `read_vocab` | `src.common.fsutil` helpers were replaced by equivalent local functions. |
| `units.py` | `src/units/char.py` | `4b5b8db911b27dd842c08086441f99d573fe759c04ce71aff49ffb96da528042` | `CharTokenizer` (`encode`, `unknown_units`, `load`) | `build` and `save` were not copied. `load` also checks `kind == "char"`. |
| `units.py` | `src/train.py` | `dff1af90b68996188f72878d5e686fd6405805c438b4ec8ba1a20f6caecfc66e` | `dir_sha256` (tokenizer folder hash) | None. |
| `features.py` | `src/data/loader.py` | `08b5b7c6dcc4284b6fd500f314988efd9a0ada8538f274bd0ff1ff79ca8572ff` | `NORM_EPS`, `zero_mean_unit_var`, `collate_audio` | None. |
| `model.py` | `src/models/ctc.py` | `3d2ddec72e7700eb562fba3212f067fae72b3762fe5bbd3e0b482c21ba451836` | `BLANK_ID`, `config_overrides`, `output_lengths`, `greedy_ids` | `build_model_offline` builds `Wav2Vec2ForCTC` from a local XLS-R `config.json` plus the run's overrides, instead of calling `from_pretrained`, so no Hub access and no encoder weights are needed. |
| `model.py` | `src/eval/evaluate.py` | `e7925fbff671166af1f9ea5399e59511c7566e61ddd8f3b1d7c064aff4ceee6a` | `load_run` checks: `best_model.pt` sha256 against `best.json`, tokenizer folder sha256 and vocab size against `run_manifest.json`, strict `load_state_dict` | The model settings, precision and `normalize_audio` are read from `run_manifest.json` (`config`), not by re-parsing `run.yaml`. On the CPU the default precision is fp32. |
| `model.py` | `src/train.py` | (as above) | The `_eval_batch` decode path: `log_softmax(logits.float())`, `output_lengths`, argmax, `greedy_ids`, `decode` + `normalize_hypothesis` | Batched helper methods on `LoadedCtc`. |

## Encoder configuration

`prep.feruza --steps copy_asr` copies `config.json` of `facebook/wav2vec2-xls-r-300m` at the pinned revision `1a640f32ac3e39899438a2931f9924c02f080a54` from the ASR project's HF cache into `models/asr/large_char_s1/encoder/config.json`. The step looks for it under `--asr-hf-home` when given, else under the `HF_HOME` the training run recorded (`run_manifest.json` `repro.env.HF_HOME`), then under `$ASR_ROOT/.cache/huggingface`, the default of ASR `src/settings.py`. Both are the same folder on the cluster. On the laptop the file's sha256 is `0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac`. Every weight comes from `best_model.pt`, so the 1.27 GB pretrained encoder weights are never needed.

## Verification

- `tests/test_prep_asr.py` builds a tiny random model through the same code path. It checks the sha256 refusals and the batched/padded log-probs.
- With `UZTTS_SLOW=1`, the real `large_char_s1` model is loaded on the laptop CPU, read in place from `$ASR_ROOT`. The strict state-dict load succeeds, the vocab has 30 entries, and 2 s of audio give `(99, 30)` log-probs.
- In a one-off check on 8 FLEURS test clips, the frame counts were identical to the ASR project's stored predictions. The greedy hypotheses were identical for 5/8 clips in fp32 and differed by 1.05 % of characters overall; the stored predictions were made with bf16 autocast on an A100. With CPU bf16, 2 of the 3 differing clips matched exactly.

## Licence

The CTC ASR code base is the authors' own project, so these copies have the same rights holder as the rest of this repository. They are distributed under the licence of this repository (Apache-2.0, see `LICENSE` and `NOTICE` at the repository root). The LARGE char and CORE char models are not part of this release. The LARGE char model was trained on USC, Common Voice and other corpora. It is used here only as an internal alignment, filtering and checkpoint-selection tool. Any transcripts it produces for FeruzaSpeech stay under `data/` and are not committed.
