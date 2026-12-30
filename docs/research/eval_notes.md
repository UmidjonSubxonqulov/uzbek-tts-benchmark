# Upstream facts for the evaluation toolkit (judges, scoring, statistics, UTMOSv2)

Research notes, written 2026-11-27, for the eval toolkit that implements PREREG v1.0 §3–§5 (frozen; nothing here changes it).
- Sources: the Hugging Face API (`/api/models/...`, `/refs`, `/tree`, `/commits`), raw files at pinned revisions, GitHub API and raw files, arXiv 2607.10371, and the authors' CTC ASR code base and ASR models (read-only; their folder is `$ASR_ROOT` below).
- Only small text files (configs, code, cards) were fetched, into a temporary folder. No weights or datasets were downloaded.
- Local probes ran in the laptop venv (torch 2.14.1+cpu, transformers 5.21.0). The probe packages hydra-core 1.3.2, omegaconf 2.3.0, sentencepiece 0.2.3 and jiwer 4.0.0 were installed into `.cache/eval_research_pkgs/`, not into `.venv`. That folder can be deleted.
- GigaAM's downloaded `modeling_gigaam.py` was not run locally, so the GigaAM facts below come from reading the code only (§1.9).
- Nothing here contains FeruzaSpeech text. The example sentences were written for these notes.

---

## 0. Findings to read first

| # | Finding | Consequence for the eval toolkit |
|---|---|---|
| 1 | GigaAM `transcribe(path)` and `prepare_wav` decode audio with an **`ffmpeg` subprocess** (`load_audio`). The cluster has no ffmpeg. | Do not call `transcribe()`. Read wavs with soundfile and call `asr.forward(wav, lengths)` + `asr.decoding.decode(asr.head, enc, enc_len)` (§1.6). This is the same tensor path that `transcribe_longform` uses internally. |
| 2 | On CUDA, GigaAM's `GigaAM.forward` **hard-codes `torch.autocast(dtype=torch.float16)`** for the encoder (fp32 only on CPU). | Precision is fixed by upstream; record it. For fp32, call `asr.preprocessor` + `asr.encoder` yourself outside autocast (a declared change). |
| 3 | `modeling_gigaam.py` imports `hydra`, `omegaconf`, `sentencepiece`, `soundfile`, `torchaudio` and `huggingface_hub` **at module import**, even though `large_ctc` uses none of the SentencePiece paths. | `envs/eval` needs `hydra-core`, `omegaconf` and `sentencepiece`. pyannote, flash_attn and einops are imported lazily and are not needed. |
| 4 | **CORE char has 29 tokens: `<blank>`, `|`, 25 letters `a-z` without `w`, `ʻ`, `ʼ`.** LARGE char has 30 tokens (it has `w`). `prep.asr.load_model` refuses any vocab ≠ `prep.textunits.ASR_CHARS`, which includes `w`. | The judge must call `third_party.asr_ctc.model.load_char_model` directly, with its own alphabet check (§3.3). Do not reuse `prep.asr.load_model` for CORE. |
| 5 | `navai-uz/whisper-medium-uzbek`: the weights at the current head were uploaded in commit `a4082b92…` (2026-07-18), titled "**HPO-winner medium (t1 ep10, lr 1.2e-5, selected on 4-domain test)**". Commit `5fe14ed2…` says "HPO tuned on USC val, final selection on 4-domain benchmark". The current card says selection used "validation WER over a held-out USC split". The 4-domain benchmark includes the FeruzaSpeech test split. FeruzaSpeech is **excluded from training** (card and NOTICE). | This is consistent with D-007. The selection set of this judge contains the FeruzaSpeech test split, so it can affect absolute numbers on our *secondary* test set (FeruzaSpeech test). It cannot bias contrasts, because the judge is fixed across systems. Mention it in the paper. |
| 6 | **All three judges saw USC audio in training**: GigaAM's Uzbek fine-tuning lists the USC corpus; navai trained on USC v1; CORE = USC + Common Voice 27.0. | For H4b (USC pretraining), no judge is independent of the pretraining corpus. The TTS voice is still FeruzaSpeech, so the effect is probably small. State it as a limitation. |
| 7 | CORE char (judge) and LARGE char (checkpoint-selection ASR) are the **same architecture and code** (XLS-R 300M + linear CTC, same tokenizer kind). LARGE's training data is a superset of CORE's (LARGE = CORE + UzbekVoice-filtered). | CORE is the judge most correlated with the selection model. The 2-of-3 sign rule (PREREG 5.1) partly guards against this. Report per-judge Δ as PREREG 5.3 requires. |
| 8 | **Batch composition alone can change greedy hypotheses in bf16** (measured with the authors' ASR models; the share is quoted in the docstring of `eval/judges.py`). | Each TTS system's audio has different durations, so batches would differ between systems. Decode every clip alone (batch 1), or with a batch composition that is fixed by sentence id and identical for every system. For CORE, batch 1 costs nothing (§3.5). |
| 9 | navai Whisper's `WhisperFeatureExtractor` **truncates to 30 s by default** (`n_samples 480000`). A broken TTS output longer than 30 s would be scored on its first 30 s only. | Detect clips over 30 s and use the long-form path (§2.6), or record them. PREREG treats only empty or non-finite outputs as failures, so long outputs must still be transcribed. |
| 10 | UTMOSv2 (optional) constructs `facebook/wav2vec2-base` and timm `tf_efficientnetv2_s.in21k_ft_in1k` **with `from_pretrained` / `pretrained=True` by repo id**. `get_ssl_output_shape` only accepts the literal repo-id string. `create_model` auto-downloads its checkpoint with `wget`. | Pre-populate an HF cache with both backbones and pass `checkpoint_path=` explicitly; never let it auto-download (§5). |

---

## 1. Judge 1: GigaAM-Multilingual `large_ctc`

### 1.1 Identity and revision
- Repo: https://huggingface.co/ai-sage/GigaAM-Multilingual. Licence MIT (card `license: mit`; GitHub https://github.com/salute-developers/GigaAM is MIT too).
- The variants are **git branches**, selected with `revision=`. From `GET https://huggingface.co/api/models/ai-sage/GigaAM-Multilingual/refs` (2026-11-27):

  | Branch | Commit | What it is |
  |---|---|---|
  | **`large_ctc`** | **`3905cd51c3ed4e88c8edf33f3302969ba480a327`** ("large_ctc variant", 2026-07-14T05:38:21Z) | **600M ASR with character CTC: the PREREG judge** |
  | `large_ssl` | `c459e9d21c1c61a0d4b83fc37c1b5cadd1657506` | 600M SSL encoder only |
  | `ctc` (= `main`) | `2f8a57144e6ec3adfd32fe0484d9ea9913305bc8` | 220M ASR with CTC |
  | `ssl` | `ac7c6db08133f83478451a659f8470ee8ab47a2d` | 220M SSL encoder |

  Commit history of `large_ctc`: `14a55fb5` initial → `2f8a5714` "GigaAM Multilingual" → `3905cd51` "large_ctc variant".
- `config.json` at `3905cd51` names the model `"model_name": "multilingual_large_ctc"` and `"model_class": "ctc"`. This is the same name the `gigaam` pip package uses.
- Paper: Kuzmenko et al., "GigaAM Multilingual: Foundation Model for Underrepresented Languages", arXiv:2607.10371 (https://arxiv.org/abs/2607.10371).

### 1.2 Files at `3905cd51c3ed4e88c8edf33f3302969ba480a327`

| File | Size (B) | sha256 |
|---|---|---|
| `config.json` | 2 631 | `5ea1089c77b60e094352d7fb7bfb6580906b380c4dc7053edb4f7f0a1f59c172` |
| `modeling_gigaam.py` | 72 778 | `6d02e640fbb5738ab11c030520a68654ef32f4ff363723db10534cf8b5d5c0e7` |
| `pytorch_model.bin` (LFS) | 2 341 592 643 | `c3fabefb50b41f08f4d7ad44e02c26c37d242882704cdcca2ebd98e45eff73d1` (LFS oid = sha256) |
| `README.md` | 4 454 | `097997908f232ec01f47f5155a462ad0b5aa9f1383594827903f46290e6b57bc` |
| `.gitattributes` | 1 519 | (not needed) |

- There is no `tokenizer.model`. `GigaAMModel.__init__` calls `cached_file(..., "tokenizer.model")` only when `decoding.model_path` is in the config, and the `large_ctc` config has no `model_path`, so the char tokenizer is the inline `vocabulary` list.
- The weights are fp32: 2.34 GB ÷ 4 bytes ≈ 585M parameters, consistent with the card's "600M".

### 1.3 Model facts (from `config.json` and `modeling_gigaam.py`)
- **Input:** **16 kHz** mono float waveform in [-1, 1] (`SAMPLE_RATE = 16000`; `load_audio` gives int16/32768).
- **Features:** `FeatureExtractor`, which is torchaudio `MelSpectrogram(sample_rate=16000, n_mels=64, win_length=320, hop_length=160, n_fft=320, center=False)` followed by `log(clamp(1e-9, 1e9))`. The waveform is not normalized. torchaudio 2.11.1 still has `transforms.MelSpectrogram` (checked locally).
- **Encoder:** Conformer, 24 layers, d_model 1024, 16 heads, rotary positions (`pos_emb_max_len 5000`), conv1d subsampling ×4, conv kernel 5. Frames are 10 ms × 4 = **40 ms (25 frames/s)**. The 5000-frame positional table covers 200 s.
- **Padding:** for batch > 1 the encoder builds a pad mask and an attention mask (`ConformerEncoder.forward`), so padded batches are supported.
- **Head:** `CTCHead` = Conv1d(1024 → 71, k=1) + `log_softmax`.
- **Decoding:** `CTCGreedyDecoding`. The blank is the **last** id (`blank_id = len(vocab) = 70`). Greedy argmax collapses repeats and drops blanks, and the result is joined with `"".join(vocab[i])`, so the space is a vocabulary symbol.
- **Output alphabet** (`decoding.vocabulary`, 70 symbols): `" "`, ASCII `"'"`, Latin `a`–`z` (including `c` and `w`), Russian Cyrillic `а`–`я` + `ё`, and the Kazakh/Kyrgyz letters `і ғ қ ң ү ұ һ ә ө`.
  - There is **no `ў` and no `ҳ`**, so the model cannot write Uzbek Cyrillic; Uzbek comes out in **Latin**.
  - Output is **lowercase**, has **no punctuation and no digits**, and the apostrophe is **ASCII `'`** for both oʻ/gʻ and tutuq.
  - Russian or Kazakh Cyrillic letters can still appear (code-switching), so the scoring map must handle them (§4).
- **Language:** no language ID, prompt or argument exists. The shared character vocabulary covers en/ru/kk/ky/uz (paper: "a shared character vocabulary across English, Russian, Kazakh, Kyrgyz, and Uzbek").
- **Long audio:** `LONGFORM_THRESHOLD = 25 * 16000`. Only `transcribe()` enforces it (it raises "Too long wav file"). `transcribe_longform` needs pyannote VAD plus an HF token. Our clips are ≤ 20 s. On the tensor path, longer clips are possible up to the 200 s positional limit.
- **Card benchmark** (Uzbek WER %, greedy, refs and hyps lowercased, punctuation removed, numerals→words, > 30 s and digit refs excluded): CV 9.2, FLEURS 7.3, internal 12.7 for Large (10.0 FLEURS for the 220M model).

### 1.4 Training data (paper, HTML v1 Table 2 and text)
- Uzbek fine-tuning data: **313 h open-source** (including the "Uzbek Speech Corpus" = USC, and Common Voice) and **272 h crowd-sourced**, with **0 h synthetic** for Uzbek. Synthetic TTS data was used for kk/ky/ru only.
- FeruzaSpeech is not mentioned. The sources of the 2M-hour pre-training set are not itemized.
- The paper does not state the Uzbek script or apostrophe convention. The vocabulary in §1.3 is the evidence.

### 1.5 Dependencies
- The card recommends `torch==2.10.*`, `torchaudio==2.10.*`, `transformers==5.*`, `hydra-core`, `omegaconf`.
- Our cluster stack is torch 2.14.1+cu132, torchaudio 2.11.1+cu132 and transformers 5.21.0 (the `envs/data` lock). transformers matches the card; torch is newer than recommended, so test it in the smoke run.
- Module-level imports that must exist: `hydra`, `omegaconf`, `numpy`, `soundfile`, `torch`, `torchaudio`, `huggingface_hub`, `sentencepiece`, `transformers`.
- Optional and lazily imported: `pyannote.audio` (long-form), `flash_attn` + `einops` (the `large_ctc` config has `flash_attn: false`).
- `sys.path.append(DIR_NAME)` at import lets hydra resolve `_target_: modeling_gigaam.<Class>`.

### 1.6 Loading and running offline (recommended path)
Download on the login node (the toolkit's `download` subcommand), with a pinned revision and a sha256 check:
```python
from huggingface_hub import snapshot_download
GIGAAM_REV = "3905cd51c3ed4e88c8edf33f3302969ba480a327"
GIGAAM_FILES = {"config.json": "5ea1089c77b60e094352d7fb7bfb6580906b380c4dc7053edb4f7f0a1f59c172",
                "modeling_gigaam.py": "6d02e640fbb5738ab11c030520a68654ef32f4ff363723db10534cf8b5d5c0e7",
                "pytorch_model.bin": "c3fabefb50b41f08f4d7ad44e02c26c37d242882704cdcca2ebd98e45eff73d1"}
snapshot_download("ai-sage/GigaAM-Multilingual", revision=GIGAAM_REV,
                  local_dir="models/gigaam_multilingual_large_ctc", allow_patterns=list(GIGAAM_FILES))
# then sha256 every file against GIGAAM_FILES and write models/gigaam_multilingual_large_ctc/DOWNLOAD.json
```

Load in the job (HF_HUB_OFFLINE=1, set by job.sbatch). `trust_remote_code` copies `modeling_gigaam.py` into `HF_MODULES_CACHE`, which defaults to `$HF_HOME/modules`, so point `HF_HOME` at a writable folder such as `<repo>/.cache/huggingface`:
```python
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")   # .bin only; as third_party/asr_ctc does
import numpy as np, torch
from transformers import AutoModel

hf = AutoModel.from_pretrained("models/gigaam_multilingual_large_ctc", trust_remote_code=True,
                               local_files_only=True)
asr = hf.model.to("cuda").eval()            # GigaAMModel.model is the GigaAMASR nn.Module

def gigaam_transcribe(waves: list[np.ndarray]) -> list[str]:
    """Greedy CTC text of 16 kHz float32 mono waves; same tensor path as transcribe_longform (no ffmpeg)."""
    lens = torch.tensor([len(w) for w in waves], dtype=torch.long)
    x = torch.zeros(len(waves), int(lens.max()), dtype=torch.float32)
    for i, w in enumerate(waves):
        x[i, :len(w)] = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
    dev = next(asr.parameters()).device
    with torch.inference_mode():
        enc, enc_len = asr.forward(x.to(dev), lens.to(dev))      # encoder under fp16 autocast on CUDA
        return [text for text, _ids, _frames in asr.decoding.decode(asr.head, enc, enc_len)]
```
- **Minimum length:** `MelSpectrogram(center=False, win_length=320)` needs at least 320 samples. Zero-pad very short or empty outputs to a fixed minimum (for example 0.5 s) identically for every judge; an empty output is already a PREREG failure.

**Fallback without the transformers remote-code machinery.** This mirrors `GigaAMModel.__init__`. The `model.` key prefix is expected from `self.model = ...` but could not be checked without the weights, so the download step should record the key names.
```python
import json, sys, torch
from pathlib import Path
from hydra.utils import instantiate
d = Path("models/gigaam_multilingual_large_ctc")
sys.path.insert(0, str(d))                       # hydra targets are "modeling_gigaam.<Class>"
import modeling_gigaam  # noqa: F401
cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["cfg"]
with torch.device("cpu"):
    asr = instantiate(cfg["model"], _recursive_=False)          # GigaAMASR, random init
sd = torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)
asr.load_state_dict({k.removeprefix("model."): v for k, v in sd.items()}, strict=True)
```

**Not used here:** the `gigaam` pip package (`pip install -e .[torch]` from https://github.com/salute-developers/GigaAM, head `7447938d791c4f3e643386ee22c33777004293a5`, 2026-08-17).
- `gigaam.load_model("multilingual_large_ctc")` downloads `https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/multilingual_large_ctc.ckpt`, checked only by md5 `79a9adde50dd7f35bbf70927cb6557d0` (`gigaam/__init__.py` `_MODEL_HASHES`).
- It also needs ffmpeg for `transcribe`.
- The HF route is pinnable by commit and sha256.

### 1.7 Batching, speed, VRAM
- Batching is supported (padded input, `pad_mask` / `att_mask`), but see finding 8: prefer batch 1 or a fixed batch composition.
- VRAM was not measured and the card gives none.
  - Weights take 2.34 GB in fp32.
  - Activations at 25 frames/s are small: a 20 s clip is 500 frames. The attention mask is a (B, T, T) bool.
  - Estimate: well under 10 GB at batch 8 × 20 s. Measure it in the smoke step (peak `torch.cuda.max_memory_allocated`), the way recipes/m4_matcha records VRAM.
- CPU commit: one process (fp32 state dict ≈ 2.3 GB while loading, plus the torch/CUDA VmData of about 1 GB with 4 threads, per D-023) and no DataLoader workers.

### 1.8 Output → our alphabet
GigaAM output is lowercase Latin with ASCII `'` and no punctuation, so it is nearly in our scoring alphabet already. Cyrillic letters, if any, go through `frontend.translit.cyr2lat` (Uzbek rules); Kazakh letters left over are mapped by `frontend.normalize` (`ә і ң` → `a i ng`, flagged `foreign_char`). §4 gives the shared pipeline.

### 1.9 What was not verified
Executing `modeling_gigaam.py` (constructing the model with random weights on CPU) was not done for these notes. The load path, the attribute names `hf.model`, `asr.decoding`, `asr.head`, `asr.forward`, and the fp16-autocast behaviour all come from reading the pinned file. Before the first evaluation job, run a cluster smoke test:
- load from `models/…`;
- transcribe 2 synthetic clips at batch 1 and batch 2 and compare;
- record the VRAM peak and the dtype of `enc`.

---

## 2. Judge 2: `navai-uz/whisper-medium-uzbek`

### 2.1 Identity and revision
- Repo: https://huggingface.co/navai-uz/whisper-medium-uzbek. Licence **Apache-2.0** (card, `LICENSE`, `NOTICE`). Base model `openai/whisper-medium` (MIT).
- **Pin `9c67dea55c8ac11f237d60ca0c32e5dc5a8c3de5`** (head of `main`, 2026-07-19T15:12:45Z, card edit). The weights, `config.json` and `generation_config.json` were last changed in `a4082b924562aac4563b236b39b80a808ffbcd79` (2026-07-18); every later commit edits only the card or the plot.
- Files at `9c67dea5…`:

  | File | Size (B) | sha256 (fetched at the pinned rev; LFS oid for LFS files) |
  |---|---|---|
  | `model.safetensors` (LFS) | 3 055 544 304 | `8272ea94d51a470d9b0a7d93747085b1fe34285001860125202c1b4885e2b14c` |
  | `config.json` | 1 231 | `b371321913a53baf135f0c4ea722abc4b85544d2c0e56b0722883a48ff84f834` |
  | `generation_config.json` | 2 935 | `609d284301fe75b3034e986245521d820d3f71f6382eb36e7858a4ce5345fd30` |
  | `preprocessor_config.json` | 356 | `994838f1fa6462c8b9b3c90edada831f11f3dd8b4664634e18f4694d005c9dbf` |
  | `special_tokens_map.json` | 2 194 | `e67ae3a0aaa99abcd9f187138e12db1f65c16a14761c50ef10eef2c174a7a691` |
  | `LICENSE` | 582 | `e4141598cf0d80d69d0d8ee3db927b7fefbf95a3605e17d4cfcb2052100de3ee` |
  | `NOTICE` | 2 862 | `8de8129806d2ff4ec8db27a2dc9c8b5ced27e5a9b9c473fdaa8df7e5d07c26f7` |
  | `README.md` | 12 258 | `aaff04b4069d6db9027ef78cebf67d8a5862599a192e5497c0b7a78310e83e7c` |
  | `tokenizer_config.json`, `vocab.json`, `merges.txt`, `added_tokens.json`, `normalizer.json` | 282 713 / 1 036 584 / 493 869 / 34 604 / 52 666 | record at download |

  `normalizer.json` is Whisper's English normalizer. `batch_decode` does not apply it unless asked; do not use it.

### 2.2 Training data and selection (card + NOTICE at `9c67dea5`)
- **Training data:** 753 h of human-transcribed speech: Common Voice 22.0 (uz), FLEURS uz **train only**, USC v1, and UzbekVoice (`DavronSherbaev/uzbekvoice-filtered`).
- **Excluded:** "Explicitly excluded from training: machine pseudo-labels, scraped YouTube audio, and every evaluation test set (including FeruzaSpeech and FLEURS test)."
- **Transcripts** were normalized with `uzbek_text_norm`: "Cyrillic→Latin folding, spelled-out numbers/ordinals, Latin apostrophe folding (oʻ/gʻ), and punctuation handling".
- **Selection:** see finding 5.
- **Card WER %** (greedy, `uzbek_text_norm` v0.3.0, `no_repeat_ngram_size=4`): FeruzaSpeech test 7.41, FLEURS 14.11, USC 9.7, CV 7.69; macro 9.73.

### 2.3 Generation and feature settings
- `generation_config.json`: `"language": "uzbek"`, `"task": "transcribe"`, `"forced_decoder_ids": null`, `"no_repeat_ngram_size": 4`, `"max_length": 448`, `"return_timestamps": false`, `"begin_suppress_tokens": [220, 50257]`, `"suppress_tokens": []`, `"is_multilingual": true`, `<|uz|>` = 50337, transcribe = 50359, no-timestamps = 50363, decoder start = 50258, eos = pad = 50257.
- `preprocessor_config.json`: `WhisperFeatureExtractor`, **16 kHz**, 80 mels, n_fft 400, hop 160, `chunk_length 30`, `n_samples 480000`, `return_attention_mask false`.
- `config.json`: `WhisperForConditionalGeneration`, 24 + 24 layers, d_model 1024, vocab 51865, `torch_dtype float32`, transformers 4.53.3. The card says 769M parameters.
- **Recommended decoding (card):** greedy, `num_beams=1`, no sampling, `no_repeat_ngram_size=4` (shipped), `language="uz"`. All reported numbers use exactly this. Use the same: greedy matches the two greedy CTC judges and is deterministic.
- **Output:** "Output is **Latin-script Uzbek** (uzn_Latn)." The card does not say whether output is cased or punctuated, or which apostrophe code point it uses. Assume any of them can appear: mixed case, `, . ? !`, hyphens, `ʻ ʼ ‘ ’ '`, occasional digits. §4 handles all of these.

### 2.4 transformers 5.21 API (verified locally with a tiny random Whisper + navai's JSON files)
- Source: `transformers` tag `v5.21`, `src/transformers/models/whisper/generation_whisper.py`. `generate(input_features, ..., return_timestamps=None, task=None, language=None, is_multilingual=None, ...)`. `language` accepts `"uz"`, `"uzbek"` or `"<|uz|>"` (`language_to_id`).
- `forced_decoder_ids` is deprecated. It is "silently ignored when `task` or `language` are set", and it is `null` here anyway.
- Probe result (tiny random model, navai `generation_config.json`):
  - decoder init tokens = `[50258, 50337, 50359, 50363]`, i.e. `<|startoftranscript|><|uz|><|transcribe|><|notimestamps|>`;
  - `no_repeat_ngram_size` is 4 and `max_length` is 448 from the shipped config;
  - features are `(B, 80, 3000)` for 5 s and 12 s clips (padded to 30 s);
  - the plain tensor returned by `generate` holds **only the generated tokens**, while `return_dict_in_generate=True` `.sequences` includes the 4 prompt tokens. `batch_decode(..., skip_special_tokens=True)` is correct for both.

```python
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

d = "models/navai_whisper_medium_uzbek"
proc = WhisperProcessor.from_pretrained(d, local_files_only=True)
wsp = WhisperForConditionalGeneration.from_pretrained(d, local_files_only=True, dtype=torch.float32).to("cuda").eval()

def whisper_transcribe(waves: list[np.ndarray]) -> list[str]:
    """Greedy short-form decoding of 16 kHz float32 clips of at most 30 s (the feature extractor pads to 30 s)."""
    feats = proc.feature_extractor(waves, sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
    with torch.inference_mode():
        ids = wsp.generate(feats, language="uz", task="transcribe", num_beams=1, do_sample=False)
    return [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]
```
- Download: `snapshot_download("navai-uz/whisper-medium-uzbek", revision="9c67dea55c8ac11f237d60ca0c32e5dc5a8c3de5", local_dir="models/navai_whisper_medium_uzbek", allow_patterns=["*.json", "*.txt", "model.safetensors", "LICENSE", "NOTICE"])`, then check the sha256 values above.
- The warning "attention mask is not set with a batched input… pad token is same as eos" appears for batched short-form input. It does not matter for short-form: every prompt has the same length, and the encoder input is always 30 s.
- Do not use `pipeline(...)`. It adds chunking and a DataLoader, and a file path input makes it decode through ffmpeg.

### 2.5 Precision, batching, VRAM
- The card trained in bf16 (A100) or fp16 (V100) but does not say what precision it evaluated in.
- Recommendation: fp32 (deterministic, about 3.1 GB of weights) or bf16. Pick one and record it.
- Short-form input is always padded to 30 s, so batch composition affects only floating-point reductions. A fixed batch size (for example 16) with batches formed in sentence-id order is fine. VRAM is not measured; estimate about 5–10 GB at batch 16 in fp32, and measure it in the smoke step.
- About 30 s of audio is computed per clip whatever its length, so this is the slowest judge.

### 2.6 Clips longer than 30 s
Short-form truncates silently. For a clip > 480 000 samples, use transformers' sequential long-form decoding:
- `proc.feature_extractor(w, sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest", return_attention_mask=True)`
- `wsp.generate(feats, attention_mask=mask, language="uz", task="transcribe", return_timestamps=True, num_beams=1)`

Long-form needs timestamps. Run it at batch 1 and count these clips in the report. The card's own example uses `chunk_length_s=30` in the pipeline.

---

## 3. Judge 3: the ASR project's CORE char model (`core_char_s1`)

### 3.1 Source and identity (read-only)
- Folder: `$ASR_ROOT/experiments/core_char_s1/` (the same relative path on the laptop and on the cluster).
- `best.json`: step 39000, **`best_model.pt` sha256 `1c9f43a2c384b24ca7397dbe24d9751159850ba7256b1774889f7856a6a0c609`**, size 1 262 046 255 B.
- `run_manifest.json`:
  - encoder `facebook/wav2vec2-xls-r-300m` at revision `1a640f32ac3e39899438a2931f9924c02f080a54` (the same as LARGE);
  - `ctc_loss_reduction mean`, `layerdrop 0.0`, `mask_time_prob 0.05`, `mask_feature_prob 0.0`, `attn sdpa`;
  - `precision bf16`, `normalize_audio true`;
  - tokenizer `data/units/core/char`, folder sha256 `6012a525341d2ecf0c27001e2acfdc6bd9ab4d364edb4e3237c4515993261c1c`, vocab 29;
  - 315 468 445 parameters (CTC head 29 725);
  - torch 2.14.1+cu132 on an A100 80GB.
- **Training data:** CORE = **USC + Common Voice 27.0** (`tokenizer/meta.json`).
- **Tokenizer** (`tokenizer/vocab.json`): `["<blank>", "|", "a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","x","y","z","ʻ","ʼ"]`. That is 25 letters (**no `w`**) plus U+02BB and U+02BC.
- [figures of the authors' ASR models removed in the public release]

### 3.2 How it is decoded in the ASR project
`src/eval/evaluate.py` docstring: greedy decoding is "the training dev path itself":
- bf16 autocast;
- `log_softmax(logits.float())`;
- `output_lengths`, argmax, `greedy_ids`;
- `decode` + `normalize_hypothesis`.

The eval batch budget is `micro_batch_seconds` 160 s of padded audio. Our `third_party/asr_ctc/model.py` (`LoadedCtc.log_probs`, `greedy_text`) is a declared copy of exactly this path (see `third_party/asr_ctc/NOTICE.md`). It was checked on LARGE: frame counts were identical, and hypotheses matched 5/8 clips in fp32 vs stored bf16 predictions. Use greedy, **not** the ASR project's LM decoding (`predictions_*_lm`): the other two judges are greedy and the CORE LM is trained on CORE transcripts.

### 3.3 Loading it in this repo
Copy it the way `prep.feruza` copies LARGE. Call the helpers `_copy_verified`, `encoder_config_source` and `hf_home_candidates` with `src = …/experiments/core_char_s1` and `dst = models/asr/core_char_s1`.
- Do not run `prep.feruza --steps copy_asr` for this: its done marker is shared with the LARGE copy.
- The encoder `config.json` is the same XLS-R revision as LARGE (laptop sha256 `0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac`), so it can also be copied from `models/asr/large_char_s1/encoder/config.json`.
```python
from pathlib import Path
from third_party.asr_ctc.model import load_char_model

CORE_LETTERS = frozenset("abcdefghijklmnopqrstuvxyz") | {"\u02bb", "\u02bc"}     # 27 symbols: no 'w'
core = load_char_model(Path("models/asr/core_char_s1"), "cuda", precision="auto")  # bf16 autocast on CUDA, as trained
assert core.model_sha256 == "1c9f43a2c384b24ca7397dbe24d9751159850ba7256b1774889f7856a6a0c609"
assert set(core.tokenizer.tokens[2:]) == CORE_LETTERS and core.tokenizer.vocab_size == 29
hyps = [core.greedy_text(lp) for lp in core.log_probs(waves)]   # waves: 16 kHz float32; zero-mean/unit-var inside
```
`prep.asr.load_model` must not be used for CORE: it compares the vocab with `prep.textunits.ASR_CHARS`, which contains `w` (finding 4).

### 3.4 Output alphabet → ours
- `greedy_text` output is already `normalize_hypothesis`-ed: lowercase `a-z` without `w`, `ʻ` (after o/g), `ʼ` (tutuq), single spaces, no punctuation or digits.
- **Mapping to `text_norm` conventions:** replace both `ʻ` (U+02BB) and `ʼ` (U+02BC) with ASCII `'`. CONTRACTS §1 uses one ASCII `'` for both o'/g' and tutuq, so the map is many-to-one and loses nothing for scoring.
- The reverse map (`text_norm` → ASR alphabet, used for the selection CER) is `prep.textunits.to_asr_alphabet`:
  - `'` after o/g → `ʻ`;
  - `'` between letters → `ʼ`;
  - `'` at a word edge is removed;
  - hyphens → space, punctuation deleted.

  The judge does not need it, because scoring happens in our alphabet (§4).

### 3.5 Speed and VRAM
`experiments/core_char_s1/eval/rtf.json` holds the speed at batch 1 (bf16, A100) [figures of the authors' ASR models removed in the public release]. Batch 1 is therefore free (finding 8).

---

## 4. Fair scoring normalization and metrics

### 4.1 What PREREG §3 fixes and what it leaves open
PREREG §3 fixes, for both the reference (`text_norm`) and the hypothesis: lowercase, apostrophes unified, punctuation removed, whitespace collapsed. The details below implement it, and they should be written to DECISIONS **before any evaluation synthesis** (PREREG §7). They are implementation, not a change.

1. **Hyphens become spaces, not deletions.** Hyphens are Unicode Pd punctuation. Neither CTC judge can emit a hyphen (it is in neither vocabulary). Both GigaAM (`normalize_raw_text`: "Hyphens/dashes (Unicode category Pd) split words") and NavAI scoring ("hyphens → space") split on them, and so does the ASR normalizer (step 6). `text_norm` keeps word-internal hyphens (`ota-ona`), so the reference must be split the same way. `frontend.syllables.analyze` already treats hyphen parts as separate words.
2. **Hypotheses are mapped into our Latin alphabet with the frontend itself, identically for every judge:**
   - Cyrillic: `frontend.translit.cyr2lat`, applied only when the text contains Cyrillic; Latin passes through unchanged.
   - Then `frontend.normalize.normalize`, which does several things:
     - unifies `‘ ’ ʻ ʼ \``;
     - expands digits and Roman numerals (`XX asr` → `yigirmanchi asr`);
     - expands abbreviations (`BBC` → `bi-bi-si`, `BMT` → `be-em-te`);
     - respells known foreign words (`Facebook` → `feysbuk`, the same as in our references);
     - maps the Kazakh letters GigaAM can emit (`ә і ң` → `a i ng`);
     - lowercases.

     It is idempotent (CONTRACTS 2.2), so applying it to `text_norm` references is the identity. Checked: `score_norm(score_norm(ref)) == score_norm(ref)`.
   - Apply it to the **cased** hypothesis, before lowercasing, so Whisper's `BBC` or `XX` expand the same way the reference did. Lowercasing first would penalize Whisper for correct orthography. Record this choice; a lowercase-first variant can be an exploratory sensitivity check.
3. **Apostrophes.** After unification, an apostrophe run stays (as ASCII `'`) only when it follows `o`/`g` or sits between two letters; at a word edge (quotation use) it is removed. This is the ASR normalizer's `_fix_apostrophes` rule with `'` as output, and GigaAM's `normalize_raw_text` does the same for edge quotes.
4. **Punctuation and symbols** (Unicode P* and S*, except the kept `'`) are deleted. Whitespace (including NBSP, ZWSP, Cf characters) is collapsed. This reuses `third_party.asr_ctc.normalize._SPACE_MAP` / `_HYPHEN_MAP`.
5. **Leftover characters** outside `[a-z' ]` are **kept**, so they count as errors. Never delete them: that would turn a substitution into a deletion and change counts unequally across judges.

Probe (`frontend` + jiwer 4.0.0, our own sentence `Ўзбекистон пойтахти — Тошкент, маъно-мазмун 5 та.`): the reference `text_norm` scores to `o'zbekiston poytaxti toshkent ma'no mazmun beshta`. Each of the following hypotheses scored identically to the reference (CER 0, ref_len 49 = len(ref)):
- CORE-style `oʻzbekiston … maʼno …`;
- GigaAM-style ASCII `o'zbekiston …`;
- Whisper-style `O‘zbekiston poytaxti – Toshkent, ma’no-mazmun 5 ta.`;
- Cyrillic `Ўзбекистон … 5 та.`;
- quoted `'O'zbekiston' …`.

```python
import re, unicodedata
from frontend.normalize import normalize
from frontend.translit import cyr2lat
from third_party.asr_ctc import normalize as asr_norm   # _SPACE_MAP, _HYPHEN_MAP (copied ASR normalizer)

_CYR = re.compile("[\u0400-\u052f\u1c80-\u1c8f\u2de0-\u2dff\ua640-\ua69f]")
_APOS_RUN = re.compile("[" + re.escape("\u2018\u2019\u02bb\u02bc'`\u00b4\u201b\u2032\u02b9\u02bd\uff07") + "]+")

def _fold_apostrophes(t: str) -> str:
    def repl(m: re.Match) -> str:
        s, e = m.span()
        prev, nxt = (t[s - 1] if s else ""), (t[e] if e < len(t) else "")
        return "'" if (prev and prev in "oOgG") or (prev.isalpha() and nxt.isalpha()) else ""
    return _APOS_RUN.sub(repl, t)

def score_norm(text: str) -> str:
    """PREREG §3 scoring form, the same function for references and for every judge's raw output."""
    t = unicodedata.normalize("NFC", (text or "").translate(asr_norm._SPACE_MAP))
    if _CYR.search(t):
        t = cyr2lat(t)
    t = normalize(t)                         # apostrophes -> ', digits/abbrev/foreign words, lowercase
    t = _fold_apostrophes(t).translate(asr_norm._HYPHEN_MAP)
    t = "".join(ch for ch in t if ch == "'" or unicodedata.category(ch)[0] not in "PS")
    return " ".join(t.lower().split())
```
Per-judge raw-output facts, for the report:

| Judge | Script | Case | Punctuation | Apostrophe | Digits |
|---|---|---|---|---|---|
| GigaAM large_ctc | Latin; Cyrillic possible (ru/kk/ky letters, no ў/ҳ) | lower | none | ASCII `'` | impossible |
| navai Whisper | Latin (card) | not documented: assume mixed | not documented: assume yes | not documented (their normalizer folds to `ʻ`) | possible |
| CORE char | Latin `a-z` without `w` | lower | none | `ʻ` / `ʼ` | impossible |

### 4.2 Metric definitions to copy (`$ASR_ROOT/src/eval/metrics.py`, sha256 `e3ccb0d599393594d637a347754fb67989179332fe456cc922d8e0d030e1aa82`, jiwer **4.0.0** in the ASR lock)
- **Corpus-level CER** = Σ character edits (S + D + I, spaces included) / Σ reference characters (H + S + D, spaces included), from `jiwer.process_characters`. It is never a mean of per-utterance rates.
- **WER**: the same with `jiwer.process_words`.
- **Per-utterance counts:** `utterance_counts` keeps per-utterance int64 `char_errors` / `ref_chars` / `word_errors` / `ref_words` / `syl_errors` / `ref_syls` (via `_edit_counts` over jiwer alignments), so the bootstrap can sum exactly.
- **Empty hypothesis:** scored as `""`, which is all deletions, so its per-sentence CER is 1.0. This is how to implement PREREG §4 "an empty or non-finite output counts as CER 1.0": do not run judges on non-finite audio; set hyp = "" for every judge.
- **SylER:** `syllable_string` gives all syllables of every word, joined by single spaces with word boundaries dropped. The ref and hyp strings are aligned as words: `syl_errors = S + D + I`, `ref_syls = H + S + D`.
  - The ASR version calls `src.units.syllabify.syllabify_text` (its own wrapper and alphabet). Our copy must use **`frontend.syllables.analyze`** on the `score_norm` text (ASCII `'`, which is what `bogin_ajratish.py` expects) and declare that change in the provenance header.
  - `analyze` raises `ValueError` on characters outside our alphabet (verified: `'ш'`). A hypothesis word it rejects must fall back to one token per word, never crash.
  - Verified outputs: `ota-ona` → `o·ta o·na`; `ma'no` → `ma'·no`; `tong` → `tong`.
- **`_rate`:** 0/0 = 0.0 for wer/cer; other ratios give nan when the denominator is 0.
- jiwer facts (probe): `process_characters(['ab c','xy'], ['', 'xyz'])` gives H=2, S=0, D=4, I=1. Spaces are characters, and jiwer strips leading/trailing spaces but does **not** collapse inner double spaces (`'a  b '` vs `'a b'` gives 1 deletion), so `score_norm` must collapse whitespace.
- **The reference length is identical for all judges** (one reference normalization). So the macro CER over judges equals Σ_judges errors / (3 · Σ ref chars). The per-replicate mean over judge columns is therefore exact (§4.3).

### 4.3 Statistics (`$ASR_ROOT/src/eval/stats.py`, sha256 `30303a20eac30d1b4325fffdfaa70de40b9a6a73168c4809eb950e82d9c3a5de`)
PREREG 5.2 requires a copy "unchanged apart from the provenance header". It is pure numpy. Keep `BASE_SEED = 20261124` and the docstrings, which say "WER"; the maths is unit-agnostic.

The relevant API:
- `rng_for(key)`: default_rng(20261124 + crc32(key) mod 2³¹).
- `resample_rates(errors (n,M) int, ref (n,) int, B, rng, clusters=None, chunk=500) → (B,M)`: one multinomial weight vector per replicate, shared by all M columns (paired).
- `point_rates(errors, ref) → (M,)`.
- `two_level_contrast(R, a_cols, b_cols, rng) → (B,)`: per replicate, k seed positions are drawn with replacement; seed j of A is paired with seed j of B.
- `summarize(samples, point, alpha)`:
  - percentile CI with `np.quantile(method="linear")`;
  - `p_less = (1 + #{s ≥ 0})/(B + 1)`, `p_greater = (1 + #{s ≤ 0})/(B + 1)`, `p_two = min(1, 2·min(...))`;
  - `diff` = the point contrast, not the bootstrap mean.
- `holm(dict)`: step-down.
- `equivalent(lo, hi, margin)`: TOST through the 90 % CI.
- `stratified_mean`: only for *independent* test sets; do not use it to average judges.

H3 with these functions, following the ASR usage in `src/eval/report.py` `analyse_core` (one `resample_rates` per analysis key, `rng_for(f"{key}|{contrast}")` for the seed picks):
```python
import numpy as np
import stats as S          # the copied module

# columns: every (judge, variant, seed) scored on the SAME n TTS-Eval sentences, same score_norm references
cols = [(j, v, s) for j in ("gigaam", "navai", "core") for v in ("B", "C") for s in (1, 2, 3)]
errors = np.stack([char_errors[c] for c in cols], axis=1)        # (n, 18) int64, from jiwer alignments
ref = ref_chars                                                  # (n,) int64, identical for every judge
key = "rq3|tts_eval|cer|two_level"
R = S.resample_rates(errors, ref, 10_000, S.rng_for(key))        # (B, 18), weights shared by all columns
pts = S.point_rates(errors, ref)
idx = {c: i for i, c in enumerate(cols)}
judges = ("gigaam", "navai", "core")
macro_R = np.stack([R[:, [idx[(j, v, s)] for j in judges]].mean(1) for v in ("B", "C") for s in (1, 2, 3)], 1)
macro_p = np.array([pts[[idx[(j, v, s)] for j in judges]].mean() for v in ("B", "C") for s in (1, 2, 3)])
b_cols, c_cols = [0, 1, 2], [3, 4, 5]
samples = S.two_level_contrast(macro_R, c_cols, b_cols, S.rng_for(f"{key}|C-B"))
point = float(np.mean(macro_p[c_cols] - macro_p[b_cols]))       # Δ = CER(C) − CER(B), mean over seeds
sup = S.summarize(samples, point, alpha=0.05)                    # superiority: 95 % CI excludes 0
tost = S.summarize(samples, point, alpha=0.10)                   # equivalence: 90 % CI inside ±0.005
equiv = S.equivalent(tost["ci_low"], tost["ci_high"], 0.005)
# per-judge Δ (same R): two_level_contrast(R, [idx[(j,'C',s)] ...], [idx[(j,'B',s)] ...], rng_for(f"{key}|{j}|C-B"))
```
- Averaging the judge columns of one `R` gives exactly the replicate macro CER, because the denominators are equal (§4.2).
- **2-of-3 rule** (PREREG 5.1): a directional conclusion also needs the sign of the per-judge point Δ to agree in at least 2 judges.
- **Secondary families** (H3a, H4, H4b, H3-F5, H2): the same machinery; Holm over each family's `p_two`.
- **H4 interaction** (C−B at 2 h) − (C−B at full): one option is a derived matrix with columns `X_s = R[C2h_s] − R[B2h_s]` and `Y_s = R[Cfull_s] − R[Bfull_s]` from one shared `resample_rates`, then `two_level_contrast(X|Y, X_cols, Y_cols, rng)`, which pairs seed positions. Record the choice.

---

## 5. UTMOSv2 (optional; exploratory per PREREG §1 / §5.4)

- **Repo:** https://github.com/sarulab-speech/UTMOSv2.
- **Licence:** MIT for the code (GitHub API: MIT) and MIT for the weights card (https://huggingface.co/sarulab-speech/UTMOSv2, `license: mit`).
- **Training data** (`docs/datasets.md`): BVCC (BSD-3 / CC-BY 4.0 / ODbL parts), sarulab data (MIT), Blizzard Challenge data, SOMOS (**CC BY-NC-SA 4.0**). These are English and Japanese (plus Blizzard languages), so Uzbek is out of domain. Report it as exploratory only.
- **Paper:** arXiv:2409.09305 (SLT 2024).
- **Version:** `utmosv2.__version__ = "1.3.1.dev0"` at head `cc2700db57bb83ee13dc31ebe1b868c254e15d09` (2026-04-02, "Reduce num_workers"). Tags: `v1.3.0` = `14a281c6072d`, `v1.2.1` = `7b833c70385b`.
- **Install:** `pip install git+https://github.com/sarulab-speech/UTMOSv2.git@cc2700db57bb83ee13dc31ebe1b868c254e15d09` (no PyPI package). Python 3.9–3.13.
  - Dependencies: `numpy>=1.24.4`, `torch>=2.1.1`, `timm>=1.0.7`, `librosa>=0.10.2`, `tqdm`, `transformers>=4.42.4`, `typing-extensions`, `torchaudio>=2.1.1`.
  - The config module also imports `torchvision.transforms`, which is not declared. timm pulls it in. On the cluster it must be the torchvision build that matches torch 2.14.1+cu132 from the same index; check it exists.
- **Weights:** HF `sarulab-speech/UTMOSv2` at `506474f2b33dc77c234d668cc419be1861899cad`. Five folds, each 818 531 314 B, LFS sha256:

  | Fold | sha256 |
  |---|---|
  | fold0_s42 | `c8149d988e4bbf3f347e6966b5d769de347a5f8c59ffca1dc4bd4bf5b8585e57` |
  | fold1_s42 | `b25a27b8ce23d722395f76a2fff7c259421950458ffb240066edd01d3f28cd1f` |
  | fold2_s42 | `c0beedbbed7ceef760adc556b925bf760639f281b20f75103b23fcdbdc5568f2` |
  | fold3_s42 | `ec4b56921617c762428195daef9449855798bfdd651c95933afa9a29212b8567` |
  | fold4_s42 | `f5176ac65f92653a14b3aea1878575a44ebe94ff7eaac4e9057029c19f52c720` |

  `create_model()` downloads a missing fold with **`wget`** into `$UTMOSV2_CHACHE/models/fusion_stage3/` (the env var is spelled `UTMOSV2_CHACHE`; default `~/.cache/utmosv2`), and `download_pretrained_weights_from_github` would `git clone`. Avoid both by passing `checkpoint_path=`.
- **Backbones** are built at construction with `AutoFeatureExtractor/AutoModel.from_pretrained("facebook/wav2vec2-base")` and `timm.create_model("tf_efficientnetv2_s.in21k_ft_in1k", pretrained=True)`. The fold checkpoint then replaces every weight, but the files must still be in the HF cache under `HF_HUB_OFFLINE=1`:
  - `facebook/wav2vec2-base` @ `0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8`: `pytorch_model.bin` sha256 `3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21`, plus `config.json` and `preprocessor_config.json`. Set `DISABLE_SAFETENSORS_CONVERSION=1`.
  - `timm/tf_efficientnetv2_s.in21k_ft_in1k` @ `ea9abc143ea2b9d8e1ec1de277bce02149b9cf0e`: `model.safetensors` sha256 `6f1933fb6c0d760eae03863ad0110570393e16c0610f8fe94dc9f978e52ec59c`.
  - `get_ssl_output_shape` accepts only the literal name `"facebook/wav2vec2-base"`, so a local path cannot replace the repo id.
  - Offline lookups resolve `refs/main`. Either download with `revision="main"` and assert the resolved commit equals the pin, or download the pinned revision and write `refs/main` to it in the cache (`hub/models--<org>--<name>/refs/main`).
- **Input:** `cfg.sr = 16000`. `predict(data=..., sr=...)` resamples with torchaudio when sr ≠ 16000; files are loaded with `librosa.load(sr=None)` then `librosa.resample` to 16 kHz. Our 16 kHz outputs go in directly.
  - Each repetition takes **random crops**: an SSL crop of 3 s via `select_random_start` (global `np.random`) and 2 spectrogram frames of 1.4 s, tiled when shorter.
  - `remove_silent_section=True` by default.
  - The domain id is `predict_dataset="sarulab"` by default.
- **Determinism and cost:** seed `np.random` and `torch` before each call. Use `num_repetitions=5`; the paper used 5 repetitions × 5 folds.
- **DataLoader:** `predict(..., num_workers=0)` is the default, so keep it (D-023). The loader uses `pin_memory=True`.
- **Checkpoint load:** `torch.load(checkpoint_path, map_location=device)` without `weights_only`, so torch 2.14 defaults to `weights_only=True`. Verify in the smoke run that the `.pth` is a plain state dict.
- `from torch.cuda.amp import autocast` still imports in torch 2.14.1 (checked locally).
- VRAM is not documented. The model is about 205M parameters (818 MB fp32); measure it.
```python
import numpy as np, torch, utmosv2
m = utmosv2.create_model(pretrained=True, config="fusion_stage3", fold=0, device="cuda",
                         checkpoint_path="models/utmosv2/fold0_s42_best_model.pth")
np.random.seed(0); torch.manual_seed(0)
rows = m.predict(input_dir="out/16k/", device="cuda", num_workers=0, batch_size=16, num_repetitions=5,
                 predict_dataset="sarulab", verbose=False)          # [{"file_path": ..., "predicted_mos": ...}]
```

---

## 6. Proposed `envs/eval` and download subcommand

**`envs/eval`** (py3.12, two-step install as in `envs/data/requirements.in`):
- `torch==2.14.1` / `torchaudio==2.11.1` from the cu132 index;
- then `transformers==5.21.0`, `hydra-core==1.3.2`, `omegaconf==2.3.0`, `sentencepiece`, `soundfile`, `soxr`, `numpy`, `jiwer==4.0.0` (pulls `rapidfuzz`, `click`), `pyloudnorm`, `pandas`, `pyyaml`, `pytest`;
- optional: `utmosv2 @ git+…@cc2700db`, `timm`, `librosa`, and the matching `torchvision`.

**`download` subcommand** (login node, one background process, logged; D-018). It writes `models/<name>/DOWNLOAD.json` with repo, revision, file sha256 values and the UTC time:

| Name | Repo | Revision | Files |
|---|---|---|---|
| `models/gigaam_multilingual_large_ctc/` | `ai-sage/GigaAM-Multilingual` | `3905cd51c3ed4e88c8edf33f3302969ba480a327` | 3 files (§1.2) |
| `models/navai_whisper_medium_uzbek/` | `navai-uz/whisper-medium-uzbek` | `9c67dea55c8ac11f237d60ca0c32e5dc5a8c3de5` | §2.1 |
| `models/asr/core_char_s1/` | local copy from `$ASR_ROOT/experiments/core_char_s1` | sha256 `1c9f43a2…0c609` | §3.3 |
| `models/utmosv2/` (optional) | `sarulab-speech/UTMOSv2` | `506474f2b33dc77c234d668cc419be1861899cad` | `fold0_s42_best_model.pth`; backbones into the HF cache (§5) |

**Overcommit (D-023):**
- Run the judges one after another in one process per lane, freeing each before loading the next.
- Read wavs with soundfile in the main process; no DataLoader workers are needed.
- If workers are used anyway: `multiprocessing_context='spawn'`, `persistent_workers=True`, ≤ 8.
- Expected commit is about 1 GB (torch/CUDA with 4 threads) plus the largest model being loaded (Whisper ≈ 3.1 GB, GigaAM ≈ 2.3 GB). That is well under 25 GB.

---

## 7. Open points to record in DECISIONS before evaluation

1. The scoring normalization in §4.1: hyphen → space; `frontend.normalize` applied to cased hypotheses; the apostrophe edge rule; leftover characters kept.
2. Decoding settings per judge: greedy everywhere; batch 1 (CTC judges) or a fixed composition; GigaAM fp16 autocast (upstream); Whisper fp32 or bf16; CORE bf16 autocast (as trained).
3. Handling of outputs shorter than 0.5 s (pad) and longer than 30 s (Whisper long-form).
4. Whether every system's 16 kHz output is loudness-normalized (for example to −23 LUFS with the `prep/audio.py` rule) before the judges and UTMOSv2. PREREG is silent. CORE normalizes per utterance internally; GigaAM log-mel and Whisper log-mel do not.
5. Caveats for the paper: findings 5, 6 and 7.

## 8. URLs
- https://huggingface.co/ai-sage/GigaAM-Multilingual · https://huggingface.co/api/models/ai-sage/GigaAM-Multilingual/refs · https://huggingface.co/ai-sage/GigaAM-Multilingual/blob/large_ctc/config.json · https://huggingface.co/ai-sage/GigaAM-Multilingual/blob/large_ctc/modeling_gigaam.py
- https://arxiv.org/abs/2607.10371 · https://arxiv.org/html/2607.10371v1
- https://github.com/salute-developers/GigaAM (gigaam package, `gigaam/__init__.py` `_MODEL_HASHES`)
- https://huggingface.co/navai-uz/whisper-medium-uzbek · https://huggingface.co/api/models/navai-uz/whisper-medium-uzbek/commits/main
- https://github.com/NavAI-pro/uzbek-text-norm. Not used in this study; it is only a possible cross-check.
- https://github.com/huggingface/transformers/blob/v5.21/src/transformers/models/whisper/generation_whisper.py
- https://github.com/sarulab-speech/UTMOSv2 (`utmosv2/_core/create.py`, `utmosv2/utils/_download.py`, `utmosv2/_core/model/_common.py`, `utmosv2/config/fusion_stage3.py`, `docs/inference.md`, `docs/datasets.md`) · https://huggingface.co/sarulab-speech/UTMOSv2
- Read-only local sources:
  - `$ASR_ROOT/src/eval/metrics.py`, `src/eval/stats.py`, `src/eval/report.py` (`analyse_core`), `src/eval/evaluate.py`;
  - `experiments/core_char_s1/{best.json,run_manifest.json,tokenizer/,eval/rtf.json}`.
