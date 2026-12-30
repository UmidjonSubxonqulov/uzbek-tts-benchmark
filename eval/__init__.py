"""Evaluation toolkit of the Uzbek TTS benchmark (PREREG v1.0 sections 3-5; PLAN stage 6).

Module map:
- `common`: paths, hashing, JSON / JSONL helpers, reference files (stdlib only).
- `textnorm`: `score_norm`, the one scoring normalization applied to references and every judge's output.
- `metrics`: per-utterance edit counts (characters, words, syllables), corpus rates, the CER > 0.5 failure flag.
- `stats`: verbatim copy of the ASR project's bootstrap / Holm module (PREREG 5.2).
- `decision`: thin wrappers for the PREREG 5.3 rules (two-level contrast of the macro CER, superiority, TOST,
  the 2-of-3 judge sign rule, Holm within a family, the H4 interaction) and `load_counts`, which builds the count
  arrays from score folders and refuses columns that are not comparable.
- `audio`: reading system outputs for the judges (16 kHz mono float32; failures incl. the PCM trace of NaN output and
  synth.json-declared failures, padding, optional loudness).
- `judges`: the three PREREG judges (GigaAM large_ctc, navai Whisper, CORE char) and the selection ASR (LARGE char).
- `score`: `python -m eval.score`, resumable scoring of a directory of `<id>.wav`.
- `tbevents`: a dependency-free reader of TensorBoard scalar events (Matcha validation loss).
- `select`: `python -m eval.select`, PREREG 4 checkpoint selection for the Matcha, VITS and F5 layouts (Matcha
  synth in envs/matcha, score / pick in envs/eval).
- `download`: `python -m eval.download`, pinned judge weights into models/eval/<name>/ (cluster login node).

Modules that need numpy / torch / transformers import them lazily or are only imported by the commands that need
them, so `eval.select synth` runs in envs/matcha (Python 3.11) and the pure helpers import anywhere.
"""
