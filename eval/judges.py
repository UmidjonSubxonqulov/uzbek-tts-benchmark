"""ASR judges (PREREG 5.1) and the selection ASR (PREREG 4), behind one interface. Offline, local folders only.

    judge = load_judge("core_char")                  # gigaam | navai | core_char | large_char
    hyps = judge.transcribe(["out/a.wav", "out/b.wav"])   # raw judge text, one per file ("" for a failed file)
    judge.close()

    python -m eval.judges check-env [--write envs/eval/check_env.json]
    python -m eval.judges smoke [--judges gigaam navai core_char large_char] [--n 16]   # GPU, inside a job

| name | model | folder (written by eval.download / prep copy_asr) | decoding |
|---|---|---|---|
| `gigaam` | GigaAM-Multilingual `large_ctc` @ 3905cd51 (MIT) | models/eval/gigaam | greedy CTC, batch 1, <= 199 s |
| `navai` | navai-uz/whisper-medium-uzbek @ 9c67dea5 (Apache-2.0) | models/eval/navai | greedy, fixed batch 16 |
| `core_char` | ASR project CORE char (USC + CV 27), sha256 1c9f43a2... | models/eval/core_char | greedy CTC, batch 1 |
| `large_char` | ASR project LARGE char (selection ASR, not a judge) | models/asr/large_char_s1 | greedy CTC, batch 1 |

Determinism and fairness (the same for every TTS system):
- CTC judges decode each clip alone by default. The ASR project measured that batch composition alone changed
  3.5-6 % of greedy bf16 hypotheses; batches formed from different systems' output durations would differ.
- navai Whisper: short-form input is always padded to 30 s, so a batch has a fixed shape; the last, incomplete batch
  is filled with copies of its last clip (outputs discarded), so every forward has the same batch size and a clip's
  text depends only on its own audio. Greedy, `num_beams=1`, `do_sample=False`, `language="uz"`,
  `task="transcribe"`, and the shipped generation config (`no_repeat_ngram_size=4`, `max_length=448`; checked at
  load). A clip longer than 30 s (flag `long`) is decoded alone with transformers' sequential long-form path
  (`truncation=False`, attention mask, `return_timestamps=True`) instead of being cut to its first 30 s.
- GigaAM: wavs are read with soundfile (eval.audio), never through its `transcribe()` (ffmpeg subprocess, absent on
  the cluster); the tensor path is `asr.forward(wav, lengths)` (encoder under fp16 autocast on CUDA, hard-coded
  upstream; `precision="fp32"` runs preprocessor + encoder without autocast) then `asr.decoding.decode(asr.head,
  enc.float(), enc_len)` (greedy CTC, blank = last id). The model is built DIRECTLY from the pinned
  `modeling_gigaam.py` with hydra (`loader="direct"`, default): transformers' trust_remote_code check scans every
  import in that file, including the function-local `pyannote` imports of its long-form VAD, and would refuse to load
  without pyannote. `loader="transformers"` (AutoModel, trust_remote_code) needs pyannote.audio installed.
- CORE / LARGE char: `third_party.asr_ctc` (bf16 autocast on CUDA as trained, log_softmax in fp32, greedy, the ASR
  normalizer). CORE has no `w` (29 tokens), so it is NOT loaded with `prep.asr.load_model` (which requires the
  LARGE alphabet); its own alphabet and the pinned sha256 are checked here. LARGE is loaded with
  `prep.asr.load_model`, exactly as the data pipeline loads it.
- cuDNN deterministic mode is switched on; float32 matmul precision is torch's default ("highest").
- `Judge.identity()` (weights sha256, device type, EFFECTIVE precision: e.g. GigaAM "upstream" is fp16 autocast on
  CUDA but fp32 on the CPU) is recorded by eval.score and must match on resume. With no --device, a process that
  was given a GPU (CUDA_VISIBLE_DEVICES set) but has no working CUDA is an error, never a silent CPU fallback.
- The smoke's `production_batch` check decodes navai's clips at batch 16 in two other compositions (reversed order,
  other val clips as batch partners) and counts identical hypotheses.
Raw texts are returned unchanged; `eval.textnorm.score_norm` maps every judge into the scoring alphabet.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval.common import (REPO_ROOT, SR, EvalError, log, read_json, rel, sha256_file, sha256_obj, utc_now,
                         write_json)

PREREG_JUDGES = ("gigaam", "navai", "core_char")
SELECTION_ASR = "large_char"
NAMES = PREREG_JUDGES + (SELECTION_ASR,)
DEFAULT_DIRS = {"gigaam": "models/eval/gigaam", "navai": "models/eval/navai", "core_char": "models/eval/core_char",
                "large_char": "models/asr/large_char_s1"}
DEFAULT_BATCH = {"gigaam": 1, "navai": 16, "core_char": 1, "large_char": 1}
DEFAULT_PRECISION = {"gigaam": "upstream", "navai": "fp32", "core_char": "auto", "large_char": "auto"}

CORE_SHA256 = "1c9f43a2c384b24ca7397dbe24d9751159850ba7256b1774889f7856a6a0c609"
CORE_TOKENIZER_SHA256 = "6012a525341d2ecf0c27001e2acfdc6bd9ab4d364edb4e3237c4515993261c1c"
# XLS-R 300m config.json @ 1a640f32 (docs/research/eval_notes.md; laptop ASR HF cache): the encoder architecture
CORE_ENCODER_CONFIG_SHA256 = "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac"
CORE_LETTERS = frozenset("abcdefghijklmnopqrstuvxyz") | {"ʻ", "ʼ"}        # 27 symbols: no 'w'
WHISPER_GENERATE = {"language": "uz", "task": "transcribe", "num_beams": 1, "do_sample": False}
WHISPER_SHIPPED = {"no_repeat_ngram_size": 4, "max_length": 448}
_SPECIAL = re.compile(r"<\|[^|>]*\|>")


def offline_env() -> None:
    """Hub access off, no safetensors auto-conversion, HF caches inside the repo (job.sbatch sets the same)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "hf"))


def _gpu_assigned() -> bool:
    """True when the environment hands this process a GPU (job.sbatch sets CUDA_VISIBLE_DEVICES per lane)."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    return v is not None and v.strip() not in ("", "-1")


def pick_device(device: str | None = None) -> Any:
    """`device`, else CUDA when available, else the CPU. A GPU lane (CUDA_VISIBLE_DEVICES set) without a working CUDA
    is an error, never a silent CPU fallback: on the CPU the judges would run at another precision (GigaAM's fp16
    encoder autocast and the char models' bf16 autocast are CUDA only) and give other hypotheses."""
    import torch

    if device is None:
        if not torch.cuda.is_available() and _gpu_assigned():
            raise EvalError(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} but CUDA is not "
                            f"available (torch {torch.__version__}); pass --device cpu to run on the CPU on purpose")
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise EvalError(f"--device {device}: CUDA is not available (torch {torch.__version__}); run inside the "
                        "Slurm job or pass --device cpu")
    return torch.device(device)


def deterministic() -> None:
    import torch

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _chunks(seq: Sequence[int], size: int) -> list[list[int]]:
    size = max(1, int(size))
    return [list(seq[i:i + size]) for i in range(0, len(seq), size)]


def _versions() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mod in ("torch", "transformers", "torchaudio", "numpy"):
        with contextlib.suppress(Exception):
            out[mod] = __import__(mod).__version__
    with contextlib.suppress(Exception):
        import torch

        out["cuda_build"] = torch.version.cuda
        out["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    return out


def download_record(model_dir: Path, name: str, verify: bool) -> dict[str, Any]:
    """Check `<model_dir>/download.json` (eval.download) against the pins.

    Every pinned file must match its pin, and every file recorded in download.json (e.g. navai's vocab.json,
    merges.txt, tokenizer_config.json, added_tokens.json, normalizer.json, which map token ids to text and are not
    pinned by the research notes) must still match the sha256 recorded at download time. With `verify` the files
    are re-hashed (each once); without it the recorded values are compared with the pins and the files must exist."""
    from eval.download import PINS

    pin = PINS[name]
    model_dir = Path(model_dir)
    rec = read_json(model_dir / "download.json", default=None)
    if not rec:
        raise EvalError(f"{model_dir}: no download.json; run `python -m eval.download --what {name}` on the login "
                        "node first")
    if rec.get("revision") != pin["revision"] or rec.get("repo") != pin["repo"]:
        raise EvalError(f"{model_dir}: download.json is {rec.get('repo')}@{rec.get('revision')}, pinned "
                        f"{pin['repo']}@{pin['revision']}")
    recorded = {k: (v or {}).get("sha256") for k, v in (rec.get("files") or {}).items()}
    checked: dict[str, str] = {}
    for fname in sorted(set(pin["sha256"]) | set(recorded)):
        path = model_dir / fname
        if not path.is_file():
            raise EvalError(f"{model_dir}: {fname} missing (listed in the pins or in download.json)")
        got = sha256_file(path) if verify else recorded.get(fname)
        want_pin = pin["sha256"].get(fname)
        if want_pin is not None and got != want_pin:
            raise EvalError(f"{model_dir}/{fname}: sha256 {str(got)[:12]} != pinned {want_pin[:12]}")
        want_rec = recorded.get(fname)
        if want_rec is not None and got != want_rec:
            raise EvalError(f"{model_dir}/{fname}: sha256 {str(got)[:12]} != {str(want_rec)[:12]} recorded in "
                            "download.json (the file changed after the download)")
        checked[fname] = str(want_pin or want_rec or got)
    for fname in pin.get("required", []):
        if not (model_dir / fname).is_file():
            raise EvalError(f"{model_dir}: {fname} missing")
    return {"repo": pin["repo"], "revision": pin["revision"], "sha256": checked,
            "pinned": sorted(pin["sha256"]), "rehashed": bool(verify)}


# --------------------------------------------------------------------------------------------- interface

class Judge:
    """`transcribe(paths, batch)` -> raw texts; `transcribe_waves(waves, batch)` for 16 kHz float32 arrays."""

    name = "judge"
    kind = "abstract"
    max_seconds: float | None = None        # longest clip the model can decode correctly (None: no limit)

    def __init__(self, device: Any = "cpu", batch: int = 1, precision: str = "", info: dict[str, Any] | None = None):
        self.device = device
        self.batch = max(1, int(batch))
        self.precision = precision
        self._info = dict(info or {})

    def effective_precision(self) -> str:
        """The numeric precision the forward pass really uses on this device (not the requested name)."""
        return str(self.precision)

    def identity(self) -> dict[str, Any]:
        """What a judge's hypotheses depend on besides the audio: weights, device type and effective precision.
        eval.score records it in config.json at the first load and refuses a resume that differs."""
        dev = getattr(self.device, "type", None) or str(self.device).split(":", 1)[0]
        return {"device_type": str(dev), "effective_precision": self.effective_precision(),
                "model_sha256": self._info.get("model_sha256"), "files_sha256": self._info.get("files_sha256")}

    def transcribe_waves(self, waves: Sequence[np.ndarray], batch: int | None = None) -> list[str]:
        raise NotImplementedError

    def transcribe(self, paths: Sequence[str | os.PathLike], batch: int | None = None) -> list[str]:
        """Raw text of every file, in order; a missing / empty / non-finite file gives "" (PREREG 4)."""
        from eval.audio import load_clip

        clips = [load_clip(Path(p)) for p in paths]
        ok = [i for i, c in enumerate(clips) if c.failure is None]
        out = [""] * len(clips)
        texts = self.transcribe_waves([clips[i].wave for i in ok], batch=batch) if ok else []
        for i, t in zip(ok, texts):
            out[i] = t
        return out

    def info(self) -> dict[str, Any]:
        return {"judge": self.name, "kind": self.kind, "device": str(self.device), "batch": self.batch,
                "precision": self.precision, **self._info, "versions": _versions()}

    def close(self) -> None:
        for attr in ("model", "asr", "proc"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------- CTC char (ASR project)

class CtcCharJudge(Judge):
    """CORE char (judge) or LARGE char (selection ASR): third_party.asr_ctc greedy CTC."""

    kind = "wav2vec2_ctc_char"

    def __init__(self, name: str, model: Any, batch: int = 1, info: dict[str, Any] | None = None):
        super().__init__(model.device, batch, model.precision, info)
        self.name = name
        self.model = model

    def transcribe_waves(self, waves: Sequence[np.ndarray], batch: int | None = None) -> list[str]:
        out: list[str] = []
        for chunk in _chunks(range(len(waves)), batch or self.batch):
            lps = self.model.log_probs([waves[i] for i in chunk])
            out.extend(self.model.greedy_text(lp) for lp in lps)
        return out


def load_ctc_char(name: str, model_dir: Path, device: Any, precision: str = "auto", batch: int = 1,
                  verify: bool = True, encoder_config: Path | None = None) -> CtcCharJudge:
    model_dir = Path(model_dir)
    if name == "large_char":
        from prep.asr import load_model
        from prep.common import PrepError

        try:
            model = load_model(model_dir, str(device), encoder_config=encoder_config, precision=precision,
                               verify_sha256=verify)
        except PrepError as err:
            raise EvalError(str(err)) from None
    elif name == "core_char":
        from third_party.asr_ctc.model import AsrModelError, load_char_model

        try:
            model = load_char_model(model_dir, device, encoder_config=encoder_config, precision=precision,
                                    verify_sha256=verify)
        except (AsrModelError, FileNotFoundError) as err:
            raise EvalError(f"CORE char model in {model_dir}: {err}") from None
        letters = set(model.tokenizer.tokens[2:])
        if letters != CORE_LETTERS or model.tokenizer.vocab_size != 29:
            raise EvalError(f"{model_dir}: vocab {sorted(letters)} ({model.tokenizer.vocab_size} tokens) is not the "
                            "CORE char alphabet (blank, |, a-z without w, U+02BB, U+02BC)")
        if model.model_sha256 != CORE_SHA256:
            raise EvalError(f"{model_dir}: best_model.pt sha256 {model.model_sha256[:12]} != pinned CORE "
                            f"{CORE_SHA256[:12]}")
        if model.encoder_config_sha256 != CORE_ENCODER_CONFIG_SHA256:
            raise EvalError(f"{model_dir}: encoder config.json sha256 {str(model.encoder_config_sha256)[:12]} != "
                            f"pinned XLS-R config {CORE_ENCODER_CONFIG_SHA256[:12]}")
    else:
        raise EvalError(f"not a CTC char judge: {name}")
    info = {"model_dir": rel(model_dir), "model_sha256": model.model_sha256, "tokenizer_sha256": model.tokenizer_sha256,
            "encoder_config_sha256": model.encoder_config_sha256, "vocab_size": model.tokenizer.vocab_size,
            "run": model.info, "normalize_audio": model.normalize_audio,
            "decoding": "greedy CTC (argmax, collapse repeats, drop blank) + ASR normalize_hypothesis"}
    log(f"judge {name}: {model.info.get('run_id')} on {model.device} ({model.precision}), sha256 "
        f"{model.model_sha256[:12]}")
    return CtcCharJudge(name, model, batch, info)


# --------------------------------------------------------------------------------------------- GigaAM

GIGAAM_POS_FRAMES = 5000           # pinned modeling_gigaam.py: extend_pe(pos_emb_max_len=5000), never extended
GIGAAM_FRAME_S = 0.04              # 10 ms hop x 4 subsampling


class GigaAMJudge(Judge):
    name = "gigaam"
    kind = "gigaam_conformer_ctc"
    # The rotary table covers 5000 encoder frames (200 s): a longer clip would get wrong positions (and a shape
    # error beyond 400 s). eval.score gives such a clip hyp "" with the judge flag `too_long_for_judge` (CER 1.0),
    # the same rule for every system; 1 s of margin for the subsampling edge.
    max_seconds = GIGAAM_POS_FRAMES * GIGAAM_FRAME_S - 1.0

    def __init__(self, asr: Any, device: Any, precision: str = "upstream", batch: int = 1,
                 info: dict[str, Any] | None = None):
        if precision not in ("upstream", "fp32"):
            raise EvalError("GigaAM precision must be 'upstream' (fp16 autocast encoder on CUDA) or 'fp32'")
        super().__init__(device, batch, precision, info)
        self.asr = asr
        self.enc_dtypes: set[str] = set()
        self.n_too_long = 0

    def effective_precision(self) -> str:
        cuda = (getattr(self.device, "type", None) or str(self.device)).startswith("cuda")
        return "fp16_autocast_encoder" if self.precision == "upstream" and cuda else "fp32"

    def _forward(self, x: Any, lens: Any) -> tuple[Any, Any]:
        if self.precision == "fp32":
            feats, flen = self.asr.preprocessor(x, lens)
            return self.asr.encoder(feats, flen)
        return self.asr.forward(x, lens)            # upstream: fp16 autocast for the encoder on CUDA, fp32 on CPU

    def transcribe_waves(self, waves: Sequence[np.ndarray], batch: int | None = None) -> list[str]:
        import torch

        limit = int(self.max_seconds * SR)
        out = [""] * len(waves)
        fit = [i for i, w in enumerate(waves) if len(w) <= limit]
        self.n_too_long += len(waves) - len(fit)     # eval.score never sends these; a direct caller gets ""
        for chunk in _chunks(fit, batch or self.batch):
            ws = [np.ascontiguousarray(waves[i], dtype=np.float32) for i in chunk]
            lens = torch.tensor([len(w) for w in ws], dtype=torch.long)
            x = torch.zeros(len(ws), int(lens.max()), dtype=torch.float32)
            for r, w in enumerate(ws):
                x[r, :len(w)] = torch.from_numpy(w)
            with torch.inference_mode():
                enc, enc_len = self._forward(x.to(self.device), lens.to(self.device))
                self.enc_dtypes.add(str(enc.dtype))
                decoded = self.asr.decoding.decode(self.asr.head, enc.float(), enc_len)
            for i, (text, _ids, _frames) in zip(chunk, decoded):
                out[i] = text
        return out

    def info(self) -> dict[str, Any]:
        return {**super().info(), "encoder_output_dtypes_seen": sorted(self.enc_dtypes),
                "max_seconds": self.max_seconds, "too_long_clips_skipped": self.n_too_long}


def _import_modeling_gigaam(model_dir: Path) -> Any:
    import importlib

    d = str(Path(model_dir).resolve())
    if d not in sys.path:
        sys.path.insert(0, d)
    mod = importlib.import_module("modeling_gigaam")
    if Path(mod.__file__).resolve().parent != Path(d):
        raise EvalError(f"modeling_gigaam was imported from {mod.__file__}, not from {d}")
    return mod


def load_gigaam(model_dir: Path, device: Any, precision: str = "upstream", batch: int = 1, verify: bool = True,
                loader: str = "direct") -> GigaAMJudge:
    """GigaAM-Multilingual large_ctc from the pinned folder (see the module docstring for the two loaders)."""
    import torch

    offline_env()
    model_dir = Path(model_dir)
    rec = download_record(model_dir, "gigaam", verify)
    load_info: dict[str, Any] = {"loader": loader}
    if loader == "direct":
        from hydra.utils import instantiate

        _import_modeling_gigaam(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["cfg"]
        with torch.device("cpu"):
            asr = instantiate(cfg["model"], _recursive_=False)
        state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
        state = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in state.items()}
        res = asr.load_state_dict(state, strict=False)
        del state
        bad_missing = [k for k in res.missing_keys if not k.startswith("preprocessor.")]
        if bad_missing or res.unexpected_keys:
            raise EvalError(f"GigaAM state dict does not fit: missing {bad_missing[:5]}, unexpected "
                            f"{list(res.unexpected_keys)[:5]}")
        load_info.update({"missing_keys_recomputed": list(res.missing_keys), "unexpected_keys": []})
    elif loader == "transformers":
        from transformers import AutoModel

        hf, loading = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True,
                                                output_loading_info=True)
        if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise EvalError(f"GigaAM from_pretrained: {loading}")
        asr = hf.model
    else:
        raise EvalError(f"unknown GigaAM loader {loader!r}")
    asr = asr.to(device).eval()
    if len(asr.decoding.tokenizer) != 70 or asr.decoding.blank_id != 70:
        raise EvalError("GigaAM decoding vocabulary is not the 70-symbol large_ctc vocabulary")
    n_params = sum(p.numel() for p in asr.parameters())
    info = {"model_dir": rel(model_dir), **rec, **load_info, "parameters": int(n_params),
            "model_sha256": rec["sha256"].get("pytorch_model.bin"), "files_sha256": sha256_obj(rec["sha256"]),
            "decoding": "greedy CTC (asr.decoding.decode; blank = last id), soundfile input, no ffmpeg",
            "encoder_precision": "fp16 autocast on CUDA (upstream GigaAM.forward)" if precision == "upstream"
            else "fp32 (preprocessor + encoder called without autocast)"}
    log(f"judge gigaam: {n_params / 1e6:.0f}M parameters on {device} ({precision}, loader {loader})")
    return GigaAMJudge(asr, device, precision, batch, info)


# --------------------------------------------------------------------------------------------- navai Whisper

class WhisperJudge(Judge):
    name = "navai"
    kind = "whisper_seq2seq"

    def __init__(self, model: Any, processor: Any, device: Any, precision: str = "fp32", batch: int = 16,
                 info: dict[str, Any] | None = None, fixed_batch: bool = True):
        super().__init__(device, batch, precision, info)
        self.model = model
        self.proc = processor
        self.fixed_batch = fixed_batch
        self.n_long = 0

    @property
    def _dtype(self) -> Any:
        return next(self.model.parameters()).dtype

    def _decode(self, ids: Any) -> list[str]:
        return [_SPECIAL.sub("", t).strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True)]

    def _short(self, waves: list[np.ndarray]) -> list[str]:
        import torch

        feats = self.proc.feature_extractor(waves, sampling_rate=SR, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = self.model.generate(feats.to(self.device, dtype=self._dtype), **WHISPER_GENERATE)
        return self._decode(ids)

    def _long(self, wave: np.ndarray) -> str:
        import torch

        fe = self.proc.feature_extractor(wave, sampling_rate=SR, return_tensors="pt", truncation=False,
                                         padding="longest", return_attention_mask=True)
        with torch.inference_mode():
            ids = self.model.generate(fe.input_features.to(self.device, dtype=self._dtype),
                                      attention_mask=fe.attention_mask.to(self.device), return_timestamps=True,
                                      **WHISPER_GENERATE)
        self.n_long += 1
        return self._decode(ids)[0]

    def transcribe_waves(self, waves: Sequence[np.ndarray], batch: int | None = None) -> list[str]:
        size = batch or self.batch
        limit = int(30 * SR)
        out = [""] * len(waves)
        short = [i for i, w in enumerate(waves) if len(w) <= limit]
        for i in (i for i, w in enumerate(waves) if len(w) > limit):
            out[i] = self._long(np.asarray(waves[i], dtype=np.float32))
        for chunk in _chunks(short, size):
            ws = [np.asarray(waves[i], dtype=np.float32) for i in chunk]
            if self.fixed_batch and len(ws) < size:
                ws = ws + [ws[-1]] * (size - len(ws))      # fixed batch shape; the copies' outputs are dropped
            for i, text in zip(chunk, self._short(ws)):
                out[i] = text
        return out

    def info(self) -> dict[str, Any]:
        return {**super().info(), "long_form_clips": self.n_long, "fixed_batch": self.fixed_batch}


def load_whisper(model_dir: Path, device: Any, precision: str = "fp32", batch: int = 16,
                 verify: bool = True) -> WhisperJudge:
    import torch

    offline_env()
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_dir = Path(model_dir)
    rec = download_record(model_dir, "navai", verify)
    dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16}
    if precision not in dtypes:
        raise EvalError("navai precision must be fp32 or bf16")
    proc = WhisperProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(str(model_dir), local_files_only=True,
                                                            dtype=dtypes[precision]).to(device).eval()
    gc_ = model.generation_config
    shipped = {k: getattr(gc_, k, None) for k in WHISPER_SHIPPED}
    if shipped != WHISPER_SHIPPED:
        raise EvalError(f"navai generation_config {shipped} != expected {WHISPER_SHIPPED}")
    if "<|uz|>" not in (getattr(gc_, "lang_to_id", None) or {}):
        raise EvalError("navai generation_config has no <|uz|> language token")
    info = {"model_dir": rel(model_dir), **rec, "parameters": int(sum(p.numel() for p in model.parameters())),
            "model_sha256": rec["sha256"].get("model.safetensors"), "files_sha256": sha256_obj(rec["sha256"]),
            "generate": dict(WHISPER_GENERATE), "shipped_generation_config": shipped,
            "decoding": "greedy short-form (padded to 30 s, fixed batch); > 30 s sequential long-form at batch 1"}
    log(f"judge navai: whisper-medium-uzbek on {device} ({precision}), batch {batch}")
    return WhisperJudge(model, proc, device, precision, batch, info)


# --------------------------------------------------------------------------------------------- factory

def load_judge(name: str, *, model_dir: str | os.PathLike | None = None, device: str | None = None,
               precision: str | None = None, batch: int | None = None, verify: bool = True,
               root: Path = REPO_ROOT, **kwargs: Any) -> Judge:
    if name not in NAMES:
        raise EvalError(f"unknown judge {name!r}; choose from {', '.join(NAMES)}")
    offline_env()
    dev = pick_device(device)
    deterministic()
    d = Path(model_dir) if model_dir else Path(root) / DEFAULT_DIRS[name]
    prec = precision or DEFAULT_PRECISION[name]
    bs = int(batch or DEFAULT_BATCH[name])
    t0 = time.time()
    if name == "gigaam":
        judge: Judge = load_gigaam(d, dev, prec, bs, verify, loader=kwargs.get("loader", "direct"))
    elif name == "navai":
        judge = load_whisper(d, dev, prec, bs, verify)
    else:
        judge = load_ctc_char(name, d, dev, prec, bs, verify, kwargs.get("encoder_config"))
    judge._info["load_s"] = round(time.time() - t0, 2)
    return judge


# --------------------------------------------------------------------------------------------- CLI

GIGAAM_MODULE_IMPORTS = ("hydra", "omegaconf", "numpy", "soundfile", "torch", "torchaudio", "huggingface_hub",
                         "sentencepiece", "transformers")


def cmd_check_env(args: argparse.Namespace) -> int:
    """Import checks of envs/eval (no model is loaded and no GigaAM code is executed)."""
    import importlib

    report: dict[str, Any] = {"checked_at": utc_now(), "python": sys.version.split()[0]}
    for mod in sorted(set(GIGAAM_MODULE_IMPORTS) | {"soxr", "pyloudnorm", "rapidfuzz", "pandas", "yaml"}):
        try:
            m = importlib.import_module(mod)
            report[f"import {mod}"] = getattr(m, "__version__", "ok")
        except Exception as e:  # noqa: BLE001 - report only
            report[f"import {mod}"] = f"FAILED {type(e).__name__}: {e}"
    import torch
    import torchaudio

    report["torchaudio MelSpectrogram"] = hasattr(torchaudio.transforms, "MelSpectrogram")
    report["cuda_available"] = torch.cuda.is_available()
    report["cuda_build"] = torch.version.cuda
    from transformers import WhisperForConditionalGeneration, Wav2Vec2ForCTC  # noqa: F401

    report["transformers whisper / wav2vec2 classes"] = "ok"
    for mod in ("frontend.normalize", "frontend.translit", "frontend.syllables", "third_party.asr_ctc.model",
                "prep.asr", "eval.textnorm", "eval.metrics", "eval.stats", "eval.decision", "eval.score",
                "eval.select", "eval.download"):
        importlib.import_module(mod)
        report[f"import {mod}"] = "ok"
    failed = [k for k, v in report.items() if isinstance(v, str) and v.startswith("FAILED")]
    report["ok"] = not failed
    print(json.dumps(report, indent=2))
    if args.write:
        write_json(Path(args.write), report)
    return 0 if not failed else 1


def _smoke_items(manifest: Path, ids_file: Path, n: int) -> list[tuple[str, str, str]]:
    from eval.common import iter_jsonl, read_ids

    ids = read_ids(ids_file)[:n]
    recs = {r["id"]: r for r in iter_jsonl(manifest) if r.get("id") in set(ids)}
    missing = [i for i in ids if i not in recs]
    if missing:
        raise EvalError(f"{len(missing)} smoke ids are not in {manifest.name}")
    return [(i, str(REPO_ROOT / recs[i]["audio_16k"]), recs[i]["text_norm"]) for i in ids]


def _rates(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, Any]:
    from eval.metrics import corpus_rates, utterance_counts
    from eval.textnorm import score_norm

    rows = [utterance_counts(r, score_norm(h)) for r, h in zip(refs, hyps)]
    return {k: v for k, v in corpus_rates(rows).items() if k in ("cer", "wer", "syler", "failure_rate")}


def batch_composition_check(judge: Judge, waves: Sequence[np.ndarray], others: Sequence[np.ndarray],
                            refs: Sequence[str], batch: int, h1: Sequence[str] | None = None) -> dict[str, Any]:
    """Does a clip's text depend on the other clips of its batch AT THE PRODUCTION BATCH SIZE?

    Three decodes of the same clips at `batch` (eval.score's setting, e.g. navai 16): the given order; the reversed
    order (other positions, and other padding copies in the last batch); and each clip interleaved with other val
    clips (`others`), i.e. other batch partners. Counts of per-clip identical hypotheses against the first decode,
    the CER at the production batch, and its agreement with batch 1 (`h1`). Numbers only."""
    n = len(waves)
    t0 = time.time()
    hp = judge.transcribe_waves(list(waves), batch=batch)
    out: dict[str, Any] = {"batch": int(batch), "n_clips": n, "wall_s": round(time.time() - t0, 2),
                           "rates": _rates(refs, hp)}
    if h1 is not None:
        out["identical_to_batch1"] = sum(a == b for a, b in zip(hp, h1))
    rev = judge.transcribe_waves(list(waves)[::-1], batch=batch)[::-1]
    out["reversed_order_identical"] = sum(a == b for a, b in zip(hp, rev))
    if others:
        mixed: list[np.ndarray] = []
        pos: list[int] = []
        for i, w in enumerate(waves):
            pos.append(len(mixed))
            mixed.append(w)
            mixed.append(others[i % len(others)])
        hm = judge.transcribe_waves(mixed, batch=batch)
        out["other_partners_identical"] = sum(hp[i] == hm[p] for i, p in enumerate(pos))
        out["n_other_clips"] = len(others)
    return out


def cmd_smoke(args: argparse.Namespace) -> int:
    """GPU smoke of every judge on real val clips (numbers only: CER, agreement batch 1 vs batch 2, the batch
    composition check at the production batch size, VRAM, RTF)."""
    import torch

    from eval.audio import MIN_SAMPLES, load_clip
    from eval.textnorm import score_norm

    all_items = _smoke_items(Path(args.manifest), Path(args.ids), 2 * args.n)
    items, extra = all_items[:args.n], all_items[args.n:]
    clips = [load_clip(Path(p), uid) for uid, p, _ in all_items]
    bad = [c.uid for c in clips if c.failure]
    if bad:
        raise EvalError(f"{len(bad)} smoke clips could not be read")
    waves = [c.wave for c in clips[:len(items)]]
    others = [c.wave for c in clips[len(items):]]
    audio_s = sum(c.duration_s for c in clips[:len(items)])
    refs = [score_norm(t) for _, _, t in items]
    t = np.arange(int(35 * SR)) / SR
    synthetic = {"short_0.2s_tone": (0.1 * np.sin(2 * np.pi * 220 * t[:int(0.2 * SR)])).astype(np.float32),
                 "long_35s_tone": (0.1 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 2 * t) > 0)).astype(
                     np.float32)}
    report: dict[str, Any] = {"started_at": utc_now(), "n_clips": len(items), "n_other_clips": len(extra),
                              "audio_s": round(audio_s, 2), "ids_file": str(args.ids), "judges": {}}
    for name in args.judges:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        judge = load_judge(name, device=args.device)
        res: dict[str, Any] = {"info": judge.info(), "identity": judge.identity()}
        t0 = time.time()
        h1 = judge.transcribe_waves(waves, batch=1)
        res["batch1_wall_s"] = round(time.time() - t0, 2)
        res["batch1_rtf"] = round((time.time() - t0) / audio_s, 5)
        res["batch1_rates"] = _rates(refs, h1)
        t0 = time.time()
        h2 = judge.transcribe_waves(waves, batch=2)
        res["batch2_wall_s"] = round(time.time() - t0, 2)
        res["batch2_identical_hypotheses"] = sum(a == b for a, b in zip(h1, h2))
        h1b = judge.transcribe_waves(waves[:4], batch=1)
        res["batch1_repeat_identical"] = sum(a == b for a, b in zip(h1[:4], h1b))
        prod = int(DEFAULT_BATCH[name])
        if prod > 1:                                   # navai: what eval.score really runs
            res["production_batch"] = batch_composition_check(judge, waves, others, refs, prod, h1)
        for key, w in synthetic.items():
            w2 = np.concatenate([w, np.zeros(max(0, MIN_SAMPLES - len(w)), dtype=np.float32)])
            t0 = time.time()
            out = judge.transcribe_waves([w2], batch=1)
            res[f"synthetic_{key}"] = {"ok": isinstance(out[0], str), "hyp_chars": len(out[0]),
                                       "wall_s": round(time.time() - t0, 2)}
        if torch.cuda.is_available():
            res["peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            res["peak_vram_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        res["info"] = judge.info()
        report["judges"][name] = res
        pb = res.get("production_batch")
        log(f"smoke {name}: CER {res['batch1_rates']['cer']:.4f}, batch2 identical "
            f"{res['batch2_identical_hypotheses']}/{len(items)}, RTF {res['batch1_rtf']}"
            + (f"; batch {pb['batch']}: CER {pb['rates']['cer']:.4f}, reversed identical "
               f"{pb['reversed_order_identical']}/{len(items)}, other partners identical "
               f"{pb.get('other_partners_identical')}/{len(items)}" if pb else ""))
        judge.close()
        del judge
    report["finished_at"] = utc_now()
    write_json(Path(args.out), report)
    log(f"smoke report -> {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m eval.judges", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check-env", help="import checks of envs/eval (no model loaded)")
    p.add_argument("--write", default=None)
    p.set_defaults(fn=cmd_check_env)
    p = sub.add_parser("smoke", help="GPU smoke of the judges on real val clips (numbers only)")
    p.add_argument("--judges", nargs="+", choices=NAMES, default=list(NAMES))
    p.add_argument("--manifest", default="data/manifests/feruza_val.jsonl")
    p.add_argument("--ids", default="data/manifests/selection_val50_ids.txt")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="experiments/eval_smoke/judges.json")
    p.set_defaults(fn=cmd_smoke)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except EvalError as e:
        log(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
