"""Test support for tests/test_trackc_*.py (never used by a queue line).

- `FakeOmniVoice`: the parts of `omnivoice.OmniVoice` (0.2.1) the adapter uses: `from_pretrained` (records its
  arguments and the offline env vars at call time), `generate(text, language, ref_text, ref_audio,
  voice_clone_prompt, instruct, duration, speed, generation_config, normalize_text, **kw)` returning `[np.ndarray]`
  at 24 kHz whose length is proportional to the text and whose content comes from `torch.rand` (so it depends only
  on the seed set before the call), `create_voice_clone_prompt`, `_estimate_target_tokens`, `_asr_pipe`,
  `sampling_rate`, an `audio_tokenizer` with `config.frame_rate` and `parameters()`. Markers in a text trigger the
  failure paths: "xboomx" raises ValueError (its message repeats the text), "xcudax" raises RuntimeError("CUDA
  error ..."), "xemptyx" returns no samples, "xnanx" returns NaN samples, "xasrx" loads a fake ASR pipeline.
- `FakeGenConfig`: a dataclass with the OmniVoiceGenerationConfig 0.2.1 fields and defaults.
- `make_model_dir`: a fake models/trackc/omnivoice tree (small files) + download.json, and the matching pins dict.
- `make_reference_repo`: a fake repo root with data/processed/f5/reference.json, feruza_train.jsonl and a 24 kHz
  reference wav (synthetic noise), whose transcript is the given (test) text.
Sentences are our own; no FeruzaSpeech text is used.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from recipes.trackc import pins

CHARS_PER_S = 14.0


@dataclass
class FakeGenConfig:
    num_step: int = 32
    guidance_scale: float = 2.0
    t_shift: float = 0.1
    layer_penalty_factor: float = 5.0
    position_temperature: float = 5.0
    class_temperature: float = 0.0
    denoise: bool = True
    preprocess_prompt: bool = True
    postprocess_output: bool = True
    audio_chunk_duration: float = 15.0
    audio_chunk_threshold: float = 30.0
    pad_duration: float = 0.1
    fade_duration: float = 0.1


@dataclass
class FakePrompt:
    ref_audio_tokens: Any
    ref_text: str
    ref_rms: float


class _Param:
    def __init__(self, n: int):
        self.n = n

    def numel(self) -> int:
        return self.n


class FakeAudioTokenizer:
    config = SimpleNamespace(frame_rate=pins.OMNIVOICE_FRAME_RATE, hop_length=960)

    def __init__(self):
        self._params = [_Param(1000), _Param(24)]

    def parameters(self):
        return iter(self._params)


class FakeOmniVoice:
    loads: list[dict[str, Any]] = []

    def __init__(self):
        self.sampling_rate = pins.OMNIVOICE_SR
        self.audio_tokenizer = FakeAudioTokenizer()
        self.llm = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
        self._asr_pipe = None
        self._params = [_Param(5000), _Param(7)]
        self.calls: list[dict[str, Any]] = []
        self.prompt_calls: list[dict[str, Any]] = []

    @classmethod
    def from_pretrained(cls, path, *args, **kwargs):
        cls.loads.append({"path": str(path), "args": args, "kwargs": dict(kwargs),
                          "env": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}})
        return cls()

    def parameters(self):
        return iter(self._params + list(self.audio_tokenizer.parameters()))

    def _estimate_target_tokens(self, text, ref_text, num_ref_audio_tokens, speed=1.0):
        return max(1, int(len(text) / CHARS_PER_S * pins.OMNIVOICE_FRAME_RATE))

    def create_voice_clone_prompt(self, ref_audio, ref_text=None, preprocess_prompt=True):
        import torch

        wave, sr = ref_audio
        self.prompt_calls.append({"shape": tuple(wave.shape), "sr": sr, "ref_text": ref_text,
                                  "preprocess_prompt": preprocess_prompt, "is_tensor": isinstance(wave, torch.Tensor)})
        if ref_text is None:
            self._asr_pipe = object()               # what upstream would do: load whisper
        n = max(1, int(wave.shape[-1] / 960))
        return FakePrompt(torch.zeros(8, n, dtype=torch.long), ref_text or "", 0.05)

    def generate(self, text, language=None, ref_text=None, ref_audio=None, voice_clone_prompt=None, instruct=None,
                 duration=None, speed=None, generation_config=None, normalize_text=False, **kwargs):
        import torch

        self.calls.append({"text": text, "language": language, "ref_text": ref_text, "ref_audio": ref_audio,
                           "voice_clone_prompt": voice_clone_prompt, "instruct": instruct, "duration": duration,
                           "speed": speed, "generation_config": generation_config, "normalize_text": normalize_text,
                           "kwargs": dict(kwargs)})
        if "xboomx" in text:
            raise ValueError(f"cannot read {text!r}")
        if "xcudax" in text:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        if "xasrx" in text:
            self._asr_pipe = object()
        n = max(1, int(len(text) / CHARS_PER_S * self.sampling_rate))
        if "xemptyx" in text:
            return [np.zeros(0, dtype=np.float32)]
        audio = (torch.rand(n) * 0.6 - 0.3).numpy().astype(np.float32)
        if "xnanx" in text:
            audio[n // 2] = np.nan
        return [audio]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_model_dir(root: Path, *, with_tokenizer_dir: bool = True, record: bool = True,
                   tamper: str | None = None) -> tuple[Path, dict[str, tuple[int, str]]]:
    """A fake OmniVoice folder at <root>/models/trackc/omnivoice/hf with small files named like the real ones (so
    the safetensors re-hash path runs) and download.json; returns (dir, pins-like files dict)."""
    d = Path(root) / pins.OMNIVOICE_DIR
    names = ["model.safetensors", "config.json", "tokenizer.json", "audio_tokenizer/model.safetensors",
             "audio_tokenizer/config.json"]
    if not with_tokenizer_dir:
        names = [n for n in names if not n.startswith("audio_tokenizer/")]
    files: dict[str, tuple[int, str]] = {}
    for i, name in enumerate(names):
        data = f"fake {name} {i}\n".encode("utf-8")
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        files[name] = (len(data), _sha(data))
    if record:
        rec = {"repo": pins.OMNIVOICE_REPO, "revision": pins.OMNIVOICE_REVISION,
               "files": {n: {"size": s, "sha256": h, "source": "test"} for n, (s, h) in files.items()}}
        (d.parent / "download.json").write_text(json.dumps(rec), encoding="utf-8")
    if tamper:
        (d / tamper).write_bytes(b"X" * files[tamper][0])     # same size, other content
    return d, files


def make_reference_repo(root: Path, text: str, *, seconds: float = 1.5, split_manifest: str = "feruza_train.jsonl",
                        sha_override: str | None = None, sr: int = pins.OMNIVOICE_SR, with_text: bool = True
                        ) -> tuple[Path, str]:
    """<root> with reference.json naming pins.F5_REF_ID, the manifest record and a 24 kHz wav; returns (root, the
    wav's sha256). A synthetic wav cannot have the real clip's sha256 prefix: tests monkeypatch
    `pins.F5_REF_SHA_PREFIX` to `sha[:8]`."""
    import soundfile as sf

    root = Path(root)
    rng = np.random.default_rng(7)
    wav = root / "data" / "processed" / "feruza" / "wav24k" / f"{pins.F5_REF_ID}.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), (0.05 * rng.standard_normal(int(seconds * sr))).astype(np.float32), sr, subtype="PCM_16")
    sha = _sha(wav.read_bytes())
    want = sha_override or sha
    ref = root / pins.F5_REFERENCE_JSON
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(json.dumps({"id": pins.F5_REF_ID, "audio_24k": wav.relative_to(root).as_posix(),
                               "audio_sha256": want}), encoding="utf-8")
    man = root / "data" / "manifests" / split_manifest
    man.parent.mkdir(parents=True, exist_ok=True)
    rec = {"id": pins.F5_REF_ID, "audio_24k": wav.relative_to(root).as_posix(), "split": "train"}
    if with_text:
        rec["text_norm"] = text
    man.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    return root, sha
