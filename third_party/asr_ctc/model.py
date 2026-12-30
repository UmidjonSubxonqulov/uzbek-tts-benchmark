# Adapted from the authors' CTC ASR code base: src/models/ctc.py
#   source sha256: 3d2ddec72e7700eb562fba3212f067fae72b3762fe5bbd3e0b482c21ba451836
# and: src/eval/evaluate.py (`load_run`, `LoadedRun.autocast`)
#   source sha256: e7925fbff671166af1f9ea5399e59511c7566e61ddd8f3b1d7c064aff4ceee6a
# and: src/train.py (`_eval_batch`: log_softmax(logits.float()),
#   output_lengths, argmax, greedy_ids, decode + normalize_hypothesis)
#   source sha256: dff1af90b68996188f72878d5e686fd6405805c438b4ec8ba1a20f6caecfc66e
# Copied unchanged: BLANK_ID, `config_overrides`, `output_lengths`, `greedy_ids`, the sha256 checks of `load_run`.
# Changes (declared):
#   - `build_model_offline` builds Wav2Vec2ForCTC from a local XLS-R `config.json` (the file the ASR project read
#     from its HF cache) instead of `from_pretrained`, so no Hub access and no 1.27 GB encoder download are needed;
#     every weight is then replaced by best_model.pt (strict load), exactly as `load_run` does;
#   - the model folder layout is the one `prep.feruza --steps copy_asr` writes (models/asr/<run>/), or the ASR
#     experiment folder itself; run.yaml is not re-parsed: model settings, precision and normalize_audio come from
#     run_manifest.json (`config`), which `src/train.py` wrote from the same merged run config;
#   - autocast: bf16 on CUDA as in training; on the CPU the default is fp32 (the ASR project kept bf16 there only to
#     reproduce its stored numbers bit for bit; CPU use here is a plumbing test).
# See third_party/asr_ctc/NOTICE.md.
"""Load and run the authors' CHAR CTC ASR model (XLS-R 300M + linear CTC head) without network access."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from third_party.asr_ctc.features import collate_audio, zero_mean_unit_var
from third_party.asr_ctc.normalize import normalize_hypothesis
from third_party.asr_ctc.units import BLANK_ID, CharTokenizer, _sha256_file, dir_sha256

MODEL_FILE = "best_model.pt"
ENCODER_CONFIG = Path("encoder") / "config.json"     # inside a copied model folder (prep copy_asr)
PRECISIONS = ("auto", "bf16", "fp16", "fp32")


class AsrModelError(RuntimeError):
    """The model folder does not match what training recorded (sha256, tokenizer, settings)."""


def config_overrides(settings: dict[str, Any], vocab_size: int) -> dict[str, Any]:
    """Wav2Vec2Config fields forced for CTC fine-tuning; checkpoint defaults differ (sum loss, layerdrop 0.1)."""
    return {"vocab_size": int(vocab_size), "pad_token_id": BLANK_ID, "ctc_loss_reduction": settings["ctc_loss_reduction"],
            "ctc_zero_infinity": True, "layerdrop": float(settings["layerdrop"]),
            "mask_time_prob": float(settings["mask_time_prob"]),
            "mask_feature_prob": float(settings["mask_feature_prob"])}


def output_lengths(model: Any, attention_mask: Any) -> Any:
    """Number of valid CTC frames per row (same formula the model uses for its loss)."""
    return model._get_feat_extract_output_lengths(attention_mask.sum(-1)).to(attention_mask.device).long()


def greedy_ids(frame_ids: Sequence[int], blank_id: int = BLANK_ID) -> list[int]:
    """Greedy CTC: collapse repeated frame labels, then drop blanks."""
    out: list[int] = []
    prev = None
    for t in frame_ids:
        t = int(t)
        if t != prev and t != blank_id:
            out.append(t)
        prev = t
    return out


def build_model_offline(config_path: Path, settings: dict[str, Any], vocab_size: int) -> Any:
    """Wav2Vec2ForCTC from a local config.json + the run's overrides, randomly initialised, fp32 on the CPU."""
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    config = Wav2Vec2Config.from_json_file(str(config_path))
    for key, value in config_overrides(settings, vocab_size).items():
        setattr(config, key, value)
    config._attn_implementation = settings.get("attn_implementation", "sdpa")
    return Wav2Vec2ForCTC(config)


def _quiet_transformers() -> None:
    with contextlib.suppress(ImportError):
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()


@dataclass
class LoadedCtc:
    """A verified CHAR CTC model in eval mode with its tokenizer."""

    model: Any
    tokenizer: CharTokenizer
    device: Any
    precision: str                      # effective autocast precision: bf16 | fp16 | fp32
    normalize_audio: bool
    settings: dict[str, Any]
    model_sha256: str
    tokenizer_sha256: str
    encoder_config_sha256: str
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def vocab(self) -> list[str]:
        return self.tokenizer.tokens

    def autocast(self) -> Any:
        import torch

        if self.precision == "fp32":
            return contextlib.nullcontext()
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def prepare(self, wave: np.ndarray) -> np.ndarray:
        """Model input for one utterance (float32, 16 kHz mono): zero mean / unit variance when the run did it."""
        wave = np.asarray(wave, dtype=np.float32)
        return zero_mean_unit_var(wave) if self.normalize_audio else wave

    def log_probs(self, waves: Sequence[np.ndarray]) -> list[np.ndarray]:
        """log_softmax(logits.float()) of every utterance, trimmed to its valid frames: list of (T_i, V) float32."""
        import torch

        batch = collate_audio([(i, self.prepare(w)) for i, w in enumerate(waves)])
        iv = batch["input_values"].to(self.device, non_blocking=True)
        am = batch["attention_mask"].to(self.device, non_blocking=True)
        with torch.no_grad():
            with self.autocast():
                logits = self.model(input_values=iv, attention_mask=am).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            frames = output_lengths(self.model, am).cpu().tolist()
            lp = log_probs.cpu().numpy()
        return [lp[r, :int(n)] for r, n in enumerate(frames)]

    def greedy_text(self, log_probs: np.ndarray) -> str:
        """Greedy CTC transcript in the ASR alphabet (normalize_hypothesis, as the ASR dev/test path)."""
        ids = greedy_ids(np.asarray(log_probs).argmax(axis=-1).tolist())
        return normalize_hypothesis(self.tokenizer.decode(ids))


def _settings_from_manifest(manifest: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    settings = cfg.get("model") or (manifest.get("model") or {}).get("settings")
    if not isinstance(settings, dict):
        raise AsrModelError("run_manifest.json has no model settings (config.model)")
    missing = [k for k in ("ctc_loss_reduction", "layerdrop", "mask_time_prob", "mask_feature_prob") if k not in settings]
    if missing:
        raise AsrModelError(f"run_manifest.json model settings lack {', '.join(missing)}")
    return dict(settings), dict(cfg)


def resolve_precision(precision: str, device_type: str, trained: str) -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    if precision != "auto":
        return precision
    return ("bf16" if trained == "bf16" else "fp32") if device_type == "cuda" else "fp32"


def load_char_model(model_dir: Path, device: Any = "cpu", *, encoder_config: Path | None = None,
                    verify_sha256: bool = True, precision: str = "auto") -> LoadedCtc:
    """Load `model_dir` (best_model.pt, best.json, run_manifest.json, tokenizer/) after the `load_run` checks.

    `encoder_config` is the XLS-R config.json; default `model_dir/encoder/config.json` (written by copy_asr).
    """
    import torch

    model_dir = Path(model_dir)
    best = json.loads((model_dir / "best.json").read_text(encoding="utf-8"))
    manifest = json.loads((model_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if not isinstance(best, dict) or not best.get("sha256"):
        raise AsrModelError(f"{model_dir}: best.json missing or without sha256")
    tok_record = manifest.get("tokenizer") if isinstance(manifest, dict) else None
    if not isinstance(tok_record, dict) or not tok_record.get("sha256"):
        raise AsrModelError(f"{model_dir}: run_manifest.json has no tokenizer sha256")
    model_path = model_dir / MODEL_FILE
    if not model_path.is_file():
        raise AsrModelError(f"{model_dir}: {MODEL_FILE} missing")
    model_sha = _sha256_file(model_path) if verify_sha256 else str(best["sha256"])
    if model_sha != best["sha256"]:
        raise AsrModelError(f"{MODEL_FILE} sha256 {model_sha[:12]} != best.json {str(best['sha256'])[:12]}")
    tok_dir = model_dir / "tokenizer"
    if not tok_dir.is_dir():
        raise AsrModelError(f"{model_dir}: tokenizer/ copy missing")
    tokenizer_sha = dir_sha256(tok_dir)
    if tokenizer_sha != tok_record["sha256"]:
        raise AsrModelError(f"tokenizer/ sha256 {tokenizer_sha[:12]} != run_manifest {str(tok_record['sha256'])[:12]}")
    tokenizer = CharTokenizer.load(tok_dir)
    if tokenizer.blank_id != BLANK_ID:
        raise AsrModelError(f"tokenizer blank_id must be {BLANK_ID}")
    if tok_record.get("vocab_size") is not None and int(tok_record["vocab_size"]) != tokenizer.vocab_size:
        raise AsrModelError(f"tokenizer vocab_size {tokenizer.vocab_size} != run_manifest {tok_record['vocab_size']}")
    settings, cfg = _settings_from_manifest(manifest)
    config_path = Path(encoder_config) if encoder_config is not None else model_dir / ENCODER_CONFIG
    if not config_path.is_file():
        raise AsrModelError(f"encoder config.json not found: {config_path}")
    device = torch.device(device)
    _quiet_transformers()
    model = build_model_offline(config_path, settings, tokenizer.vocab_size)
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    try:
        model.load_state_dict(state)
    except RuntimeError as err:  # missing/unexpected keys or a head of another vocabulary size
        raise AsrModelError(f"{MODEL_FILE} does not fit the model: {str(err).splitlines()[0]}") from None
    del state
    model = model.to(device).eval()
    eff = resolve_precision(precision, device.type, str(cfg.get("precision", "bf16")))
    return LoadedCtc(model, tokenizer, device, eff, bool(cfg.get("normalize_audio", True)), settings, model_sha,
                     tokenizer_sha, _sha256_file(config_path),
                     {"run_id": manifest.get("run_id"), "best_step": best.get("step"),
                      "encoder_revision": settings.get("encoder_revision")})
