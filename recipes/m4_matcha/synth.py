"""Matcha synthesis with our tokens and the shared HiFi-GAN (CONTRACTS 4.1 "Synthesis"; D-004).

Follows `matcha/cli.py` at 289ef51 (sha256 6a701525e30d131995d7414679c822c24fccbf53446a7d3d4a2946efec3f05f5) for a
custom checkpoint: `intersperse(ids, 0)`, `MatchaTTS.synthesise(n_timesteps=10, temperature=0.667,
length_scale=1.0)`, `to_waveform` = vocoder(mel).clamp(-1, 1) then the bias Denoiser (mode "zeros", strength
0.00025). Differences: our tokens instead of espeak phonemes; our vocoder file (the CLI only knows its two
downloadable vocoders); `load_from_checkpoint(..., weights_only=False)` (torch >= 2.6); a per-utterance seed
derived from (seed, id) so every file is reproducible independently of order; output resampled from 22050 Hz with
soxr VHQ and written as PCM16 (the CLI writes 22050 Hz PCM_24).

Texts: a JSONL file with `id` and `text_norm` (e.g. a manifest or the TTS-Eval set), or a TSV `id<TAB>text_norm`,
or plain lines of text_norm (ids are the 1-based line numbers, zero-padded). Files are written atomically and
existing ones are skipped, so an interrupted run resumes. An empty or non-finite output writes no file and is listed
in synth.json `failures` ({"id", "reason"}, as the VITS recipe), which eval.score counts as CER 1.0 (PREREG 4).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from recipes.m4_matcha import compat
from recipes.m4_matcha import tokens as T
from recipes.m4_matcha.common import RecipeError, log, sha256_file, utc_now, write_json

MATCHA_SR = 22050
DEFAULTS = {"n_timesteps": 10, "temperature": 0.667, "length_scale": 1.0, "denoiser_strength": 0.00025}


def read_texts(path: Path) -> list[tuple[str, str]]:
    path = Path(path)
    items: list[tuple[str, str]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    if path.suffix == ".jsonl":
        for line in lines:
            if line.strip():
                rec = json.loads(line)
                text = rec.get("text_norm", rec.get("text"))
                if rec.get("id") is None or text is None:
                    raise RecipeError(f"{path.name}: JSONL records need 'id' and 'text_norm'")
                items.append((str(rec["id"]), str(text)))
    else:
        width = max(5, len(str(len(lines))))
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            if "\t" in line:
                uid, text = line.split("\t", 1)
            else:
                uid, text = f"{i:0{width}d}", line
            items.append((uid.strip(), text.strip()))
    seen: set[str] = set()
    for uid, _ in items:
        if not uid or "/" in uid or "\\" in uid or uid in (".", ".."):
            raise RecipeError(f"unusable utterance id {uid!r}")
        if uid in seen:
            raise RecipeError(f"duplicate utterance id {uid!r}")
        seen.add(uid)
    return items


def utterance_seed(seed: int, uid: str) -> int:
    return int(hashlib.sha256(f"{seed}:{uid}".encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF


def variant_from_checkpoint(ckpt: dict[str, Any]) -> str | None:
    dm = ckpt.get("datamodule_hyper_parameters") or {}
    cleaners = dm.get("cleaners") if hasattr(dm, "get") else None
    return T.variant_of(list(cleaners)) if cleaners else None


def resample(audio, sr_in: int, sr_out: int):
    import numpy as np

    if sr_in == sr_out:
        return audio.astype(np.float32)
    import soxr

    return soxr.resample(audio.astype(np.float32), sr_in, sr_out, quality="VHQ").astype(np.float32)


def audio_failure(audio) -> str | None:
    """PREREG 4 failure label of a waveform ("empty" / "non-finite output"), or None when it can be written.

    A failed utterance writes no wav and is listed in synth.json `failures` as {"id", "reason"} (the VITS recipe's
    format), which eval.score reads as CER 1.0. Without this, NaN audio would be written as PCM16, where
    libsndfile turns NaN into an integer that depends on the build."""
    import numpy as np

    a = np.asarray(audio)
    if a.size == 0:
        return "empty"
    if not np.isfinite(a).all():
        return "non-finite output"
    return None


def write_wav(path: Path, audio, sr: int) -> None:
    import numpy as np
    import soundfile as sf

    path = Path(path)
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.wav")
    sf.write(str(tmp), np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
    os.replace(tmp, path)


def synthesize(*, ckpt: Path, vocoder: Path, texts: Path, out: Path, sr: int = 16000, variant: str | None = None,
               n_timesteps: int = DEFAULTS["n_timesteps"], temperature: float = DEFAULTS["temperature"],
               length_scale: float = DEFAULTS["length_scale"],
               denoiser_strength: float = DEFAULTS["denoiser_strength"], seed: int = 1234,
               device: str | None = None, mas: str = "auto", overwrite: bool = False) -> dict[str, Any]:
    import torch

    info = compat.prepare_matcha(mas)
    from matcha.hifigan.denoiser import Denoiser
    from matcha.models.matcha_tts import MatchaTTS

    from recipes.vocoder_hifigan.model_io import load_generator

    if n_timesteps <= 0 or temperature < 0 or length_scale <= 0 or denoiser_strength < 0:
        raise RecipeError("invalid synthesis parameters")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    items = read_texts(texts)

    ck = compat.torch_load_trusted(ckpt)
    ck_variant = variant_from_checkpoint(ck)
    if variant and ck_variant and variant != ck_variant:
        raise RecipeError(f"--variant {variant} but the checkpoint was trained on variant {ck_variant}")
    variant = variant or ck_variant
    if variant is None:
        raise RecipeError("cannot infer the token variant from the checkpoint; pass --variant")
    global_step = ck.get("global_step")
    del ck

    model = MatchaTTS.load_from_checkpoint(str(ckpt), map_location=dev, weights_only=False)
    model.eval()
    if int(model.n_vocab) != len(T.get_vocab(variant)):
        raise RecipeError(f"checkpoint n_vocab {model.n_vocab} != len(vocab {variant}) {len(T.get_vocab(variant))}")
    voc, _h = load_generator(vocoder, dev)
    denoiser = Denoiser(voc, mode="zeros") if denoiser_strength > 0 else None

    params = {"n_timesteps": n_timesteps, "temperature": temperature, "length_scale": length_scale,
              "denoiser_strength": denoiser_strength, "denoiser_mode": "zeros", "seed": seed,
              "seed_rule": "torch.manual_seed(int(sha256(f'{seed}:{id}')[:8], 16) & 0x7FFFFFFF) per utterance",
              "sr_out": sr, "resampler": "soxr VHQ" if sr != MATCHA_SR else None, "subtype": "PCM_16"}
    ckpt_sha, voc_sha = sha256_file(Path(ckpt)), sha256_file(Path(vocoder))
    prev = out / "synth.json"
    if prev.is_file() and not overwrite:
        old = json.loads(prev.read_text(encoding="utf-8"))
        if (old.get("ckpt_sha256"), old.get("vocoder_sha256"), old.get("params")) != (ckpt_sha, voc_sha, params):
            raise RecipeError(f"{out} holds audio from another checkpoint, vocoder or parameter set; use a new "
                              "--out or --overwrite")
    rows, failures, t_all, n_done, n_skip = [], [], time.time(), 0, 0
    for uid, text in items:
        wav_path = out / f"{uid}.wav"
        if wav_path.exists() and not overwrite:
            n_skip += 1
            continue
        toks = T.token_string(text, variant).split(" ")
        ids = T.intersperse(T.encode_tokens(toks, variant), 0)
        x = torch.tensor(ids, dtype=torch.long, device=dev)[None]
        x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=dev)
        torch.manual_seed(utterance_seed(seed, uid))
        t0 = time.time()
        with torch.inference_mode():
            output = model.synthesise(x, x_lengths, n_timesteps=n_timesteps, temperature=temperature, spks=None,
                                      length_scale=length_scale)
            audio = voc(output["mel"]).clamp(-1, 1)
            if denoiser is not None:
                audio = denoiser(audio.squeeze(), strength=denoiser_strength)
            audio = audio.float().cpu().squeeze().numpy()
        elapsed = time.time() - t0
        reason = audio_failure(audio)
        audio_out = resample(audio, MATCHA_SR, sr) if reason is None else None
        reason = reason or audio_failure(audio_out)
        if reason is not None:                       # PREREG 4: no file, listed in synth.json, CER 1.0 at scoring
            failures.append({"id": uid, "reason": reason})
            log(f"synth: {uid}: {reason}, no wav written")
            continue
        write_wav(wav_path, audio_out, sr)
        dur = len(audio) / MATCHA_SR
        rows.append({"id": uid, "n_tokens": len(toks), "mel_frames": int(output["mel_lengths"][0]),
                     "duration_s": round(dur, 3), "rtf_acoustic": round(float(output["rtf"]), 5),
                     "rtf_total": round(elapsed / dur, 5) if dur > 0 else None})
        n_done += 1
        if n_done % 50 == 0:
            log(f"synth: {n_done} written, {n_skip} skipped")
    summary = {
        "kind": "synth", "model": "matcha", "ckpt": str(ckpt), "ckpt_sha256": ckpt_sha,
        "ckpt_global_step": global_step, "vocoder": str(vocoder), "vocoder_sha256": voc_sha,
        "variant": variant, "vocab_sha256": T.vocab_sha256(variant), "texts": str(texts),
        "texts_sha256": sha256_file(Path(texts)), "n_items": len(items), "n_written": n_done, "n_skipped": n_skip,
        "failures": failures, "params": params, "matcha": info, "device": str(dev),
        "wall_s": round(time.time() - t_all, 2), "finished_at": utc_now(), "utterances": rows,
    }
    if prev.is_file() and not overwrite:
        old = json.loads(prev.read_text(encoding="utf-8"))
        keep = {r["id"]: r for r in old.get("utterances", [])}
        keep.update({r["id"]: r for r in rows})
        summary["utterances"] = list(keep.values())
        # earlier failures of ids not retried here that still have no wav stay declared
        fail = {f["id"]: f for f in old.get("failures", []) or []
                if isinstance(f, dict) and not (out / f"{f.get('id')}.wav").exists()}
        fail.update({f["id"]: f for f in failures})
        summary["failures"] = sorted(fail.values(), key=lambda f: f["id"])
    write_json(prev, summary)
    log(f"synth: {n_done} written, {n_skip} skipped, {len(summary['failures'])} failed -> {out}")
    return summary
