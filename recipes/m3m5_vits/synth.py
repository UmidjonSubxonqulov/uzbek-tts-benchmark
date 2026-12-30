"""Synthesis of the RQ2 models: checkpoint + texts (id, text_norm) -> <out>/<id>.wav, 16 kHz PCM16 (D-004).

- Model: a training checkpoint folder (`checkpoints/checkpoint-<step>`), converted in memory to a transformers
  `VitsModel` (models.inference_model), or any `VitsModel.from_pretrained` folder: an `export`, an init folder, or
  the zero-shot MMS model `models/mms_tts_uzb_cyrillic/hf`. `--run <run dir>` synthesises every checkpoint on the
  run's `--ckpt-every` grid (not the stop checkpoints between grid steps) into `<out>/step<NNNNNNNN>/` with a
  done.json: with `--out <run>/selection` that is the layout eval/select.py scores (checkpoint selection on val50,
  PREREG section 4).
- Text: `text.mms_text(text_norm)` and its ids, exactly as in training. A text with characters outside the MMS vocab
  stops the command (`--oov error`, default) or is read without them (`--oov drop`, recorded per utterance).
- Inference settings are fixed and recorded in synth.json: noise_scale 0.667, noise_scale_duration 0.8,
  speaking_rate 1.0 (the MMS config = original VITS inference defaults). Batch size 1; before each utterance
  `torch.manual_seed(utterance_seed(seed, id))`, the same rule as the Matcha recipe (PREREG 4: the noise seed is a
  function of the sentence id), so every file is reproducible on its own.
- The waveform is already 16 kHz (no resampling); it is clipped to [-1, 1] and written as PCM16. A non-finite or
  empty output writes no file and is listed under `failures` (PREREG 4 scores it as CER 1.0).
- Existing wavs are skipped (an interrupted run resumes); a directory made with another model or settings is refused
  unless `--overwrite`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from recipes.m3m5_vits import checkpoints as CK
from recipes.m3m5_vits import text as TX
from recipes.m4_matcha.common import RecipeError, log, sha256_file, utc_now, write_json

SAMPLE_RATE = 16000
DEFAULTS = {"noise_scale": 0.667, "noise_scale_duration": 0.8, "speaking_rate": 1.0}


def read_texts(path: Path, ids_file: Path | None = None) -> list[tuple[str, str]]:
    """Matcha's reader (JSONL id/text_norm, TSV, plain lines), optionally restricted to the ids in `ids_file` (one id
    per line, e.g. data/manifests/selection_val50_ids.txt); every listed id must exist."""
    from recipes.m4_matcha.synth import read_texts as matcha_read_texts

    items = matcha_read_texts(Path(path))
    if ids_file is None:
        return items
    want = [line.strip() for line in Path(ids_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    have = dict(items)
    missing = [i for i in want if i not in have]
    if missing:
        raise RecipeError(f"{ids_file}: {len(missing)} ids not in {path} (first {missing[:3]})")
    return [(i, have[i]) for i in want]


def utterance_seed(seed: int, uid: str) -> int:
    from recipes.m4_matcha.synth import utterance_seed as matcha_seed

    return matcha_seed(seed, uid)


def write_wav(path: Path, audio, sr: int = SAMPLE_RATE) -> None:
    import numpy as np
    import soundfile as sf

    path = Path(path)
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.wav")
    sf.write(str(tmp), np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
    os.replace(tmp, path)


def text_ids(text_norm: str, oov: str) -> tuple[list[int], dict[str, Any]]:
    res = TX.check(text_norm)
    if res.bad_chars:
        if oov != "drop":
            raise RecipeError(f"characters outside the MMS vocab: {res.bad_chars} (use --oov drop to read the text "
                              "without them)")
        kept = "".join(c for c in res.text if c in TX.ALLOWED)
        kept = " ".join(kept.split())
        return TX.encode(kept), {"oov_dropped": res.bad_chars}
    if not res.text:
        raise RecipeError("empty text after the MMS text rule")
    return res.ids, {}


def synthesize(*, ckpt: Path, texts: Path, out: Path, ids_file: Path | None = None, seed: int = 1234,
               noise_scale: float = DEFAULTS["noise_scale"],
               noise_scale_duration: float = DEFAULTS["noise_scale_duration"],
               speaking_rate: float = DEFAULTS["speaking_rate"], device: str | None = None, oov: str = "error",
               overwrite: bool = False, model=None, model_info: dict[str, Any] | None = None) -> dict[str, Any]:
    import numpy as np
    import torch

    from recipes.m3m5_vits import models as M

    M.quiet_transformers()
    if noise_scale < 0 or noise_scale_duration < 0 or speaking_rate <= 0:
        raise RecipeError("invalid synthesis parameters")
    items = read_texts(texts, ids_file)
    # check every text first: a bad text must not stop the run half-way
    prepared = []
    for uid, text in items:
        try:
            ids, note = text_ids(text, oov)
        except RecipeError as e:
            raise RecipeError(f"utterance {uid}: {e}") from e
        prepared.append((uid, ids, note))
    if model is None:
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model, model_info = M.inference_model(Path(ckpt), str(dev))
    else:
        dev = next(model.parameters()).device
    model.noise_scale, model.noise_scale_duration, model.speaking_rate = noise_scale, noise_scale_duration, \
        speaking_rate
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    params = {**{"noise_scale": noise_scale, "noise_scale_duration": noise_scale_duration,
                 "speaking_rate": speaking_rate}, "seed": seed, "batch_size": 1,
              "seed_rule": "torch.manual_seed(int(sha256(f'{seed}:{id}')[:8], 16) & 0x7FFFFFFF) per utterance",
              "sr": SAMPLE_RATE, "subtype": "PCM_16", "oov": oov, "text_rule": TX.TEXT_RULE}
    prev = out / "synth.json"
    if prev.is_file() and not overwrite:
        old = json.loads(prev.read_text(encoding="utf-8"))
        if (old.get("weights_sha256"), old.get("params")) != (model_info.get("weights_sha256"), params):
            raise RecipeError(f"{out} holds audio from another model or parameter set; use a new --out or --overwrite")
    rows, failures, n_done, n_skip, t_all = [], [], 0, 0, time.time()
    for uid, ids, note in prepared:
        wav_path = out / f"{uid}.wav"
        if wav_path.exists() and not overwrite:
            n_skip += 1
            continue
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        torch.manual_seed(utterance_seed(seed, uid))
        t0 = time.time()
        with torch.inference_mode():
            wav = model(input_ids=x, attention_mask=torch.ones_like(x)).waveform[0]
        audio = wav.float().cpu().numpy()
        elapsed = time.time() - t0
        if audio.size == 0 or not np.isfinite(audio).all():
            failures.append({"id": uid, "reason": "empty" if audio.size == 0 else "non-finite output", **note})
            continue
        write_wav(wav_path, audio)
        dur = len(audio) / SAMPLE_RATE
        rows.append({"id": uid, "n_ids": len(ids), "duration_s": round(dur, 3),
                     "rtf": round(elapsed / dur, 5) if dur > 0 else None, **note})
        n_done += 1
        if n_done % 50 == 0:
            log(f"synth: {n_done} written, {n_skip} skipped")
    summary = {**(model_info or {}), "kind": "synth", "model": "vits", "ckpt": str(ckpt), "texts": str(texts),
               "texts_sha256": sha256_file(Path(texts)), "ids_file": str(ids_file) if ids_file else None,
               "ids_sha256": sha256_file(Path(ids_file)) if ids_file else None, "n_items": len(items),
               "n_written": n_done, "n_skipped": n_skip, "failures": failures, "params": params, "device": str(dev),
               "wall_s": round(time.time() - t_all, 2), "finished_at": utc_now(), "utterances": rows}
    if prev.is_file() and not overwrite:
        old = json.loads(prev.read_text(encoding="utf-8"))
        keep = {r["id"]: r for r in old.get("utterances", [])}
        keep.update({r["id"]: r for r in rows})
        summary["utterances"] = list(keep.values())
    write_json(prev, summary)
    log(f"synth: {n_done} written, {n_skip} skipped, {len(failures)} failed -> {out}")
    return summary


def step_dir(out_root: Path, step: int) -> Path:
    """`<out_root>/step<NNNNNNNN>`: the layout of eval/select.py (`<run>/selection/step<NNNNNNNN>/`)."""
    return Path(out_root) / f"step{int(step):08d}"


def _rel(path: Path) -> str:
    from recipes.m4_matcha.common import REPO_ROOT

    p = Path(path).resolve()
    return p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else str(p)


def synthesize_run(*, run_dir: Path, texts: Path, out_root: Path, steps: list[int] | None = None,
                   **kw: Any) -> dict[str, Any]:
    """Every synthesizable checkpoint of a run (or `steps`) -> <out_root>/step<NNNNNNNN>/<id>.wav + done.json.

    The checkpoints are those on the run's `--ckpt-every` grid (`checkpoints.synthesizable`: the PREREG 4
    candidate set, the same set eval/select.py's `vits` layout reads); a stop checkpoint between two grid steps is
    a resume point only and is never synthesised here. With `--out <run>/selection` this is the folder layout
    eval/select.py scores (its `score` / `pick` stages read `step<N>/<id>.wav` and `done.json`). A step whose
    done.json matches (same weights sha256, texts, ids and settings, every wav present) is skipped without loading
    the model."""
    from recipes.m3m5_vits import models as M
    from recipes.m4_matcha.common import read_json

    run_dir = Path(run_dir)
    ckpts = CK.synthesizable(run_dir / "checkpoints")
    if steps:
        ckpts = [(s, p) for s, p in ckpts if s in set(steps)]
    if not ckpts:
        raise RecipeError(f"{run_dir}/checkpoints has no complete checkpoint on the --ckpt-every grid"
                          + (f" at {steps}" if steps else ""))
    rj = read_json(run_dir / "run.json", default={}) or {}
    run_state = {"status": rj.get("status"), "max_steps": rj.get("max_steps"), "steps": rj.get("steps")}
    ids_file = kw.get("ids_file")
    ids = [u for u, _ in read_texts(texts, ids_file)]
    texts_sha = sha256_file(Path(texts))
    ids_sha = sha256_file(Path(ids_file)) if ids_file else None
    written, skipped = {}, []
    for step, path in ckpts:
        dest = step_dir(out_root, step)
        weights_sha = sha256_file(path / "model.safetensors")
        old = read_json(dest / "done.json", default=None) or {}
        if (old.get("ckpt_sha256"), old.get("texts_sha256"), old.get("ids_sha256")) == (weights_sha, texts_sha,
                                                                                         ids_sha) \
                and all((dest / f"{i}.wav").is_file() for i in ids):
            skipped.append(step)
            continue
        model, info = M.inference_model(path, kw.get("device") or ("cuda" if _cuda() else "cpu"))
        summary = synthesize(ckpt=path, texts=texts, out=dest, model=model, model_info=info, **kw)
        del model
        missing = [i for i in ids if not (dest / f"{i}.wav").is_file()]
        write_json(dest / "done.json", {
            "step": step, "ckpt": _rel(path), "ckpt_sha256": weights_sha, "ckpt_global_step": info.get("global_step"),
            "texts": _rel(Path(texts)), "texts_sha256": texts_sha, "ids_sha256": ids_sha,
            "n_wavs": len(ids) - len(missing), "missing_ids": missing, "failures": summary["failures"],
            "params": summary["params"],
            "model": "vits", "run_state": run_state, "finished_at": utc_now()})
        written[step] = summary["n_written"]
    log(f"synth --run: {len(written)} checkpoints synthesised, {len(skipped)} already done -> {out_root}")
    return {"run_dir": str(run_dir), "steps": sorted([*written, *skipped]), "written": written, "skipped": skipped}


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()
