"""F5 synthesis for RQ3-F5 with fixed durations (D-006) and a fixed reference clip (D-004 output at 16 kHz).

Follows `infer_batch_process._infer_basic` of F5-TTS src/f5_tts/infer/utils_infer.py (MIT License, Copyright (c)
2024 Yushen CHEN; recipes/m6_f5/LICENSE.F5-TTS) at commit e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac, source sha256
13c9f55b3b5a44f0b60ee68ab4d34506829bf7260360bccd960cf0b804a128fd, for ONE generation per sentence:
    reference RMS raised to target_rms 0.1 (and the output scaled back), ref_text by `text.upstream_ref_text`,
    model.sample(cond=ref_audio, text=[ref_text + gen_text], duration=total_frames, steps=32, cfg_strength=2.0,
                 sway_sampling_coef=-1.0), generated = mel[:, ref_audio_len:], vocos.decode, model weights in fp16
    on CUDA with compute capability >= 7 (else fp32), Euler ODE.
Differences:
  1. Text: the F5 strings of `recipes.m6_f5.text` as lists of characters; `convert_char_to_pinyin` is not called
     (it inserts spaces after `·`, research notes #1), so its `custom_trans` (';' -> ',') is not applied either:
     ';' is its own token. Every character must be in the vocab (upstream maps an unknown character to the space
     id silently).
  2. Duration: `text.fixed_total_frames` on the A strings of the reference and the sentence, i.e. upstream's
     default duration of variant A, passed unchanged to BOTH variants; or the frames of a `--durations` file
     (e.g. the A run's `durations.json`). A sentence whose string cannot be built in EITHER variant gets no
     duration, so both variants record the same failure. No chunking (`chunk_text` splits by bytes); a total over
     30 s is not generated and is recorded as a failure. `CFM.sample`'s lower clamp is checked so it can never
     change a duration.
  3. Reference: one fixed train clip (`data/processed/f5/reference.json`, `prepare.REF_RULE`), its 24 kHz wav as
     stored (the pipeline trimmed it to 100 ms margins); upstream's pydub clipping / silence edits are not used.
  4. Seeds: `torch.manual_seed(f(seed, id))` and `sample(seed=...)` per sentence (`common.utterance_seed`).
  5. Output: 24 kHz -> soxr VHQ -> `--sr` (16000) PCM16 (D-004); upstream writes 24 kHz.
  6. Weights: `--weights online` (`model_state_dict`) or `--weights ema`, with NO default (decision D-F5-4;
     upstream inference loads the EMA weights, `load_model(..., use_ema=True)`).
  7. Resumable output directory: synth.json (provenance, parameters, status "running") is written before the
     first wav and rewritten after every wav, so an interrupted run (TERM at the job limit) is resumed only with
     the same checkpoint, vocoder and parameters; wavs without a synth.json are refused.
Empty or non-finite audio is not written and is recorded as a failure (CER 1.0 at evaluation, PREREG section 4).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from recipes.m4_matcha.synth import read_texts, resample, write_wav
from recipes.m6_f5 import text as TX
from recipes.m6_f5.common import (DERIVED_LICENSE, HOP, INFER, REPO_ROOT, SAMPLE_RATE, VARIANTS, VOCOS_DIR, RecipeError,
                                  check_variant, iter_jsonl, log, manifest_path, read_json, sha256_file, utc_now,
                                  utterance_seed, write_json)

DURATION_RULE = "fixed_total_frames(A strings): F5 1.2.0 default duration of variant A, reused for A+·"
WEIGHT_CHOICES = ("online", "ema")


# --------------------------------------------------------------------------------------------- reference

def read_items(texts: Path, ids: Path | None = None) -> list[tuple[str, str]]:
    """`read_texts` (JSONL id/text_norm, TSV or plain lines), optionally restricted to the ids listed in `ids`
    (one per line, `#` comments; e.g. data/manifests/selection_val50_ids.txt). Every listed id must exist."""
    items = read_texts(texts)
    if ids is None:
        return items
    wanted = [ln.strip() for ln in Path(ids).read_text(encoding="utf-8").splitlines()
              if ln.strip() and not ln.lstrip().startswith("#")]
    have = {uid for uid, _ in items}
    missing = [w for w in wanted if w not in have]
    if missing:
        raise RecipeError(f"{len(missing)} ids of {Path(ids).name} are not in {Path(texts).name} (first {missing[:3]})")
    keep = set(wanted)
    return [(uid, t) for uid, t in items if uid in keep]


def load_reference(root: Path = REPO_ROOT, ref_id: str | None = None) -> dict[str, Any]:
    """The fixed reference clip: `reference.json` (or `ref_id`), its record in feruza_train.jsonl, its audio."""
    import numpy as np
    import soundfile as sf

    root = Path(root)
    ref_file = root / "data" / "processed" / "f5" / "reference.json"
    chosen = read_json(ref_file, default=None) or {}
    rid = ref_id or chosen.get("id")
    if not rid:
        raise RecipeError(f"no reference clip: {ref_file} missing (run `run.py prepare`) and no --ref-id")
    rec = next((r for r in iter_jsonl(manifest_path(root, "train")) if str(r.get("id")) == rid), None)
    if rec is None:
        raise RecipeError(f"reference {rid} is not in feruza_train.jsonl (a reference must come from train)")
    wav = root / rec["audio_24k"]
    sha = sha256_file(wav)
    if rid == chosen.get("id") and chosen.get("audio_sha256") not in (None, sha):
        raise RecipeError(f"{wav} sha256 {sha} != reference.json {chosen['audio_sha256']}")
    audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise RecipeError(f"reference {rid}: {sr} Hz, expected {SAMPLE_RATE}")
    audio = np.ascontiguousarray(audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0])
    return {"id": rid, "audio": audio, "samples": int(audio.shape[0]), "audio_sha256": sha,
            "text_norm": str(rec["text_norm"]), "from_reference_json": rid == chosen.get("id")}


def ref_strings(ref: dict[str, Any]) -> dict[str, str]:
    """The reference text of each variant, ending as F5 makes it (`text.upstream_ref_text`)."""
    return {v: TX.upstream_ref_text(s) for v, s in TX.f5_strings(ref["text_norm"]).items()}


# --------------------------------------------------------------------------------------------- durations

def plan_durations(items: list[tuple[str, str]], ref: dict[str, Any], *, speed: float = INFER["speed"]
                   ) -> dict[str, Any]:
    """`durations.json`: one total frame count per sentence from the A strings (no text is stored). Both
    variants' strings are built: a sentence that fails in either one goes to `text_errors` without a duration, so
    A and A+· record the same failure (never a one-sided CER 1.0 in the paired contrast)."""
    ref_a = ref_strings(ref)["A"]
    table: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    for uid, text in items:
        try:
            strings = TX.f5_strings(text)  # raises if either variant cannot be built
            table[uid] = TX.fixed_total_frames(ref["samples"], ref_a, strings["A"], speed=speed)
        except ValueError as e:
            errors[uid] = TX.error_detail(e)
    return {"kind": "f5_durations", "rule": DURATION_RULE, "speed": speed,
            "ref": {"id": ref["id"], "samples": ref["samples"], "audio_sha256": ref["audio_sha256"],
                    "ref_text_bytes_A": len(ref_a.encode("utf-8"))},
            "hop_length": HOP, "sample_rate": SAMPLE_RATE, "items": table, "text_errors": errors,
            "sha256": TX.durations_sha256(table)}


def use_durations(path: Path, planned: dict[str, Any]) -> dict[str, Any]:
    """Durations from a file (e.g. the A run's). With our rule they must equal the planned ones exactly."""
    given = json.loads(Path(path).read_text(encoding="utf-8"))
    if given.get("kind") != "f5_durations":
        raise RecipeError(f"{path} is not an F5 durations file")
    if given.get("ref", {}).get("id") != planned["ref"]["id"] or \
            given.get("ref", {}).get("samples") != planned["ref"]["samples"]:
        raise RecipeError(f"{path} was made with reference {given.get('ref')}, this run uses {planned['ref']}")
    missing = sorted(set(planned["items"]) - set(given.get("items", {})))
    if missing:
        raise RecipeError(f"{path} lacks {len(missing)} ids (first {missing[:3]})")
    one_sided = sorted(set(planned["text_errors"]) & set(given.get("items", {})))
    if one_sided:
        raise RecipeError(f"{path} gives durations to {len(one_sided)} ids whose text fails in a variant (first "
                          f"{one_sided[:3]}); recompute it with `run.py durations`")
    if given.get("rule") == DURATION_RULE:
        diff = [k for k in planned["items"] if given["items"][k]["total_frames"] != planned["items"][k]["total_frames"]]
        if diff:
            raise RecipeError(f"{path}: {len(diff)} durations differ from the A-string rule (first {diff[:3]})")
    return given


# --------------------------------------------------------------------------------------------- model

def load_model(ckpt: Path, vocab: Path, *, weights: str, device, dtype: str = "auto",
               arch: dict[str, Any] | None = None):
    """CFM with the run's vocab and weights, cast like `utils_infer.load_checkpoint`. Returns (model, meta)."""
    from recipes.m6_f5 import compat

    compat.prepare_f5()
    if weights not in WEIGHT_CHOICES:
        raise RecipeError(f"--weights must be one of {WEIGHT_CHOICES}")
    model, _, _ = compat.build_cfm(vocab, arch=arch)
    torch_dtype = compat.inference_dtype(str(device), dtype)
    model = model.to(device=device, dtype=torch_dtype)
    meta = compat.load_weights(model, ckpt, use_ema=weights == "ema", device=str(device))
    model.eval()
    meta["dtype"] = str(torch_dtype).replace("torch.", "")
    return model, meta


def _check_item(uid: str, text: str, variant: str, refs: dict[str, str], dur: dict[str, Any] | None,
                cmap: dict[str, int], max_total_s: float, cond_frames: int) -> tuple[list[str] | None, str | None]:
    if dur is None:
        return None, "text"
    try:
        gen = TX.f5_string(text, variant)
        full = refs[variant] + gen
        TX.check_in_vocab(full, cmap)
    except ValueError as e:
        return None, f"text: {TX.error_detail(e)}"
    total = int(dur["total_frames"])
    if total * HOP / SAMPLE_RATE > max_total_s:
        return None, "too_long"
    if TX.effective_duration(total, len(full), cond_frames) != total:
        return None, "duration_clamped"
    return list(full), None


def synthesize_items(model, vocoder, items: list[tuple[str, str]], ref: dict[str, Any], variant: str,
                     durations: dict[str, Any], out: Path, *, params: dict[str, Any], device, cmap: dict[str, int],
                     overwrite: bool = False,
                     progress: Callable[[list[dict[str, Any]], dict[str, str]], None] | None = None
                     ) -> tuple[list[dict[str, Any]], dict[str, str], int]:
    """Generates every item without a wav (all with `overwrite`). `progress(rows, failures)` is called after each
    generated or failed item (synthesize() rewrites synth.json there)."""
    import numpy as np
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    refs = ref_strings(ref)
    audio = torch.from_numpy(ref["audio"]).float()[None]  # [1, T] at 24 kHz
    rms = float(torch.sqrt(torch.mean(torch.square(audio))))
    target_rms = float(params["target_rms"])
    if target_rms > 0 and rms < target_rms:
        audio = audio * target_rms / rms
    audio = audio.to(device)
    ref_audio_len = ref["samples"] // HOP
    cond_frames = ref["samples"] // HOP + 1  # MelSpec center=True
    rows, failures, n_skip = [], {}, 0
    for uid, text in items:
        wav_path = out / f"{uid}.wav"
        if wav_path.exists() and not overwrite:
            n_skip += 1
            continue
        dur = durations["items"].get(uid)
        chars, err = _check_item(uid, text, variant, refs, dur, cmap, float(params["max_total_s"]), cond_frames)
        if err:
            failures[uid] = err
            if progress is not None:
                progress(rows, failures)
            continue
        seed_u = utterance_seed(int(params["seed"]), uid)
        torch.manual_seed(seed_u)
        t0 = time.time()
        with torch.inference_mode():
            generated, _ = model.sample(cond=audio, text=[chars], duration=int(dur["total_frames"]),
                                        steps=int(params["nfe_step"]), cfg_strength=float(params["cfg_strength"]),
                                        sway_sampling_coef=float(params["sway_sampling_coef"]), seed=seed_u)
            generated = generated.to(torch.float32)
            generated = generated[:, ref_audio_len:, :].permute(0, 2, 1)
            wave = vocoder.decode(generated)
            if target_rms > 0 and rms < target_rms:
                wave = wave * rms / target_rms
            wave = wave.squeeze().float().cpu().numpy()
        elapsed = time.time() - t0
        if wave.size == 0 or not np.isfinite(wave).all():
            failures[uid] = "empty" if wave.size == 0 else "nonfinite"
            if progress is not None:
                progress(rows, failures)
            continue
        write_wav(wav_path, resample(wave, SAMPLE_RATE, int(params["sr_out"])), int(params["sr_out"]))
        dur_s = wave.shape[0] / SAMPLE_RATE
        rows.append({"id": uid, "n_chars": len(chars) - len(refs[variant]), "total_frames": int(dur["total_frames"]),
                     "gen_frames": int(generated.shape[-1]), "duration_s": round(dur_s, 3), "seed": seed_u,
                     "rtf": round(elapsed / dur_s, 5) if dur_s > 0 else None})
        if progress is not None:
            progress(rows, failures)
    return rows, failures, n_skip


def synthesize(*, ckpt: Path, texts: Path, out: Path, weights: str, root: Path = REPO_ROOT,
               variant: str | None = None, vocab: Path | None = None, vocoder_dir: Path = VOCOS_DIR,
               ref_id: str | None = None, nfe_step: int = INFER["nfe_step"],
               cfg_strength: float = INFER["cfg_strength"],
               sway_sampling_coef: float = INFER["sway_sampling_coef"], speed: float = INFER["speed"],
               target_rms: float = INFER["target_rms"], max_total_s: float = INFER["max_total_s"],
               dtype: str = "auto", seed: int = 1234, sr: int = 16000, durations_file: Path | None = None,
               device: str | None = None, overwrite: bool = False, arch: dict[str, Any] | None = None,
               ids: Path | None = None) -> dict[str, Any]:
    """Synthesis of `texts` (optionally only `ids`) into <out>/<id>.wav + synth.json + durations.json.
    `weights` ("online" / "ema") has no default: it is decision D-F5-4 (module docstring, item 6)."""
    import torch

    from recipes.m6_f5 import compat

    info = compat.prepare_f5()
    if weights not in WEIGHT_CHOICES:
        raise RecipeError(f"--weights must be one of {WEIGHT_CHOICES} (D-F5-4), got {weights!r}")
    if nfe_step <= 0 or speed <= 0 or max_total_s <= 0 or target_rms < 0:
        raise RecipeError("invalid synthesis parameters")
    ckpt, out = Path(ckpt), Path(out)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vocab = Path(vocab) if vocab else Path(root) / "data" / "processed" / "f5" / "vocab.txt"
    model, meta = load_model(ckpt, vocab, weights=weights, device=dev, dtype=dtype, arch=arch)
    run_meta = meta.get("uztts") or {}
    if variant and run_meta.get("variant") and variant != run_meta["variant"]:
        raise RecipeError(f"--variant {variant} but the checkpoint was trained on {run_meta['variant']}")
    variant = check_variant(variant or run_meta.get("variant") or "")
    vocab_sha = sha256_file(vocab)
    if run_meta.get("vocab_sha256") not in (None, vocab_sha):
        raise RecipeError(f"{vocab} sha256 {vocab_sha} != the run's vocab {run_meta['vocab_sha256']}")
    cmap = TX.char_map(TX.read_vocab(vocab))
    vocoder = compat.load_vocos(vocoder_dir, device=str(dev))
    items = read_items(texts, ids)
    ref = load_reference(root, ref_id)
    planned = plan_durations(items, ref, speed=speed)
    durations = use_durations(durations_file, planned) if durations_file else planned
    params = {"variant": variant, "weights": weights, "nfe_step": nfe_step, "cfg_strength": cfg_strength,
              "sway_sampling_coef": sway_sampling_coef, "speed": speed, "target_rms": target_rms,
              "ode_method": INFER["ode_method"], "max_total_s": max_total_s, "dtype": meta["dtype"], "seed": seed,
              "seed_rule": "torch.manual_seed(int(sha256(f'{seed}:{id}')[:8], 16) & 0x7FFFFFFF) per utterance",
              "duration_rule": durations.get("rule"), "durations_sha256": durations.get("sha256"),
              "ref_id": ref["id"], "ref_audio_sha256": ref["audio_sha256"],
              "text_rule": "recipes.m6_f5.text F5 strings as character lists (convert_char_to_pinyin bypassed)",
              "ref_text_rule": "text.upstream_ref_text", "sr_out": sr,
              "resampler": "soxr VHQ" if sr != SAMPLE_RATE else None, "subtype": "PCM_16"}
    ckpt_sha = sha256_file(ckpt)
    voc_sha = {n: sha256_file(Path(vocoder_dir) / n) for n in ("config.yaml", "pytorch_model.bin")}
    prev = out / "synth.json"
    old_rows: dict[str, dict[str, Any]] = {}
    if overwrite:  # every item is generated again; a stale wav must not survive an interrupted overwrite
        for uid, _ in items:
            (out / f"{uid}.wav").unlink(missing_ok=True)
    elif prev.is_file():
        old = json.loads(prev.read_text(encoding="utf-8"))
        if (old.get("ckpt_sha256"), old.get("vocoder_sha256"), old.get("params")) != (ckpt_sha, voc_sha, params):
            raise RecipeError(f"{out} holds audio from another checkpoint, vocoder or parameter set; use a new "
                              "--out or --overwrite")
        old_rows = {r["id"]: r for r in old.get("utterances", [])}
    elif out.is_dir() and any(out.glob("*.wav")):
        raise RecipeError(f"{out} holds wavs but no synth.json, so their checkpoint and parameters are unknown; use a "
                          "new --out or --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    for tmp in out.glob("*.tmp[0-9]*.wav"):  # a partial write_wav temp file of an interrupted run, never a result
        tmp.unlink(missing_ok=True)
    write_json(out / "durations.json", durations)
    order = {uid: i for i, (uid, _) in enumerate(items)}
    base = {
        "kind": "synth", "model": "f5tts_v1_base", "ckpt": str(ckpt), "ckpt_sha256": ckpt_sha,
        "ckpt_update": meta.get("update"), "run": run_meta, "vocab": str(vocab), "vocab_sha256": vocab_sha,
        "vocoder": str(vocoder_dir), "vocoder_sha256": voc_sha, "texts": str(texts),
        "texts_sha256": sha256_file(Path(texts)), "ids_file": str(ids) if ids else None,
        "ids_sha256": sha256_file(Path(ids)) if ids else None, "n_items": len(items), "params": params,
        "license": DERIVED_LICENSE, "f5": info, "device": str(dev), "started_at": utc_now(),
    }

    def utterances(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        merged = {**old_rows, **{r["id"]: r for r in rows}}
        return sorted(merged.values(), key=lambda r: order.get(r["id"], len(order)))

    def progress(rows: list[dict[str, Any]], failures: dict[str, str]) -> None:
        write_json(prev, {**base, "status": "running", "n_written": len(rows), "n_failed": len(failures),
                          "failures": failures, "utterances": utterances(rows)})

    progress([], {})  # provenance on disk before the first wav
    t_all = time.time()
    rows, failures, n_skip = synthesize_items(model, vocoder, items, ref, variant, durations, out, params=params,
                                              device=dev, cmap=cmap, overwrite=overwrite, progress=progress)
    final = utterances(rows)
    have = {r["id"] for r in final}
    for uid, _ in items:  # a wav written just before a TERM, before synth.json was rewritten
        if uid not in have and (out / f"{uid}.wav").is_file():
            import soundfile as sf

            inf = sf.info(str(out / f"{uid}.wav"))
            final.append({"id": uid, "duration_s": round(inf.frames / inf.samplerate, 3), "rebuilt_from_wav": True})
    final.sort(key=lambda r: order.get(r["id"], len(order)))
    summary = {**base, "status": "completed", "n_written": len(rows), "n_skipped_existing": n_skip,
               "n_failed": len(failures), "failures": failures, "n_utterances": len(final),
               "wall_s": round(time.time() - t_all, 2), "finished_at": utc_now(), "utterances": final}
    write_json(prev, summary)
    log(f"synth {variant}: {len(rows)} written, {n_skip} existing, {len(failures)} failed -> {out}")
    return summary


def synth_probe(model, vocoder_dir: Path, items: list[tuple[str, str]], variant: str, out: Path, *,
                root: Path = REPO_ROOT, device=None) -> dict[str, Any]:
    """Smoke check of the inference path with the in-memory model (online weights, upstream dtype)."""
    import copy

    import torch

    from recipes.m6_f5 import compat

    dev = device or torch.device("cpu")
    m = copy.deepcopy(model).to(dtype=compat.inference_dtype(str(dev))).eval()
    vocoder = compat.load_vocos(vocoder_dir, device=str(dev))
    ref = load_reference(root)
    vocab = Path(root) / "data" / "processed" / "f5" / "vocab.txt"
    params = {**INFER, "seed": 1234, "sr_out": 16000, "weights": "online (the in-memory smoke model)"}
    t0 = time.time()
    rows, failures, _ = synthesize_items(m, vocoder, items, ref, variant, plan_durations(items, ref), out,
                                         params=params, device=dev, cmap=TX.char_map(TX.read_vocab(vocab)),
                                         overwrite=True)
    del m
    return {"n_written": len(rows), "failures": failures, "wall_s": round(time.time() - t0, 2),
            "rtf": [r["rtf"] for r in rows], "out": str(out)}


__all__ = ["VARIANTS", "read_items", "load_reference", "plan_durations", "use_durations", "load_model", "synthesize",
           "synthesize_items", "synth_probe"]
