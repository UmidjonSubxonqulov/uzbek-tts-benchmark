"""OmniVoice (k2-fsa/OmniVoice @ 3fc979d1, omnivoice 0.2.1) synthesis for Track C: texts -> <out>/<id>.wav, 16 kHz
PCM16, + synth.json in the format eval.score reads.

The calls are those of the package's own API and CLI (omnivoice 0.2.1, Apache-2.0; `omnivoice/models/omnivoice.py`
sha256 631050ba94775b9c8a72ec3b2d84777c38317e2e502b1998d3128fedf88846ff, `cli/infer.py`): no upstream code is
copied or patched.
    model = OmniVoice.from_pretrained(<local dir>, device_map=device, dtype=torch.float16)
    audio = model.generate(text=text_norm, language="uz", generation_config=OmniVoiceGenerationConfig(**GEN),
                           instruct="female")[0]                        # design mode (P0)
    prompt = model.create_voice_clone_prompt((ref_wave[None], 24000), ref_text=..., preprocess_prompt=True)
    audio = model.generate(..., voice_clone_prompt=prompt)[0]          # clone mode (P1), prompt built once
Settings: `pins.OMNIVOICE_GEN` (the 0.2.1 OmniVoiceGenerationConfig defaults = CLI defaults) and
`pins.OMNIVOICE_CALL` (speed / duration left to the model, normalize_text False, fp16, batch 1). Only the seeds are
ours: before every utterance `random` / numpy / torch are seeded with `common.utterance_seed(seed, id)`.

Offline and contained: the model folder must hold `audio_tokenizer/` (else upstream would fetch
eustlb/higgs-audio-v2-tokenizer) and match `models/trackc/omnivoice/download.json` and the pins (sizes always; the
two safetensors are re-hashed once per process, every file with verify="all"); HF_HUB_OFFLINE and
TRANSFORMERS_OFFLINE are set to 1 before loading; clone mode always passes the reference transcript (without it
upstream would download and run whisper-large-v3-turbo), and a run whose model ever loaded that ASR pipeline is
aborted. The omnivoice logger stays at WARNING: its DEBUG lines print the input text.

Exception policy: a CUDA / device error (out of memory, driver) is not a TTS failure: the run stops with status
"aborted" (exit 1) and a rerun resumes. Any other exception of one utterance is a failure labelled
`error_<type>` (no message is kept). Empty or non-finite audio is a failure ("empty" / "non-finite output") and writes
no file. MAX_CONSECUTIVE_FAILURES in a row, or more than max(MIN_FAIL_ABS, MAX_FAIL_FRAC x items) failures, abort
the run (a broken setup, not a system property; the limit is recorded). SIGTERM closes synth.json with status
"stopped" (exit 143).
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import REPO_ROOT, RecipeError, log, read_json, sha256_file, write_json
from recipes.trackc import common as C
from recipes.trackc import pins

MAX_CONSECUTIVE_FAILURES = 10
MAX_FAIL_FRAC = 0.05
MIN_FAIL_ABS = 10
TEXT_RULE = ("text_norm verbatim (lowercase Latin, ASCII apostrophe, punctuation incl. the em dash and hyphens kept; "
             "no transliteration, case restoration or per-model edit); language='uz'; normalize_text=False")
EST_RULE = ("est_s = model._estimate_target_tokens(text, ref_text, ref_tokens) / 25 Hz (upstream's own estimate; "
            "chunked generation when est_s > audio_chunk_threshold), else n_chars / 14")
_HASHED: dict[tuple[str, int, int], str] = {}


class Aborted(RecipeError):
    """The run stops (status "aborted", exit 1); `label` says why, never with text."""

    def __init__(self, label: str):
        super().__init__(label)
        self.label = label


def _api():
    """(OmniVoice, OmniVoiceGenerationConfig) of the installed omnivoice package. Imported lazily: omnivoice is
    never imported on the laptop (the tests replace this function with fakes)."""
    from omnivoice import OmniVoice, OmniVoiceGenerationConfig

    return OmniVoice, OmniVoiceGenerationConfig


def quiet_upstream() -> None:
    logging.getLogger("omnivoice").setLevel(logging.WARNING)


# --------------------------------------------------------------------------------------------- model

def check_model_dir(model_dir: Path, *, files: dict[str, tuple[int, str]] | None = None,
                    download_json: Path | None = None, verify: str = "big") -> dict[str, str]:
    """{file: sha256} of a verified OmniVoice folder (module docstring); RecipeError otherwise.
    verify: "size" (sizes only), "big" (also re-hash the two safetensors, once per process) or "all"."""
    if verify not in ("size", "big", "all"):
        raise RecipeError(f"verify must be size, big or all, got {verify!r}")
    files = pins.OMNIVOICE_FILES if files is None else files
    model_dir = Path(model_dir)
    if not (model_dir / "audio_tokenizer").is_dir():
        raise RecipeError(f"{model_dir}/audio_tokenizer/ is missing (OmniVoice would fetch a tokenizer from the hub); "
                          "run `python -m recipes.trackc.run download --model omnivoice` on the login node")
    dl_path = Path(download_json) if download_json else model_dir.parent / "download.json"
    dl = read_json(dl_path, default=None)
    if not dl:
        raise RecipeError(f"{dl_path} is missing: run `python -m recipes.trackc.run download --model omnivoice`")
    if (dl.get("repo"), dl.get("revision")) != (pins.OMNIVOICE_REPO, pins.OMNIVOICE_REVISION):
        raise RecipeError(f"{dl_path} records {dl.get('repo')}@{str(dl.get('revision'))[:8]}, pinned "
                          f"{pins.OMNIVOICE_REPO}@{pins.OMNIVOICE_REVISION[:8]}")
    recorded = dl.get("files") or {}
    out: dict[str, str] = {}
    for name, (size, sha) in files.items():
        got = recorded.get(name) or {}
        if got.get("size") != size or got.get("sha256") != sha:
            raise RecipeError(f"{dl_path}: {name} is not recorded with the pinned size / sha256")
        p = model_dir / name
        if not p.is_file() or p.stat().st_size != size:
            raise RecipeError(f"{p}: missing or not {size} bytes")
        if verify == "all" or (verify == "big" and name in pins.OMNIVOICE_BIG):
            st = p.stat()
            key = (str(p.resolve()), int(st.st_size), int(st.st_mtime_ns))
            digest = _HASHED.get(key) or sha256_file(p)
            if digest != sha:
                raise RecipeError(f"{p}: sha256 {digest[:12]} != pinned {sha[:12]}")
            _HASHED[key] = digest
        out[name] = sha
    return out


def model_info(model: Any) -> dict[str, Any]:
    """Parameter counts (OmniVoice main model = Qwen3 backbone + audio embeddings / heads; the Higgs audio tokenizer
    separately), attention implementation, sampling rate and audio frame rate."""
    def params(m: Any) -> list[Any]:
        return list(m.parameters()) if m is not None and hasattr(m, "parameters") else []

    tok = getattr(model, "audio_tokenizer", None)
    tok_params = params(tok)
    tok_ids = {id(p) for p in tok_params}
    main = sum(int(p.numel()) for p in params(model) if id(p) not in tok_ids)
    llm_cfg = getattr(getattr(model, "llm", None), "config", None)
    frame_rate = getattr(getattr(tok, "config", None), "frame_rate", None)
    return {"params_llm": main, "params_audio_tokenizer": sum(int(p.numel()) for p in tok_params),
            "attn_implementation": getattr(llm_cfg, "_attn_implementation", None),
            "sampling_rate": int(getattr(model, "sampling_rate", 0) or 0),
            "frame_rate": int(frame_rate) if frame_rate else None}


def load(model_dir: Path, device: str = "cuda", *, dtype: str = pins.OMNIVOICE_CALL["dtype"], verify: str = "big",
         files: dict[str, tuple[int, str]] | None = None, download_json: Path | None = None) -> tuple[Any, dict]:
    """(model, info) from a verified local folder; nothing is fetched from the network."""
    model_files = check_model_dir(model_dir, files=files, download_json=download_json, verify=verify)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    quiet_upstream()
    import torch

    OmniVoice, _ = _api()
    t0 = time.time()
    model = OmniVoice.from_pretrained(str(model_dir), device_map=device, dtype=getattr(torch, dtype))
    info = model_info(model)
    info.update({"load_s": round(time.time() - t0, 2), "model_files_sha256": model_files, "dtype": dtype,
                 "device": str(device)})
    if info["sampling_rate"] != pins.OMNIVOICE_SR:
        raise RecipeError(f"OmniVoice sampling rate {info['sampling_rate']} != {pins.OMNIVOICE_SR}")
    if getattr(model, "_asr_pipe", None) is not None:
        raise RecipeError("the OmniVoice ASR pipeline was loaded at load time")
    return model, info


def build_voice(model: Any, sysdef: dict[str, Any], root: Path = REPO_ROOT) -> tuple[dict[str, Any], dict | None]:
    """(generate() keyword arguments of the voice, reference provenance or None). Clone mode builds its prompt once,
    always with the transcript; a missing transcript is an error before any model call."""
    mode = sysdef.get("mode")
    if mode == "design":
        if not sysdef.get("instruct"):
            raise RecipeError("design mode needs an instruct")
        return {"instruct": sysdef["instruct"]}, None
    if mode == "clone":
        ref = C.load_f5_reference(root)
        if not ref.get("text"):
            raise RecipeError("clone mode needs the reference transcript (upstream would run an ASR model)")
        import torch

        prompt = model.create_voice_clone_prompt((torch.from_numpy(ref["audio"])[None], pins.OMNIVOICE_SR),
                                                 ref_text=ref["text"],
                                                 preprocess_prompt=bool(pins.OMNIVOICE_GEN["preprocess_prompt"]))
        return {"voice_clone_prompt": prompt}, C.provenance(ref)
    raise RecipeError(f"unknown OmniVoice mode {mode!r}")


def gen_config() -> Any:
    _, GenConfig = _api()
    return GenConfig(**pins.OMNIVOICE_GEN)


def estimate(model: Any, text: str, voice: dict[str, Any]) -> tuple[float, bool]:
    """(estimated seconds, whether upstream will use its chunked long-form path); see EST_RULE."""
    est_s = len(text) / 14.0
    fn = getattr(model, "_estimate_target_tokens", None)
    if fn is not None:
        prompt = voice.get("voice_clone_prompt")
        try:
            n_ref = prompt.ref_audio_tokens.size(-1) if prompt is not None else None
            est_s = int(fn(text, getattr(prompt, "ref_text", None), n_ref)) / float(pins.OMNIVOICE_FRAME_RATE)
        except Exception:  # noqa: BLE001 - a bookkeeping estimate only
            pass
    return round(est_s, 3), est_s > float(pins.OMNIVOICE_GEN["audio_chunk_threshold"])


def generate_one(model: Any, text: str, voice: dict[str, Any], config: Any) -> Any:
    """One utterance as a 1-D float32 array at 24 kHz (text passed verbatim)."""
    import numpy as np
    import torch

    with torch.inference_mode():
        out = model.generate(text=text, language=pins.OMNIVOICE_CALL["language"], generation_config=config, **voice)
    wave = out[0]
    if hasattr(wave, "detach"):
        wave = wave.detach().float().cpu().numpy()
    a = np.squeeze(np.asarray(wave, dtype=np.float32))
    if a.ndim > 1:
        raise ValueError("unexpected output shape")
    return a.reshape(-1)


def synth_params(sysdef: dict[str, Any], seed: int, ref: dict[str, Any] | None) -> dict[str, Any]:
    if sysdef.get("language") != pins.OMNIVOICE_CALL["language"]:
        raise RecipeError("system language differs from pins.OMNIVOICE_CALL")
    return {"mode": sysdef["mode"], "instruct": sysdef.get("instruct"), "language": sysdef["language"],
            "gen": dict(pins.OMNIVOICE_GEN), "speed": pins.OMNIVOICE_CALL["speed"],
            "duration": pins.OMNIVOICE_CALL["duration"], "normalize_text": pins.OMNIVOICE_CALL["normalize_text"],
            "dtype": pins.OMNIVOICE_CALL["dtype"], "batch_size": pins.OMNIVOICE_CALL["batch_size"], "seed": int(seed),
            "seed_rule": C.SEED_RULE, "text_rule": TEXT_RULE, "ref": ref, "sr_model": pins.OMNIVOICE_SR,
            "sr_out": C.SR_OUT, "resampler": "soxr VHQ", "clip": "np.clip(-1, 1) after resampling",
            "subtype": C.SUBTYPE, "est_rule": EST_RULE}


def _code() -> dict[str, Any]:
    from importlib import metadata

    try:
        installed = metadata.version("omnivoice")
    except metadata.PackageNotFoundError:
        installed = None
    return {"omnivoice": installed, "omnivoice_pin": pins.OMNIVOICE_CODE["version"],
            "wheel_sha256": pins.OMNIVOICE_CODE["wheel_sha256"],
            "git_tag_commit": pins.OMNIVOICE_CODE["git_tag_commit"], "adapter_sha256": C.adapter_sha256()}


def _install_term() -> Any:
    if threading.current_thread() is not threading.main_thread():
        return None

    def handler(signum, frame):  # noqa: ARG001
        raise C.Terminated()

    try:
        return signal.signal(signal.SIGTERM, handler)
    except (ValueError, OSError):  # pragma: no cover
        return None


def _restore_term(old: Any) -> None:
    if old is not None:
        try:
            signal.signal(signal.SIGTERM, old)
        except (ValueError, OSError):  # pragma: no cover
            pass


def _check_system(system: str) -> dict[str, Any]:
    try:
        sysdef = pins.system(system)
    except ValueError as e:
        raise RecipeError(str(e)) from None
    if sysdef["model"] != "omnivoice":
        raise RecipeError(f"{system} is not an OmniVoice system; it runs with {sysdef.get('recipe')} in {sysdef['env']}")
    return sysdef


def synthesize(system: str, texts: Path, out: Path, *, ids: Path | None = None, device: str = "cuda",
               seed: int = 1234, overwrite: bool = False, root: Path = REPO_ROOT, model: Any = None,
               info: dict[str, Any] | None = None, verify: str = "big", max_fail_frac: float = MAX_FAIL_FRAC,
               min_fail_abs: int = MIN_FAIL_ABS, max_consecutive: int = MAX_CONSECUTIVE_FAILURES,
               flush_every: int = C.FLUSH_EVERY) -> dict[str, Any]:
    """Synthesise every item without a wav (module docstring); returns the final synth.json record."""
    sysdef = _check_system(system)
    root, texts, out = Path(root), Path(texts), Path(out)
    items = C.read_items(texts, ids)
    if not items:
        raise RecipeError(f"{texts.name}: no items")
    empty = [uid for uid, t in items if not t.strip()]
    if empty:
        raise RecipeError(f"{len(empty)} empty texts (first {empty[0]})")
    if model is None:
        model, info = load(root / pins.OMNIVOICE_DIR, device, verify=verify)
    info = dict(info or {})
    quiet_upstream()
    import torch

    config = gen_config()
    C.seed_all(seed)
    voice, ref_prov = build_voice(model, sysdef, root)
    params = synth_params(sysdef, seed, ref_prov)
    base = {"kind": "synth", "system": system, "model": "omnivoice", "model_repo": pins.OMNIVOICE_REPO,
            "model_revision": pins.OMNIVOICE_REVISION, "model_dir": pins.OMNIVOICE_DIR.as_posix(),
            "model_files_sha256": info.get("model_files_sha256"),
            "model_info": {k: v for k, v in info.items() if k != "model_files_sha256"}, "code": _code(),
            "env": C.env_info(root / pins.ENV_OMNIVOICE / "requirements.lock"), "licence": sysdef["licence"],
            "texts": C.rel(texts, root), "texts_sha256": sha256_file(texts),
            "ids_file": C.rel(Path(ids), root) if ids else None,
            "ids_sha256": sha256_file(Path(ids)) if ids else None, "params": params,
            "limits": {"max_consecutive_failures": max_consecutive, "max_fail_frac": max_fail_frac,
                       "min_fail_abs": min_fail_abs}}
    sd = C.SynthDir(out, base=base, order=[u for u, _ in items], overwrite=overwrite, flush_every=flush_every).open()
    cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    fail_limit = max(int(min_fail_abs), int(max_fail_frac * len(items)))
    t_all = time.time()
    gen_s = audio_s = 0.0
    consecutive = 0
    status, abort = "done", None
    unexpected: BaseException | None = None
    old_term = _install_term()
    try:
        if getattr(model, "_asr_pipe", None) is not None:
            raise Aborted("asr_pipe_loaded")
        for uid, text in items:
            if sd.wav(uid).is_file():
                sd.skip(uid)
                continue
            sd.start(uid)
            est_s, est_long = estimate(model, text, voice)
            C.seed_all(C.utterance_seed(seed, uid))               # right before generate: nothing else draws
            t0 = time.perf_counter()
            wave = None
            try:
                wave = generate_one(model, text, voice, config)
                reason = C.failure_reason(wave)
            except Exception as e:  # noqa: BLE001 - classified below; the message is never kept
                if C.is_device_error(e):
                    raise Aborted("device_error_" + C.safe_label(e)[len("error_"):]) from None
                reason = C.safe_label(e)
            elapsed = time.perf_counter() - t0
            if reason is None:
                y, peak, clipped = C.to_out(wave, pins.OMNIVOICE_SR, C.SR_OUT)
                reason = C.failure_reason(y)
            if reason is not None:
                sd.add_failure(uid, reason)
                log(f"synth {system}: {uid}: {reason}, no wav written")     # a label, never text
                consecutive += 1
                if consecutive >= max_consecutive:
                    raise Aborted("consecutive_failures")
                if sd.n_failed > fail_limit:
                    raise Aborted("too_many_failures")
                continue
            consecutive = 0
            C.write_wav_atomic(sd.wav(uid), y, C.SR_OUT)
            dur_model = wave.shape[0] / float(pins.OMNIVOICE_SR)
            gen_s += elapsed
            audio_s += dur_model
            sd.add_row({"id": uid, "duration_s": round(y.shape[0] / float(C.SR_OUT), 4),
                        "rtf": round(elapsed / dur_model, 5) if dur_model > 0 else None, "n_chars": len(text),
                        "peak_pre_clip": round(peak, 5), "clipped_frac": round(clipped, 6), "est_s": est_s,
                        "est_long": est_long, "seed": C.utterance_seed(seed, uid)})
            if sd.n_session % 50 == 0:
                log(f"synth {system}: {sd.n_session} written, {sd.n_skipped} skipped, {sd.n_failed} failed")
        if getattr(model, "_asr_pipe", None) is not None:
            raise Aborted("asr_pipe_loaded")
    except Aborted as a:
        status, abort = "aborted", a.label
    except (C.Terminated, KeyboardInterrupt):
        status, abort = "stopped", "terminated"
    except Exception as e:  # noqa: BLE001 - e.g. a full disk while writing: close synth.json, then re-raise
        status, abort, unexpected = "aborted", "unexpected_" + C.safe_label(e), e
    finally:
        _restore_term(old_term)
    extra = {"abort_reason": abort, "asr_pipe_loaded": getattr(model, "_asr_pipe", None) is not None,
             "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if cuda else None,
             "rtf_total": round(gen_s / audio_s, 5) if audio_s > 0 else None, "wall_s": round(time.time() - t_all, 2),
             "fail_limit": fail_limit}
    rec = sd.close(status, **extra)
    log(f"synth {system}: status {status}{f' ({abort})' if abort else ''}: {rec['n_written']} of {rec['n_items']} "
        f"wavs, {rec['n_failed']} failed -> {out}")
    if unexpected is not None:
        raise unexpected
    return rec


def smoke(system: str, out: Path, *, device: str = "cuda", root: Path = REPO_ROOT, model: Any = None,
          info: dict[str, Any] | None = None, seed: int = 1234, verify: str = "big") -> dict[str, Any]:
    """`pins.SMOKE_SENTENCES` (our own text, one ~45 s paragraph for the chunked path) + sentence 1 again
    (determinism) -> <out>/smoke_NN.wav and <out>/smoke.json (numbers only). `passed` is False when an output is
    empty / non-finite / failed, a speaking rate is outside `pins.SMOKE_CHARS_PER_S`, or the ASR pipeline was
    loaded."""
    import numpy as np
    import torch

    sysdef = _check_system(system)
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if model is None:
        model, info = load(root / pins.OMNIVOICE_DIR, device, verify=verify)
    info = dict(info or {})
    load_s = info.get("load_s", round(time.time() - t0, 2))
    quiet_upstream()
    cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    config = gen_config()
    C.seed_all(seed)
    voice, ref_prov = build_voice(model, sysdef, root)
    lo, hi = pins.SMOKE_CHARS_PER_S
    rows, problems, first = [], [], None
    for i, text in enumerate(pins.SMOKE_SENTENCES, 1):
        uid = f"smoke_{i:02d}"
        est_s, est_long = estimate(model, text, voice)
        C.seed_all(C.utterance_seed(seed, uid))
        t = time.perf_counter()
        try:
            wave = generate_one(model, text, voice, config)
            reason = C.failure_reason(wave)
        except Exception as e:  # noqa: BLE001 - label only
            wave, reason = None, C.safe_label(e)
        elapsed = time.perf_counter() - t
        if reason is not None:
            problems.append(f"{uid}:{reason.split(':')[0].replace(' ', '_')}")
            rows.append({"id": uid, "n_chars": len(text), "failure": reason})
            continue
        y, peak, clipped = C.to_out(wave, pins.OMNIVOICE_SR, C.SR_OUT)
        C.write_wav_atomic(out / f"{uid}.wav", y, C.SR_OUT)
        dur = wave.shape[0] / float(pins.OMNIVOICE_SR)
        cps = len(text) / dur if dur > 0 else float("inf")
        if not lo <= cps <= hi:
            problems.append(f"{uid}:chars_per_s")
        rows.append({"id": uid, "n_chars": len(text), "duration_s": round(dur, 3), "rtf": round(elapsed / dur, 5)
                     if dur > 0 else None, "chars_per_s": round(cps, 3), "peak_pre_clip": round(peak, 5),
                     "clipped_frac": round(clipped, 6), "est_s": est_s, "est_long": est_long})
        if i == 1:
            first = wave
    determinism: dict[str, Any] = {"id": "smoke_01", "same_length": None, "max_abs_diff": None}
    if first is not None:
        C.seed_all(C.utterance_seed(seed, "smoke_01"))
        try:
            again = generate_one(model, pins.SMOKE_SENTENCES[0], voice, config)
            same = again.shape == first.shape
            determinism = {"id": "smoke_01", "same_length": bool(same),
                           "max_abs_diff": float(np.max(np.abs(again - first))) if same else None}
        except Exception as e:  # noqa: BLE001
            determinism["failure"] = C.safe_label(e)
    asr = getattr(model, "_asr_pipe", None) is not None
    if asr:
        problems.append("asr_pipe_loaded")
    rec = {"kind": "smoke", "system": system, "model": "omnivoice", "mode": sysdef["mode"], "passed": not problems,
           "problems": problems, "load_s": load_s, "sentences": rows, "determinism": determinism,
           "chars_per_s_range": [lo, hi], "sr_model": info.get("sampling_rate"), "sr_out": C.SR_OUT,
           "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if cuda else None,
           "asr_pipe_loaded": asr,
           "offline": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")},
           "model_info": {k: v for k, v in info.items() if k != "model_files_sha256"},
           "model_files_sha256": info.get("model_files_sha256"), "gen": dict(pins.OMNIVOICE_GEN),
           "params": synth_params(sysdef, seed, ref_prov), "code": _code(),
           "env": C.env_info(root / pins.ENV_OMNIVOICE / "requirements.lock")}
    write_json(out / "smoke.json", rec)
    log(f"smoke {system}: {'passed' if rec['passed'] else 'FAILED ' + ','.join(problems)} -> {out}")
    return rec
