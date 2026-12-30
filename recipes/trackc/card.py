"""`card`: the system card of a Track C system -> experiments/<system>/trackc.json (login node, CPU, no torch).

It records what the uncontrolled comparison needs to state about each system, before its outputs exist:
- the model: repo, revision, every file's size and sha256 (from download.json; MMS from
  models/mms_tts_uzb_cyrillic/download.json), and the safetensors headers (tensor count, elements) compared with
  the pins;
- licences and the short training-data statement (`pins.TRAINING_DATA`);
- the prompt policy: P0 / none, or P1 with the reference id, audio sha256, samples and transcript sha256 (never the
  transcript, never the audio);
- the text rule and the check-text results found under experiments/trackc/text_check/ (counts only), with the MMS
  OOV decision of D5;
- the inference settings, the exact synthesis and scoring commands of the queue (`plan`), the adapter code sha256,
  the env lock sha256 and the DECISIONS number (a placeholder until the entry exists).
The card is written next to, never inside, the wav folders, so eval.score's audio fingerprint is unaffected.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import REPO_ROOT, RecipeError, read_json, utc_now, write_json
from recipes.trackc import common as C
from recipes.trackc import pins
from recipes.trackc import plan as PL
from recipes.trackc import text as TXC

MAX_HEADER = 100 * 1024 * 1024


def safetensors_summary(path: Path) -> dict[str, Any]:
    """Tensor count, total elements, dtypes, common key prefix and (F5) text-embedding rows of a safetensors file,
    from its JSON header only."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > MAX_HEADER:
            raise RecipeError(f"{path}: implausible safetensors header length {n}")
        hdr = json.loads(f.read(n).decode("utf-8"))
    hdr.pop("__metadata__", None)
    keys = sorted(hdr)
    prefix = None
    if keys and all("." in k for k in keys):
        heads = {k.split(".", 1)[0] for k in keys}
        prefix = f"{heads.pop()}." if len(heads) == 1 else None
    out: dict[str, Any] = {"tensors": len(keys), "elements": sum(math.prod(v["shape"]) for v in hdr.values()),
                           "dtypes": sorted({v["dtype"] for v in hdr.values()}), "key_prefix": prefix}
    emb = hdr.get("ema_model.transformer.text_embed.text_embed.weight")
    if emb is not None:
        out["text_embed_rows"] = int(emb["shape"][0])
    return out


def _model_files(system: str, d: dict[str, Any], root: Path) -> dict[str, Any]:
    model = d["model"]
    if model == "mms":
        path = root / pins.MMS_DOWNLOAD_JSON
        dl = read_json(path, default=None)
        if not dl:
            raise RecipeError(f"{C.rel(path, root)} is missing: run `python -m recipes.m3m5_vits.run download`")
        files = {k[len("hf/"):]: {"size": v.get("size"), "sha256": v.get("sha256")}
                 for k, v in (dl.get("files") or {}).items() if k.startswith("hf/")}
        if (files.get("model.safetensors") or {}).get("sha256") != pins.MMS["weights_sha256"]:
            raise RecipeError(f"{C.rel(path, root)}: MMS model.safetensors is not the pinned {pins.MMS['weights_sha256'][:12]}")
        return {"repo": pins.MMS["repo"], "revision": pins.MMS["revision"], "dir": pins.MMS["dir"],
                "download_json": C.rel(path, root), "files": files, "headers": None, "headers_match_pins": None}
    spec = pins.model_spec(model)
    path = root / spec["download_json"]
    dl = read_json(path, default=None)
    if not dl:
        raise RecipeError(f"{C.rel(path, root)} is missing: run `python -m recipes.trackc.run download --model {model}`")
    if (dl.get("repo"), dl.get("revision")) != (spec["repo"], spec["revision"]):
        raise RecipeError(f"{C.rel(path, root)} records another repo / revision than the pins")
    files = {k: {"size": v.get("size"), "sha256": v.get("sha256")} for k, v in (dl.get("files") or {}).items()}
    for name, (size, sha) in spec["files"].items():
        if files.get(name) != {"size": size, "sha256": sha}:
            raise RecipeError(f"{C.rel(path, root)}: {name} does not match the pins")
    pinned = pins.OMNIVOICE_HEADERS if model == "omnivoice" else pins.F5UZ_HEADERS
    headers: dict[str, Any] = {}
    match = True
    for name, want in pinned.items():
        p = root / spec["dir"] / name
        if not p.is_file():
            headers[name] = None
            match = False
            continue
        got = safetensors_summary(p)
        headers[name] = got
        match = match and all(got.get(k) == v for k, v in want.items())
    return {"repo": spec["repo"], "revision": spec["revision"], "dir": spec["dir"].as_posix(),
            "download_json": C.rel(path, root), "files": files, "headers": headers, "headers_match_pins": match,
            "licence_evidence": dl.get("licence_evidence")}


def _inference(d: dict[str, Any]) -> dict[str, Any]:
    model = d["model"]
    if model == "mms":
        from recipes.m3m5_vits.synth import DEFAULTS

        return {"recipe": d["recipe"], "settings": dict(DEFAULTS), "seed": 1234, "batch_size": 1,
                "note": "MMS config = original VITS inference defaults (as D-036 for RQ2); seeds per id"}
    if model == "f5uz":
        from recipes.m6_f5.common import INFER

        return {"recipe": d["recipe"], "settings": dict(INFER), "weights": d["weights"], "variant": d["variant"],
                "durations": "experiments/m6_f5_durations/<set>.json (D-F5-5)", "seed": 1234,
                "note": "D-F5-9 settings; --weights ema (the only published weights; our m6_f5 runs used online "
                        "weights, D-F5-4)"}
    return {"recipe": "recipes.trackc.run synth", "gen": dict(pins.OMNIVOICE_GEN), "call": dict(pins.OMNIVOICE_CALL),
            "mode": d["mode"], "instruct": d.get("instruct"), "seed": 1234,
            "note": "omnivoice 0.2.1 defaults as released (OmniVoiceGenerationConfig = CLI defaults); seeds per id"}


def _text(d: dict[str, Any], root: Path) -> dict[str, Any]:
    checks = TXC.collect_checks(root).get(d["model"], {})
    keep = ("n_items", "items_with_oov", "oov_chars", "empty_after_rule", "dropped_marks", "suggested_oov",
            "items_outside_inventory", "outside_chars", "tokenizer_round_trip", "items_with_errors", "errors",
            "vocab_equals_f5_base_pin", "vocab_processed_equal", "texts_sha256", "checked_at")
    summary = {s: {k: c.get(k) for k in keep if k in c} for s, c in checks.items()}
    rule = {"mms": "recipes.m3m5_vits.text.mms_text (lat2cyr; hyphen and , . ? ! : ; -> space; MMS vocab only)",
            "omnivoice": "text_norm verbatim, language='uz', normalize_text=False",
            "f5uz": "recipes.m6_f5.text A strings (text_norm characters; convert_char_to_pinyin bypassed)"}[d["model"]]
    out: dict[str, Any] = {"rule": rule, "checks": summary}
    if d["model"] == "mms":
        out["oov_decision"] = TXC.oov_decision(checks)
    return out


def card(system: str, root: Path = REPO_ROOT, *, decision: str = "D-04x") -> dict[str, Any]:
    try:
        d = pins.system(system)
    except ValueError as e:
        raise RecipeError(str(e)) from None
    root = Path(root)
    prompt: dict[str, Any] = {"policy": d["prompt"], "ref": None}
    if d["prompt"].startswith("P1"):
        prompt["ref"] = C.provenance(C.load_f5_reference(root))
        prompt["constraints"] = ("outputs imitate the FeruzaSpeech speaker: cluster only, never in samples/ or a "
                                 "listening page; ECAPA reported as prompt-cloning similarity, never ranked")
    elif d["prompt"] == "P0":
        prompt["voice"] = f"voice design, instruct={d.get('instruct')!r}; no audio of any real person"
    text = _text(d, root)
    mms_oov = text.get("oov_decision") or "error"      # D5: the card shows the MMS command plan-queue will write
    commands = {s: {"synth": PL.synth_line(system, s, mms_oov),
                    "score_lufs23": PL.score_line(system, PL.wav_dir(system, s), s, f"experiments/{system}/eval", True),
                    "score_raw": PL.score_line(system, PL.wav_dir(system, s), s, f"experiments/{system}/eval", False)}
                for s in pins.SETS}
    lock = root / d["env"] / "requirements.lock"
    rec = {"kind": "trackc_card", "system": system, "model": d["model"], "decision": decision,
           "comparison": "uncontrolled (TOPSHIRIQ Track C): own table, no 'best Uzbek TTS' claim",
           "model_files": _model_files(system, d, root), "licence": d["licence"],
           "training_data": pins.TRAINING_DATA[d["model"]], "prompt": prompt, "text": text,
           "inference": _inference(d), "commands": commands,
           "code": {"adapter_sha256": C.adapter_sha256()},
           "env": {"env": d["env"], "lock_sha256": C.sha256_or_none(lock)},
           "loudness": "primary --lufs -23 (<set>_scores_lufs23), sensitivity raw (<set>_scores)",
           "written_at": utc_now()}
    write_json(root / "experiments" / system / "trackc.json", rec)
    return rec


__all__ = ["card", "safetensors_summary"]
