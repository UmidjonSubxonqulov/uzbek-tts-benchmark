"""`check-env` of envs/trackc/omnivoice (login node, no model weights needed; setup_env.sh step 5).

Checks (any failure is an error):
- torch == pins.TORCH_VERSION; transformers == pins.TRANSFORMERS_VERSION, or the documented fallback
  pins.TRANSFORMERS_FALLBACK (decision D9, recorded as such); `transformers.HiggsAudioV2TokenizerModel` imports;
- omnivoice == 0.2.1 and pydub import; `OmniVoiceGenerationConfig()` field defaults equal `pins.OMNIVOICE_GEN`
  exactly (same fields, same values); `OmniVoice.generate` takes the arguments the adapter passes;
  `_resolve_instruct("female") == "female"` and `_resolve_language("uz") == "uz"` (the pinned behaviour);
- every installed file under omnivoice/ matches its hash in the installed RECORD, and those RECORD entries hash to
  `pins.OMNIVOICE_RECORD["sha256"]` (46 files): the installed package is exactly the pinned wheel. The result is
  written to envs/trackc/omnivoice/omnivoice_source.json.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import inspect
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import REPO_ROOT, RecipeError, sha256_text, utc_now, write_json
from recipes.trackc import pins

GENERATE_ARGS = ("text", "language", "instruct", "voice_clone_prompt", "generation_config")


def gen_config_mismatches(config_cls: Any) -> dict[str, Any]:
    """{field: (installed default, pinned)} for every difference between a dataclass's defaults and OMNIVOICE_GEN
    (missing or extra fields included); {} when they agree."""
    got = {f.name: (f.default if f.default is not MISSING else "<no default>") for f in fields(config_cls)}
    out: dict[str, Any] = {}
    for k in sorted(set(got) | set(pins.OMNIVOICE_GEN)):
        a, b = got.get(k, "<missing>"), pins.OMNIVOICE_GEN.get(k, "<not pinned>")
        if a != b or type(a) is not type(b):
            out[k] = [a, b]
    return out


def _b64(digest: bytes) -> str:
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def verify_record(site: Path, dist_info: str = pins.OMNIVOICE_RECORD["dist_info"],
                  prefix: str = pins.OMNIVOICE_RECORD["prefix"]) -> dict[str, Any]:
    """Installed files under `prefix` against `<site>/<dist_info>/RECORD`, and the canonical sha256 of those entries
    (sorted "path,hash" lines; entries without a hash, e.g. compiled .pyc, are ignored)."""
    site = Path(site)
    record = site / dist_info / "RECORD"
    if not record.is_file():
        raise RecipeError(f"{record} is missing")
    entries: list[tuple[str, str]] = []
    with open(record, encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if row and row[0].startswith(prefix) and len(row) > 1 and row[1]:
                entries.append((row[0], row[1]))
    modified: list[str] = []
    for path, h in entries:
        algo, _, value = h.partition("=")
        p = site / path
        if algo != "sha256" or not p.is_file() or _b64(hashlib.sha256(p.read_bytes()).digest()) != value:
            modified.append(path)
    canon = sha256_text("".join(f"{p},{h}\n" for p, h in sorted(entries)))
    return {"record": record.as_posix(), "files": len(entries), "record_sha256": canon,
            "record_matches_pin": canon == pins.OMNIVOICE_RECORD["sha256"] and len(entries) == pins.OMNIVOICE_RECORD["files"],
            "modified_files": modified}


def check_env(write: Path | None = None, root: Path = REPO_ROOT) -> dict[str, Any]:
    import warnings

    import torch
    import transformers

    report: dict[str, Any] = {"checked_at": utc_now(), "torch": torch.__version__, "cuda_build": torch.version.cuda,
                              "cuda_available": torch.cuda.is_available(), "transformers": transformers.__version__}
    if torch.__version__ != pins.TORCH_VERSION:
        raise RecipeError(f"torch {torch.__version__} != {pins.TORCH_VERSION}")
    if transformers.__version__ == pins.TRANSFORMERS_VERSION:
        report["transformers_pin"] = "primary"
    elif transformers.__version__ == pins.TRANSFORMERS_FALLBACK:
        report["transformers_pin"] = "fallback (D9)"
    else:
        raise RecipeError(f"transformers {transformers.__version__} is neither {pins.TRANSFORMERS_VERSION} nor the "
                          f"fallback {pins.TRANSFORMERS_FALLBACK}")
    from transformers import HiggsAudioV2TokenizerModel  # noqa: F401

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # pydub warns about ffmpeg; its silence functions do not need it
        import pydub  # noqa: F401
        import omnivoice
        from omnivoice import OmniVoice, OmniVoiceGenerationConfig
        from omnivoice.models.omnivoice import _resolve_instruct, _resolve_language
    if omnivoice.__version__ != pins.OMNIVOICE_CODE["version"]:
        raise RecipeError(f"omnivoice {omnivoice.__version__} != {pins.OMNIVOICE_CODE['version']}")
    report["omnivoice"] = omnivoice.__version__
    diff = gen_config_mismatches(OmniVoiceGenerationConfig)
    if diff:
        raise RecipeError(f"OmniVoiceGenerationConfig defaults differ from pins.OMNIVOICE_GEN: {sorted(diff)}")
    report["gen_config_equal_to_pins"] = True
    params = inspect.signature(OmniVoice.generate).parameters
    missing = [a for a in GENERATE_ARGS if a not in params]
    if missing:
        raise RecipeError(f"OmniVoice.generate lacks {missing}")
    if _resolve_instruct("female") != "female" or _resolve_language("uz") != "uz":
        raise RecipeError("omnivoice resolves instruct 'female' / language 'uz' differently from 0.2.1")
    report["api"] = {"generate_args": list(GENERATE_ARGS), "instruct_female": "female", "language_uz": "uz"}
    from importlib import metadata

    dist = metadata.distribution("omnivoice")
    site = Path(str(dist.locate_file("")))
    src = verify_record(site)
    src.update({"package": "omnivoice", "version": omnivoice.__version__, "wheel_sha256": pins.OMNIVOICE_CODE["wheel_sha256"],
                "git_tag_commit": pins.OMNIVOICE_CODE["git_tag_commit"], "checked_at": report["checked_at"]})
    write_json(Path(root) / pins.ENV_OMNIVOICE / "omnivoice_source.json", src)
    if src["modified_files"] or not src["record_matches_pin"]:
        raise RecipeError(f"installed omnivoice differs from the pinned wheel ({len(src['modified_files'])} modified "
                          f"files, RECORD sha256 {src['record_sha256'][:12]})")
    report["omnivoice_source"] = {k: src[k] for k in ("files", "record_sha256", "record_matches_pin")}
    if write:
        write_json(Path(write), report)
    return report
