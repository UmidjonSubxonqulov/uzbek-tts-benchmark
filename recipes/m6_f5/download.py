"""Fetch the F5-TTS v1 Base checkpoint, its vocab and the Vocos 24 kHz vocoder into models/f5/ (cluster login
node only, D-018; never on the laptop, CONTRACTS 0). Run with HF_HUB_OFFLINE unset.

Files (pinned revisions, research notes B.1-B.3; `common.WEIGHTS`):
    models/f5/F5TTS_v1_Base/model_1250000.safetensors   SWivid/F5-TTS @ 84e5a410  (EMA weights only; CC-BY-NC-4.0)
    models/f5/F5TTS_v1_Base/vocab.txt                    SWivid/F5-TTS @ 84e5a410  (2545 tokens, CRLF)
    models/f5/vocos-mel-24khz/{config.yaml,pytorch_model.bin}   charactr/vocos-mel-24khz @ 0feb3fdd  (MIT)

Every file is downloaded with `huggingface_hub.hf_hub_download(repo_id, filename, revision=<sha>, local_dir=...)`,
then its size and sha256 are compared with the pinned values; a mismatch deletes the download and stops. An existing
file with the right sha256 is kept; one with a wrong sha256 is refused (remove it by hand). `models/f5/download.json`
records repo, revision, file, size, sha256, licence and time.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from recipes.m6_f5.common import MODELS_DIR, WEIGHTS, RecipeError, log, read_json, sha256_file, utc_now, write_json


def _hf_download(repo_id: str, filename: str, revision: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, local_dir=str(local_dir)))


def fetch_file(repo: str, revision: str, filename: str, want: dict[str, Any], local_dir: Path, *,
               downloader: Callable[[str, str, str, Path], Path] = _hf_download) -> dict[str, Any]:
    dest = Path(local_dir) / filename
    if dest.is_file():
        digest = sha256_file(dest)
        if digest != want["sha256"]:
            raise RecipeError(f"{dest} exists with sha256 {digest} != pinned {want['sha256']}; remove it and rerun")
        return {"sha256": digest, "size": dest.stat().st_size, "source": "existing file", "verified": True}
    log(f"downloading {repo}@{revision[:8]}:{filename}")
    got = downloader(repo, filename, revision, Path(local_dir))
    if Path(got).resolve() != dest.resolve():
        raise RecipeError(f"downloader wrote {got}, expected {dest}")
    size, digest = dest.stat().st_size, sha256_file(dest)
    if size != want["size"] or digest != want["sha256"]:
        dest.unlink()
        raise RecipeError(f"{filename}: size {size} / sha256 {digest} != pinned {want['size']} / {want['sha256']}")
    return {"sha256": digest, "size": size, "source": f"hf:{repo}@{revision}", "verified": True}


def download(models_dir: Path = MODELS_DIR, *, only: list[str] | None = None,
             downloader: Callable[[str, str, str, Path], Path] = _hf_download,
             allow_windows: bool = False) -> dict[str, Any]:
    if sys.platform == "win32" and not allow_windows:
        raise RecipeError("download runs on the cluster login node only (no model weights on the laptop)")
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    record = read_json(models_dir / "download.json", default={}) or {}
    groups = record.setdefault("groups", {})
    for name, spec in WEIGHTS.items():
        if only and name not in only:
            continue
        local_dir = (models_dir / spec["local_dir"]).resolve()
        files = {fn: fetch_file(spec["repo"], spec["revision"], fn, want, local_dir, downloader=downloader)
                 for fn, want in spec["files"].items()}
        groups[name] = {"repo": spec["repo"], "revision": spec["revision"], "license": spec["license"],
                        "local_dir": str(local_dir), "files": files, "checked_at": utc_now()}
        for fn, info in files.items():
            log(f"{name}: {fn} {info['size']} B sha256 {info['sha256'][:12]}... ({info['source']})")
    record["updated_at"] = utc_now()
    write_json(models_dir / "download.json", record)
    return record
