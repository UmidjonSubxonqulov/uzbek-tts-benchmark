"""Fetch the UNIVERSAL_V1 HiFi-GAN checkpoint into models/hifigan/universal_v1/ (cluster login node only, D-018).

Sources (research notes B.5):
- `g_02500000` (generator, 55,788,858 bytes): Matcha-TTS checkpoints release v1.0 (a copy of the official Google
  Drive file 1qpgI41wNXFcH-iKq1Y42JlBC9j0je8PW), then two pinned Hugging Face mirrors. The sha256 must equal
  771eaf48... (the three mirrors agree).
- `do_02500000` (MPD + MSD + optimizer states, 960,411,640 bytes): the official Google Drive file
  1O63eHZR9t1haCdRHQcEgMfMNxiOciSru via gdown, else the only Hugging Face mirror (AlexAlexBabarika @ f3a56e96,
  unofficial). A Drive copy is compared with the mirror's LFS sha256; a mirror copy must match it.

Existing files (e.g. from tools/setup/setup_round1.sh, which uses the same directory and writes
`do_02500000.source`) are checked and kept: the generator by sha256; the discriminator by size (a wrong size is
refused), with its sha256 compared with the mirror's (a mismatch is recorded as a warning; training then loads
the file only with weights_only=True). `download.json` records sha256, size, source and URL of each file.
Never run on the laptop (CONTRACTS 0: no model weights on the laptop); the command refuses on Windows.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import REPO_ROOT, RecipeError, log, read_json, sha256_file, utc_now, write_json
from recipes.vocoder_hifigan.model_io import UNIVERSAL_SHA256

DEST = REPO_ROOT / "models" / "hifigan" / "universal_v1"
GENERATOR_SOURCES = (
    ("github:shivammehta25/Matcha-TTS-checkpoints@v1.0",
     "https://github.com/shivammehta25/Matcha-TTS-checkpoints/releases/download/v1.0/g_02500000"),
    ("hf:huseinzol05/jik876-UNIVERSAL_V1@f2e76ed5",
     "https://huggingface.co/huseinzol05/jik876-UNIVERSAL_V1/resolve/f2e76ed57bfe1e937fb149e270aaec808cb065f3/g_02500000"),
    ("hf:csdc-atl/hifigan-universal_v1@48d428d7",
     "https://huggingface.co/csdc-atl/hifigan-universal_v1/resolve/48d428d75ace51fb2a8e0b9caa909cb4088cd623/g_02500000"),
)
DISCRIMINATOR_DRIVE_ID = "1O63eHZR9t1haCdRHQcEgMfMNxiOciSru"
DISCRIMINATOR_MIRROR = ("hf:AlexAlexBabarika/hifigan-universal-v1@f3a56e96",
                        "https://huggingface.co/AlexAlexBabarika/hifigan-universal-v1/resolve/"
                        "f3a56e960fd015e42bc8edaf2e7100368b957c52/do_02500000")
SIZES = {"g_02500000": 55_788_858, "do_02500000": 960_411_640}


def _http_get(url: str, dest: Path) -> None:
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:  # noqa: S310 - fixed https URLs
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
    os.replace(part, dest)


def _gdown(file_id: str, dest: Path) -> None:
    import gdown  # a Matcha dependency (envs/matcha)

    part = dest.with_name(dest.name + ".drive")
    got = gdown.download(id=file_id, output=str(part), quiet=False)
    if not got or not part.is_file() or part.stat().st_size == 0:
        part.unlink(missing_ok=True)
        raise RuntimeError("gdown returned nothing (Drive quota or access page)")
    os.replace(part, dest)


def fetch_generator(dest_dir: Path) -> dict[str, Any]:
    path = dest_dir / "g_02500000"
    want = UNIVERSAL_SHA256["g_02500000"]
    if path.is_file():
        digest = sha256_file(path)
        if digest == want:
            return {"sha256": digest, "size": path.stat().st_size, "source": "existing file", "verified": True}
        raise RecipeError(f"{path} exists with sha256 {digest} != {want}; remove it and rerun")
    errors = []
    for name, url in GENERATOR_SOURCES:
        try:
            log(f"downloading g_02500000 from {name}")
            _http_get(url, path)
        except Exception as e:  # noqa: BLE001 - try the next mirror
            errors.append(f"{name}: {type(e).__name__}: {e}")
            continue
        digest = sha256_file(path)
        if digest == want:
            return {"sha256": digest, "size": path.stat().st_size, "source": name, "url": url, "verified": True}
        errors.append(f"{name}: sha256 {digest} != {want}")
        path.unlink()
    raise RecipeError("g_02500000 could not be downloaded: " + "; ".join(errors))


def _discriminator_record(path: Path, source: str, **extra: Any) -> dict[str, Any]:
    """sha256 / size record of a discriminator file; warns when it differs from the HF mirror's LFS hash."""
    digest = sha256_file(path)
    rec = {"sha256": digest, "size": path.stat().st_size, "source": source,
           "matches_hf_mirror_sha256": digest == UNIVERSAL_SHA256["do_02500000"], **extra}
    if not rec["matches_hf_mirror_sha256"]:
        rec["warning"] = ("sha256 differs from the HF mirror; training loads it only with weights_only=True "
                          "(full unpickling is limited to the known hashes)")
        log(f"WARNING: {path.name} sha256 {digest} differs from the HF mirror's {UNIVERSAL_SHA256['do_02500000']}")
    return rec


def fetch_discriminator(dest_dir: Path, *, use_drive: bool = True) -> dict[str, Any]:
    path = dest_dir / "do_02500000"
    want_size = SIZES["do_02500000"]
    src_file = dest_dir / "do_02500000.source"
    if path.is_file():
        size = path.stat().st_size
        if size != want_size:
            raise RecipeError(f"{path} exists with {size} bytes != {want_size} (partial or different file); "
                              "remove it and rerun")
        source = src_file.read_text(encoding="utf-8").strip() if src_file.is_file() else "existing file"
        return _discriminator_record(path, source, verified="size")
    errors = []
    if use_drive:
        try:
            log("downloading do_02500000 from the official Google Drive file (gdown)")
            _gdown(DISCRIMINATOR_DRIVE_ID, path)
            size = path.stat().st_size
            if size != want_size:
                path.unlink()
                raise RuntimeError(f"{size} bytes != {want_size} (an HTML page or a partial file)")
            src_file.write_text("source=google_drive\n", encoding="utf-8")
            return _discriminator_record(path, "google_drive", drive_id=DISCRIMINATOR_DRIVE_ID, verified="size")
        except Exception as e:  # noqa: BLE001 - fall back to the mirror
            errors.append(f"drive: {type(e).__name__}: {e}")
    name, url = DISCRIMINATOR_MIRROR
    try:
        log(f"downloading do_02500000 from {name}")
        _http_get(url, path)
    except Exception as e:  # noqa: BLE001
        errors.append(f"{name}: {type(e).__name__}: {e}")
        raise RecipeError("do_02500000 could not be downloaded: " + "; ".join(errors)) from e
    mirror_sha = UNIVERSAL_SHA256["do_02500000"]
    digest = sha256_file(path)
    if digest != mirror_sha:
        path.unlink()
        raise RecipeError(f"{name}: sha256 {digest} != LFS {mirror_sha}")
    src_file.write_text(f"source={name}\n", encoding="utf-8")
    return {"sha256": digest, "size": path.stat().st_size, "source": name, "url": url,
            "matches_hf_mirror_sha256": True, "verified": "sha256", "drive_errors": errors}


def download(dest_dir: Path = DEST, *, discriminator: bool = True, use_drive: bool = True) -> dict[str, Any]:
    if sys.platform == "win32":
        raise RecipeError("download runs on the cluster login node only (no model weights on the laptop)")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    record = read_json(dest_dir / "download.json", default={}) or {}
    files = record.setdefault("files", {})
    files["g_02500000"] = fetch_generator(dest_dir)
    if discriminator:
        try:
            files["do_02500000"] = fetch_discriminator(dest_dir, use_drive=use_drive)
        except RecipeError as e:
            files["do_02500000"] = {"error": str(e)}
            log(f"WARNING: {e}; training would initialise the discriminators randomly")
    for name, info in files.items():
        if "size" in info and SIZES.get(name) and info["size"] != SIZES[name]:
            info["size_warning"] = f"expected {SIZES[name]} bytes"
    record["updated_at"] = utc_now()
    record["checkpoint"] = "jik876/hifi-gan UNIVERSAL_V1 (2.5M steps; trained on LibriSpeech, VCTK, LJSpeech)"
    write_json(dest_dir / "download.json", record)
    return record
