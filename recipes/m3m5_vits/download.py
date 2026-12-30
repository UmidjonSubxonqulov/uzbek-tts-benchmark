"""Fetch the MMS weights for RQ2 into models/mms_tts_uzb_cyrillic/ (cluster LOGIN node only; network; D-018).

- `hf/`: `facebook/mms-tts-uzb-script_cyrillic` @ a78336f13aa2fccf66a214223917a3d3981ef5fa (config.json, vocab.json,
  tokenizer_config.json, special_tokens_map.json, README.md, model.safetensors; 145 MB). The M5 generator; the
  folder also serves zero-shot MMS synthesis (`synth --ckpt models/mms_tts_uzb_cyrillic/hf`).
- `full/full_models/uzb-script_cyrillic/`: `facebook/mms-tts` @ 44cc7fb408064ef9ea6e7c59130d88cac1274671
  (D_100000.pth 561 MB, config.json, vocab.txt): the original VITS discriminator that finetune-hf-vits'
  conversion script takes from this repo. `--with-original-generator` adds G_100000.pth (436 MB, a cross-check only).
  The dl.fbaipublicfiles.com tarballs are not used: they publish no checksum, and the HF files have LFS sha256.
Every file is checked against its pinned size and sha256 (`pins.py`); a mismatch deletes the file and fails.
`download.json` records repo, revision, size and sha256 of each file. Existing correct files are kept. The command
refuses to run on Windows (no model weights on the laptop, CONTRACTS 0) and with HF_HUB_OFFLINE=1 (queue lines set
it: downloads belong on the login node).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from recipes.m3m5_vits import pins
from recipes.m4_matcha.common import REPO_ROOT, RecipeError, log, read_json, sha256_file, utc_now, write_json


def _fetch(repo: str, revision: str, filename: str, local_dir: Path, size_sha: tuple[int, str]) -> dict[str, Any]:
    size, want = size_sha
    dest = Path(local_dir) / filename
    if dest.is_file() and dest.stat().st_size == size and sha256_file(dest) == want:
        return {"repo": repo, "revision": revision, "file": filename, "size": size, "sha256": want,
                "source": "existing file"}
    from huggingface_hub import hf_hub_download

    log(f"downloading {repo}@{revision[:8]} {filename} ({size / 1e6:.1f} MB)")
    got = Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision, local_dir=str(local_dir)))
    if got.resolve() != dest.resolve():
        raise RecipeError(f"hf_hub_download wrote {got}, expected {dest}")
    digest = sha256_file(dest)
    if dest.stat().st_size != size or digest != want:
        dest.unlink(missing_ok=True)
        raise RecipeError(f"{repo}@{revision} {filename}: size {dest.stat().st_size if dest.exists() else '?'} / "
                          f"sha256 {digest} != pinned {size} / {want}; file removed")
    return {"repo": repo, "revision": revision, "file": filename, "size": size, "sha256": digest,
            "source": f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"}


def download(root: Path = REPO_ROOT, *, with_original_generator: bool = False) -> dict[str, Any]:
    if sys.platform == "win32":
        raise RecipeError("download runs on the cluster login node only (no model weights on the laptop)")
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise RecipeError("HF_HUB_OFFLINE=1: run download on the login node, not as a queue line")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HOME", str(Path(root) / ".cache" / "hf"))
    base = Path(root) / pins.MMS_DIR
    record = read_json(base / "download.json", default={}) or {}
    files = record.setdefault("files", {})
    for name, size_sha in pins.MMS_HF_FILES.items():
        files[f"hf/{name}"] = _fetch(pins.MMS_HF_REPO, pins.MMS_HF_REVISION, name, Path(root) / pins.MMS_HF_DIR,
                                     size_sha)
    full = dict(pins.MMS_FULL_FILES)
    if with_original_generator:
        full.update(pins.MMS_FULL_OPTIONAL)
    for name, size_sha in full.items():
        files[f"full/{name}"] = _fetch(pins.MMS_FULL_REPO, pins.MMS_FULL_REVISION, name,
                                       Path(root) / pins.MMS_FULL_DIR, size_sha)
    record.update({"updated_at": utc_now(), "licence": pins.MMS_LICENSE,
                   "note": "fine-tunes inherit CC-BY-NC-4.0 (non-commercial)"})
    write_json(base / "download.json", record)
    log(f"MMS files verified in {base} ({len(files)} files)")
    return record
