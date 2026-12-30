"""Fetch the Track C checkpoints into models/trackc/ (cluster LOGIN node only; network; D-018).

    python -m recipes.trackc.run download --model omnivoice     # k2-fsa/OmniVoice @ 3fc979d1, 11 files, ~3.27 GB
    python -m recipes.trackc.run download --model f5uz          # mrmuminov/f5-tts-uzbek @ b7582f2b, 3 files, 1.35 GB

- One `huggingface_hub.hf_hub_download(repo_id, filename, revision=<pinned commit>, local_dir=<dir>, token=False)`
  per pinned file (`pins.OMNIVOICE_FILES` / `pins.F5UZ_FILES`). Both repos are ungated, so no token is ever sent
  (token=False). Samples, demo scripts and .gitattributes are not fetched.
- Every file is checked against its pinned size and sha256; a mismatch deletes the file and fails. Existing correct
  files are kept without a hub call (`--force` fetches again).
- `models/trackc/<model>/download.json`: repo, revision, {file: size, sha256, source}, licence and the sha256 of the
  file that states it, time, huggingface_hub version and the sha256 of this tool. `omnivoice_synth.load` and the
  system cards read it.
- Refused on Windows (no weights on the laptop, CONTRACTS 0) and with HF_HUB_OFFLINE=1 (queue lines set it).
  HF_HUB_DISABLE_TELEMETRY=1 and HF_HOME=<root>/.cache/hf are set. Run it in the background with a log (the
  OmniVoice files take a while):
      nohup envs/eval/.venv/bin/python -m recipes.trackc.run download --model omnivoice \
          > logs/trackc_download_omnivoice.log 2>&1 &
  envs/eval has huggingface_hub; nothing here imports torch.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

from recipes.m4_matcha.common import REPO_ROOT, RecipeError, log, sha256_file, utc_now, write_json
from recipes.trackc import pins

_TRUE = ("1", "true", "yes", "on")


def _tool_sha256() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {f"recipes/trackc/{n}": sha256_file(here / n) for n in ("download.py", "pins.py")}


def _hub_version() -> str | None:
    from importlib import metadata

    try:
        return metadata.version("huggingface-hub")
    except metadata.PackageNotFoundError:
        return None


def download(model: str, root: Path = REPO_ROOT, *, force: bool = False,
             hub_download: Callable[..., Any] | None = None, spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fetch and verify every pinned file of `model` ("omnivoice" / "f5uz"); returns the download.json record.
    `hub_download` and `spec` replace `huggingface_hub.hf_hub_download` and the pins in tests."""
    if sys.platform == "win32":
        raise RecipeError("download runs on the cluster login node only (no model weights on the laptop)")
    if str(os.environ.get("HF_HUB_OFFLINE", "")).strip().lower() in _TRUE:
        raise RecipeError("HF_HUB_OFFLINE=1: run download on the login node, not as a queue line")
    root = Path(root)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HOME"] = str(root / ".cache" / "hf")
    try:
        spec = spec or pins.model_spec(model)
    except ValueError as e:
        raise RecipeError(str(e)) from None
    if hub_download is None:
        from huggingface_hub import hf_hub_download as hub_download
    dest = root / spec["dir"]
    dest.mkdir(parents=True, exist_ok=True)
    repo, revision = spec["repo"], spec["revision"]
    files: dict[str, dict[str, Any]] = {}
    for name, (size, want) in spec["files"].items():
        path = dest / name
        if not force and path.is_file() and path.stat().st_size == size and sha256_file(path) == want:
            files[name] = {"size": size, "sha256": want, "source": "existing file"}
            continue
        path.unlink(missing_ok=True)
        log(f"downloading {repo}@{revision[:8]} {name} ({size / 1e6:.1f} MB)")
        got = Path(hub_download(repo_id=repo, filename=name, revision=revision, local_dir=str(dest), token=False))
        if got.resolve() != path.resolve():
            got.unlink(missing_ok=True)
            raise RecipeError(f"hf_hub_download wrote {got}, expected {path}")
        got_size = path.stat().st_size if path.is_file() else None
        digest = sha256_file(path) if path.is_file() else None
        if got_size != size or digest != want:
            path.unlink(missing_ok=True)
            raise RecipeError(f"{repo}@{revision[:8]} {name}: size {got_size} / sha256 {str(digest)[:12]} != pinned "
                              f"{size} / {want[:12]}; file removed")
        files[name] = {"size": size, "sha256": digest, "source": f"https://huggingface.co/{repo}/resolve/{revision}/{name}"}
    record = {"repo": repo, "revision": revision, "files": files, "licence": spec["licence"],
              "licence_evidence": spec["licence_evidence"], "downloaded_at": utc_now(),
              "huggingface_hub_version": _hub_version(), "tool_sha256": _tool_sha256()}
    write_json(root / spec["download_json"], record)
    log(f"{model}: {len(files)} files verified in {dest}")
    return record
