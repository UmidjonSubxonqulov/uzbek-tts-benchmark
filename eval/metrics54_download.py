"""Pinned models of the PREREG 5.4 metrics (eval.metrics54) into models/metrics/ (cluster LOGIN node; network).

    python -m eval.metrics54_download --what utmosv2 backbones ecapa [--force]

D-018: one background process with a log, e.g.
    nohup envs/metrics/.venv/bin/python -m eval.metrics54_download --what utmosv2 backbones ecapa \
        > logs/metrics54_download.log 2>&1 &
About 4.65 GB in total.

| name | source | revision | layout |
|---|---|---|---|
| utmosv2 | HF sarulab-speech/UTMOSv2 (MIT) | 506474f2b33dc77c234d668cc419be1861899cad | local dir models/metrics/utmosv2 (5 folds) |
| backbones | HF facebook/wav2vec2-base (Apache-2.0), timm/tf_efficientnetv2_s.in21k_ft_in1k (Apache-2.0) | 0b5b8e86..., ea9abc14... | HF hub cache models/metrics/hf_hub |
| ecapa | HF speechbrain/spkrec-ecapa-voxceleb (Apache-2.0) | 0f99f2d0ebe89ac095bcc5903c4dd8f72b367286 | local dir models/metrics/ecapa |

- `utmosv2`, `ecapa`: `snapshot_download(repo, revision, local_dir, allow_patterns)`, then the sha256 of every file
  (`eval.download.tree_sha256`); every pinned file must match (`eval.download._pinned_ok`), else the command fails
  and writes no `download.json`. A folder whose pinned files already match is skipped (`--force` downloads again).
- `backbones`: UTMOSv2 builds `facebook/wav2vec2-base` (transformers `from_pretrained`) and timm
  `tf_efficientnetv2_s.in21k_ft_in1k` (`pretrained=True`) BY REPO ID at construction; the fold checkpoint then
  replaces every weight, but offline construction needs both in the hub cache. Each repo is downloaded at its
  pinned commit into `models/metrics/hf_hub` (hub-cache layout), every pinned file is hashed (symlinks into
  `blobs/` resolved), and `models--<org>--<name>/refs/main` is written (atomically) with the pinned commit, because
  offline lookups by repo id resolve `refs/main`. The record is `models/metrics/hf_hub/backbones_download.json`.
- ECAPA's `classifier.ckpt`, `label_encoder.txt` and `mean_var_norm_emb.ckpt` are not needed for
  `encode_batch(normalize=False)` and are not downloaded.
- `verify_records(names, verify)` is called at every model load (eval.metrics54_models): with `verify` the pinned
  files are re-hashed, without it the recorded values are compared with the pins and the files must exist; both
  backbones must have `refs/main` == pin. It refuses to run the download under `HF_HUB_OFFLINE=1`.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from eval.common import REPO_ROOT, EvalError, atomic_write_text, log, read_json, sha256_file, utc_now, write_json
from eval.download import _pinned_ok, tree_sha256

PINS: dict[str, dict[str, Any]] = {
    "utmosv2": {                                     # local_dir download
        "repo": "sarulab-speech/UTMOSv2", "revision": "506474f2b33dc77c234d668cc419be1861899cad", "license": "MIT",
        "dir": "models/metrics/utmosv2",
        "allow_patterns": ["fold*_s42_best_model.pth", "README.md"],
        "sha256": {
            "fold0_s42_best_model.pth": "c8149d988e4bbf3f347e6966b5d769de347a5f8c59ffca1dc4bd4bf5b8585e57",
            "fold1_s42_best_model.pth": "b25a27b8ce23d722395f76a2fff7c259421950458ffb240066edd01d3f28cd1f",
            "fold2_s42_best_model.pth": "c0beedbbed7ceef760adc556b925bf760639f281b20f75103b23fcdbdc5568f2",
            "fold3_s42_best_model.pth": "ec4b56921617c762428195daef9449855798bfdd651c95933afa9a29212b8567",
            "fold4_s42_best_model.pth": "f5176ac65f92653a14b3aea1878575a44ebe94ff7eaac4e9057029c19f52c720",
            "README.md": "9b74dcbea00dd0da1aeef15522f8a9b6bb882dfbfeeeac078557fae82487c72d"}},   # folds 818 531 314 B
    "backbones": {                                   # HF hub-cache layout under models/metrics/hf_hub
        "cache_dir": "models/metrics/hf_hub",
        "repos": {
            "facebook/wav2vec2-base": {
                "revision": "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8", "license": "apache-2.0",
                "sha256": {"config.json": "4937977e24d12d1bba70cdce8709c3c04807a8e4ae8ddac4229c48c436ae99ae",
                           "preprocessor_config.json":
                               "b225d617c025463b9e157e06afea8b90dc7078fc70b013c533328423e0486b4a",
                           "pytorch_model.bin": "3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21"}},
            "timm/tf_efficientnetv2_s.in21k_ft_in1k": {
                "revision": "ea9abc143ea2b9d8e1ec1de277bce02149b9cf0e", "license": "apache-2.0",
                "sha256": {"model.safetensors": "6f1933fb6c0d760eae03863ad0110570393e16c0610f8fe94dc9f978e52ec59c",
                           "config.json": "dc47b5c54ec8021e3ef2e02972d8c80ba91ec2fa6bf6b8e76566bf1a4f398c23"}}}},
    "ecapa": {                                       # local_dir download
        "repo": "speechbrain/spkrec-ecapa-voxceleb", "revision": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
        "license": "apache-2.0", "dir": "models/metrics/ecapa",
        "allow_patterns": ["hyperparams.yaml", "embedding_model.ckpt", "config.json", "README.md"],
        "sha256": {"hyperparams.yaml": "6f78854fa04ba59e761437b76a2575d3aba5e5016de3e9b69f0c9a5077fb1a41",
                   "embedding_model.ckpt": "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2",
                   "config.json": "15ff7afad09adec0936c31493a7397c13f855914f4579a8393fe82649778a664",
                   "README.md": "00f58c3cbd7a7510de9374080da0e82a4c4e8f4df567f7338fe6efe108be705a"}},
}
CODE_PINS = {"utmosv2_commit": "cc2700db57bb83ee13dc31ebe1b868c254e15d09",
             "pyworld_sdist": "1b93e53cddb67a0e4faa34d6cf919ac6c662feb1c8c0ed901d71b595ab396aa3",
             "pysptk_sdist": "78b1c9338bf795a41cdc3ff03fcd4699c401c323f54630bb71a19710078d0b3f"}
WHAT = ("utmosv2", "backbones", "ecapa")
LOCAL = ("utmosv2", "ecapa")
BACKBONES_RECORD = "backbones_download.json"


def _versions() -> dict[str, Any]:
    out: dict[str, Any] = {"python": sys.version.split()[0]}
    try:
        import huggingface_hub

        out["huggingface_hub"] = huggingface_hub.__version__
    except ImportError:
        pass
    return out


def _refuse_offline() -> None:
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise EvalError("HF_HUB_OFFLINE=1 is set: run eval.metrics54_download on the login node with network access")


def repo_cache_dir(cache_dir: Path, repo: str) -> Path:
    """`<cache>/models--<org>--<name>` (the huggingface_hub cache layout)."""
    return Path(cache_dir) / ("models--" + repo.replace("/", "--"))


# --------------------------------------------------------------------------------------------- downloads

def download_local(name: str, root: Path = REPO_ROOT, *, force: bool = False,
                   snapshot: Callable[..., Any] | None = None) -> dict[str, Any]:
    """`utmosv2` / `ecapa` into their local folder (same procedure as eval.download.download_hf)."""
    if name not in LOCAL:
        raise EvalError(f"{name!r} is not a local-dir download ({', '.join(LOCAL)})")
    pin = PINS[name]
    dst = Path(root) / pin["dir"]
    if not force and (dst / "download.json").is_file():
        ok, _ = _pinned_ok(dst, pin)
        if ok:
            log(f"download {name}: {dst} already verified")
            return read_json(dst / "download.json")
    _refuse_offline()
    if snapshot is None:
        from huggingface_hub import snapshot_download as snapshot
    dst.mkdir(parents=True, exist_ok=True)
    log(f"download {name}: {pin['repo']}@{pin['revision'][:12]} -> {dst}")
    snapshot(repo_id=pin["repo"], revision=pin["revision"], local_dir=str(dst), allow_patterns=pin["allow_patterns"])
    files = tree_sha256(dst)
    unexpected = [f for f in files if not any(fnmatch.fnmatch(f, pat) for pat in pin["allow_patterns"])]
    ok, bad = _pinned_ok(dst, pin)
    if not ok:
        raise EvalError(f"download {name}: files missing or not matching the pinned sha256: {', '.join(bad)}")
    rec = {"name": name, "repo": pin["repo"], "revision": pin["revision"], "license": pin["license"],
           "allow_patterns": pin["allow_patterns"], "files": files, "pinned_sha256_ok": True,
           "unexpected_files": unexpected, "downloaded_at": utc_now(), "versions": _versions()}
    write_json(dst / "download.json", rec)
    log(f"download {name}: {len(files)} files verified ({sum(f['size'] for f in files.values()) / 2**30:.2f} GiB)")
    return rec


def _hash_pinned(base: Path, sha: dict[str, str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    files: dict[str, dict[str, Any]] = {}
    bad: list[str] = []
    for fname, want in sha.items():
        p = Path(base) / fname
        if not p.is_file():                         # follows symlinks into blobs/
            bad.append(fname)
            continue
        got = sha256_file(p)
        files[fname] = {"sha256": got, "size": p.stat().st_size}
        if got != want:
            bad.append(fname)
    return files, bad


def _backbones_ok(root: Path) -> bool:
    pin = PINS["backbones"]
    cache = Path(root) / pin["cache_dir"]
    for repo, rp in pin["repos"].items():
        rdir = repo_cache_dir(cache, repo)
        refs = rdir / "refs" / "main"
        if not refs.is_file() or refs.read_text(encoding="utf-8").strip() != rp["revision"]:
            return False
        _, bad = _hash_pinned(rdir / "snapshots" / rp["revision"], rp["sha256"])
        if bad:
            return False
    return True


def download_backbones(root: Path = REPO_ROOT, *, force: bool = False,
                       snapshot: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Both UTMOSv2 backbones into the hub cache at their pinned commits, with `refs/main` set to the pin."""
    pin = PINS["backbones"]
    cache = Path(root) / pin["cache_dir"]
    rec_path = cache / BACKBONES_RECORD
    if not force and rec_path.is_file() and _backbones_ok(root):
        log(f"download backbones: {cache} already verified")
        return read_json(rec_path)
    _refuse_offline()
    if snapshot is None:
        from huggingface_hub import snapshot_download as snapshot
    cache.mkdir(parents=True, exist_ok=True)
    repos: dict[str, Any] = {}
    for repo, rp in pin["repos"].items():
        log(f"download backbones: {repo}@{rp['revision'][:12]} -> {cache}")
        snap = snapshot(repo_id=repo, revision=rp["revision"], cache_dir=str(cache),
                        allow_patterns=sorted(rp["sha256"]))
        snap_dir = Path(snap) if snap else repo_cache_dir(cache, repo) / "snapshots" / rp["revision"]
        want_dir = repo_cache_dir(cache, repo) / "snapshots" / rp["revision"]
        if snap_dir.resolve() != want_dir.resolve():
            raise EvalError(f"download backbones: {repo} snapshot landed in {snap_dir}, expected {want_dir}")
        files, bad = _hash_pinned(want_dir, rp["sha256"])
        if bad:
            raise EvalError(f"download backbones: {repo} files missing or not matching the pinned sha256: "
                            f"{', '.join(bad)}")
        refs = repo_cache_dir(cache, repo) / "refs" / "main"
        atomic_write_text(refs, rp["revision"])           # offline lookups by repo id resolve refs/main
        repos[repo] = {"revision": rp["revision"], "license": rp["license"],
                       "snapshot": want_dir.relative_to(cache).as_posix(), "files": files, "refs_main": rp["revision"],
                       "pinned_sha256_ok": True}
    rec = {"name": "backbones", "cache_dir": pin["cache_dir"], "repos": repos, "downloaded_at": utc_now(),
           "versions": _versions()}
    write_json(rec_path, rec)
    log(f"download backbones: {sum(len(r['files']) for r in repos.values())} files verified")
    return rec


# --------------------------------------------------------------------------------------------- verification

def _verify_local(name: str, root: Path, verify: bool, files: Sequence[str] | None) -> dict[str, Any]:
    pin = PINS[name]
    d = Path(root) / pin["dir"]
    rec = read_json(d / "download.json", default=None)
    if not rec:
        raise EvalError(f"{d}: no download.json; run `python -m eval.metrics54_download --what {name}` on the login "
                        "node first")
    if rec.get("repo") != pin["repo"] or rec.get("revision") != pin["revision"]:
        raise EvalError(f"{d}: download.json is {rec.get('repo')}@{rec.get('revision')}, pinned "
                        f"{pin['repo']}@{pin['revision']}")
    recorded = {k: (v or {}).get("sha256") for k, v in (rec.get("files") or {}).items()}
    checked: dict[str, str] = {}
    for fname in sorted(files if files is not None else pin["sha256"]):
        want = pin["sha256"].get(fname)
        if want is None:
            raise EvalError(f"{name}: {fname} has no pin")
        path = d / fname
        if not path.is_file():
            raise EvalError(f"{d}: {fname} missing")
        got = sha256_file(path) if verify else recorded.get(fname)
        if got != want:
            raise EvalError(f"{d}/{fname}: sha256 {str(got)[:12]} != pinned {want[:12]}"
                            + ("" if verify else " (recorded in download.json)"))
        checked[fname] = want
    return {"repo": pin["repo"], "revision": pin["revision"], "sha256": checked, "rehashed": bool(verify)}


def _verify_backbones(root: Path, verify: bool) -> dict[str, Any]:
    pin = PINS["backbones"]
    cache = Path(root) / pin["cache_dir"]
    rec = read_json(cache / BACKBONES_RECORD, default=None)
    if not rec:
        raise EvalError(f"{cache}: no {BACKBONES_RECORD}; run `python -m eval.metrics54_download --what backbones` on "
                        "the login node first")
    out: dict[str, Any] = {}
    for repo, rp in pin["repos"].items():
        rrec = (rec.get("repos") or {}).get(repo) or {}
        if rrec.get("revision") != rp["revision"]:
            raise EvalError(f"{cache}: {repo} recorded at {rrec.get('revision')}, pinned {rp['revision']}")
        rdir = repo_cache_dir(cache, repo)
        refs = rdir / "refs" / "main"
        got_ref = refs.read_text(encoding="utf-8").strip() if refs.is_file() else None
        if got_ref != rp["revision"]:
            raise EvalError(f"{refs}: {got_ref} != pinned {rp['revision']} (offline loads by repo id would take "
                            "another commit); run the backbones download again")
        snap = rdir / "snapshots" / rp["revision"]
        recorded = {k: (v or {}).get("sha256") for k, v in (rrec.get("files") or {}).items()}
        for fname, want in rp["sha256"].items():
            path = snap / fname
            if not path.is_file():
                raise EvalError(f"{snap}: {fname} missing")
            got = sha256_file(path) if verify else recorded.get(fname)
            if got != want:
                raise EvalError(f"{snap}/{fname}: sha256 {str(got)[:12]} != pinned {want[:12]}")
        out[repo] = {"revision": rp["revision"], "sha256": dict(rp["sha256"])}
    return out


def verify_records(names: Sequence[str] = WHAT, verify: bool = True, root: Path = REPO_ROOT,
                   files: dict[str, Sequence[str]] | None = None) -> dict[str, Any]:
    """{name: identity} of the pinned downloads; raises EvalError on any mismatch (see the module docstring).

    `files` restricts the checked files of a local-dir download (e.g. only the folds a run uses)."""
    out: dict[str, Any] = {}
    for name in names:
        if name in LOCAL:
            out[name] = _verify_local(name, Path(root), verify, (files or {}).get(name))
        elif name == "backbones":
            out[name] = _verify_backbones(Path(root), verify)
        else:
            raise EvalError(f"unknown download {name!r}")
    return out


def verify_file(name: str, fname: str, root: Path = REPO_ROOT, verify: bool = True) -> str:
    """sha256 of one pinned file of a local-dir download (re-hashed with `verify`), checked against its pin."""
    return _verify_local(name, Path(root), verify, [fname])["sha256"][fname]


# --------------------------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m eval.metrics54_download", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", nargs="+", choices=WHAT, default=list(WHAT))
    ap.add_argument("--force", action="store_true", help="download again although the pinned files match")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        for name in args.what:
            if name == "backbones":
                download_backbones(REPO_ROOT, force=args.force)
            else:
                download_local(name, REPO_ROOT, force=args.force)
    except EvalError as e:
        log(f"ERROR: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
