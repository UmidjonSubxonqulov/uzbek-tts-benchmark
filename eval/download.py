"""Pinned judge weights into models/eval/<name>/ (run ONCE on the cluster LOGIN node; needs network, no GPU).

    python -m eval.download --what gigaam navai core_char [--force] [--asr-src <ASR run dir>]

| name | source | revision / identity | folder |
|---|---|---|---|
| gigaam | HF ai-sage/GigaAM-Multilingual (branch large_ctc), MIT | 3905cd51c3ed4e88c8edf33f3302969ba480a327 | models/eval/gigaam |
| navai | HF navai-uz/whisper-medium-uzbek, Apache-2.0 | 9c67dea55c8ac11f237d60ca0c32e5dc5a8c3de5 | models/eval/navai |
| core_char | copy of $ASR_ROOT/experiments/core_char_s1 (read only) | best_model.pt sha256 1c9f43a2... | models/eval/core_char |

- HF repos: `huggingface_hub.snapshot_download(repo, revision=<commit>, local_dir=..., allow_patterns=...)`, then the
  sha256 of every file is computed; the pinned ones (`PINS`, from docs/research/eval_notes.md) must match, else the
  command fails and writes no download.json. A folder whose pinned files already match is not downloaded again
  (`--force` re-downloads).
- core_char: like `prep.feruza --steps copy_asr` for LARGE (same helpers): best.json, run_manifest.json, run.yaml,
  done.json, best_model.pt (sha256 checked against best.json AND the pinned CORE sha256), the run's tokenizer/
  (folder sha256 checked against run_manifest.json and the pin) and the XLS-R encoder config.json from the ASR
  project's HF cache (or, same revision 1a640f32..., from models/asr/large_char_s1/encoder/config.json), checked
  against its pinned sha256 0bffa0d0... (the judge checks it again at every load).
  Nothing is ever written into the ASR project. $ASR_ROOT is the environment variable UZTTS_ASR_ROOT (no default);
  `--asr-src` names the CORE char run folder directly.
- Every folder gets `download.json`: source, revision, sha256 and size of every file, UTC time, tool versions.
D-018: run it as one background process with a log, e.g.
    nohup envs/eval/.venv/bin/python -m eval.download --what gigaam navai core_char > logs/eval_download.log 2>&1 &
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval.common import CLUSTER_ASR_ROOT, REPO_ROOT, EvalError, log, read_json, sha256_file, utc_now, write_json

PINS: dict[str, dict[str, Any]] = {
    "gigaam": {
        "repo": "ai-sage/GigaAM-Multilingual",
        "revision": "3905cd51c3ed4e88c8edf33f3302969ba480a327",          # branch large_ctc, "large_ctc variant"
        "dir": "models/eval/gigaam",
        "license": "MIT",
        "allow_patterns": ["config.json", "modeling_gigaam.py", "pytorch_model.bin", "README.md"],
        "sha256": {
            "config.json": "5ea1089c77b60e094352d7fb7bfb6580906b380c4dc7053edb4f7f0a1f59c172",
            "modeling_gigaam.py": "6d02e640fbb5738ab11c030520a68654ef32f4ff363723db10534cf8b5d5c0e7",
            "pytorch_model.bin": "c3fabefb50b41f08f4d7ad44e02c26c37d242882704cdcca2ebd98e45eff73d1",
            "README.md": "097997908f232ec01f47f5155a462ad0b5aa9f1383594827903f46290e6b57bc",
        },
    },
    "navai": {
        "repo": "navai-uz/whisper-medium-uzbek",
        "revision": "9c67dea55c8ac11f237d60ca0c32e5dc5a8c3de5",          # weights from a4082b92 (2026-07-18)
        "dir": "models/eval/navai",
        "license": "Apache-2.0",
        "allow_patterns": ["*.json", "*.txt", "model.safetensors", "LICENSE", "NOTICE", "README.md"],
        "sha256": {
            "model.safetensors": "8272ea94d51a470d9b0a7d93747085b1fe34285001860125202c1b4885e2b14c",
            "config.json": "b371321913a53baf135f0c4ea722abc4b85544d2c0e56b0722883a48ff84f834",
            "generation_config.json": "609d284301fe75b3034e986245521d820d3f71f6382eb36e7858a4ce5345fd30",
            "preprocessor_config.json": "994838f1fa6462c8b9b3c90edada831f11f3dd8b4664634e18f4694d005c9dbf",
            "special_tokens_map.json": "e67ae3a0aaa99abcd9f187138e12db1f65c16a14761c50ef10eef2c174a7a691",
            "LICENSE": "e4141598cf0d80d69d0d8ee3db927b7fefbf95a3605e17d4cfcb2052100de3ee",
            "NOTICE": "8de8129806d2ff4ec8db27a2dc9c8b5ced27e5a9b9c473fdaa8df7e5d07c26f7",
            "README.md": "aaff04b4069d6db9027ef78cebf67d8a5862599a192e5497c0b7a78310e83e7c",
        },
        # tokenizer files (vocab.json, merges.txt, tokenizer_config.json, added_tokens.json, normalizer.json) are
        # not pinned by the research notes: their sha256 is recorded in download.json at download time.
        "required": ["vocab.json", "merges.txt", "tokenizer_config.json"],
    },
}
CORE = {
    "dir": "models/eval/core_char",
    "src": f"{CLUSTER_ASR_ROOT}/experiments/core_char_s1" if CLUSTER_ASR_ROOT else "",
    "best_model_sha256": "1c9f43a2c384b24ca7397dbe24d9751159850ba7256b1774889f7856a6a0c609",
    "tokenizer_sha256": "6012a525341d2ecf0c27001e2acfdc6bd9ab4d364edb4e3237c4515993261c1c",
    "encoder_revision": "1a640f32ac3e39899438a2931f9924c02f080a54",
    # XLS-R config.json at that revision (docs/research/eval_notes.md; the laptop ASR HF cache has the same bytes)
    "encoder_config_sha256": "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac",
}
WHAT = ("gigaam", "navai", "core_char")


def _versions() -> dict[str, Any]:
    out: dict[str, Any] = {"python": sys.version.split()[0]}
    try:
        import huggingface_hub

        out["huggingface_hub"] = huggingface_hub.__version__
    except ImportError:
        pass
    return out


def tree_sha256(base: Path) -> dict[str, dict[str, Any]]:
    """sha256 and size of every file under `base` (POSIX relative paths), without hub metadata (`.cache/`) and
    without our own download.json."""
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(Path(base).rglob("*")):
        if not p.is_file():
            continue
        relp = p.relative_to(base).as_posix()
        if relp.startswith(".cache/") or relp == "download.json" or ".partial" in p.name:
            continue
        out[relp] = {"sha256": sha256_file(p), "size": p.stat().st_size}
    return out


def _pinned_ok(dst: Path, pin: dict[str, Any]) -> tuple[bool, list[str]]:
    bad = []
    for fname, want in pin["sha256"].items():
        p = dst / fname
        if not p.is_file() or sha256_file(p) != want:
            bad.append(fname)
    for fname in pin.get("required", []):
        if not (dst / fname).is_file():
            bad.append(fname)
    return not bad, bad


def download_hf(name: str, root: Path = REPO_ROOT, *, force: bool = False,
                snapshot: Callable[..., Any] | None = None) -> dict[str, Any]:
    pin = PINS[name]
    dst = Path(root) / pin["dir"]
    if not force and (dst / "download.json").is_file():
        ok, _ = _pinned_ok(dst, pin)
        if ok:
            log(f"download {name}: {dst} already verified")
            return read_json(dst / "download.json")
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise EvalError("HF_HUB_OFFLINE=1 is set: run eval.download on the login node with network access")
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


def copy_core_char(root: Path = REPO_ROOT, src: Path | None = None, *, asr_hf_home: Path | None = None,
                   large_dir: Path | None = None) -> dict[str, Any]:
    """CORE char run -> models/eval/core_char (read-only source; sha256-verified, see the module docstring)."""
    from prep.common import PrepError
    from prep.feruza import _copy_verified, encoder_config_source, hf_home_candidates
    from third_party.asr_ctc.units import dir_sha256

    if not (src or CORE["src"]):
        raise EvalError("CORE char run folder unknown: pass --asr-src or set the environment variable UZTTS_ASR_ROOT")
    src = Path(src or CORE["src"])
    dst = Path(root) / CORE["dir"]
    for fname in ("best.json", "run_manifest.json", "best_model.pt"):
        if not (src / fname).is_file():
            raise EvalError(f"CORE run file missing: {src / fname}")
    best = read_json(src / "best.json")
    manifest = read_json(src / "run_manifest.json")
    if best.get("sha256") != CORE["best_model_sha256"]:
        raise EvalError(f"{src}/best.json sha256 {str(best.get('sha256'))[:12]} != pinned CORE "
                        f"{CORE['best_model_sha256'][:12]}")
    tok = manifest.get("tokenizer") or {}
    if tok.get("sha256") != CORE["tokenizer_sha256"] or int(tok.get("vocab_size") or 0) != 29:
        raise EvalError(f"{src}/run_manifest.json tokenizer {str(tok.get('sha256'))[:12]} / vocab "
                        f"{tok.get('vocab_size')} != pinned CORE tokenizer (29 tokens)")
    settings = (manifest.get("config") or {}).get("model") or {}
    if settings.get("encoder_revision") != CORE["encoder_revision"]:
        raise EvalError(f"CORE encoder revision {settings.get('encoder_revision')} != {CORE['encoder_revision']}")
    copied: dict[str, str] = {}
    try:
        for fname in ("best.json", "run_manifest.json", "run.yaml", "done.json"):
            if (src / fname).is_file():
                copied[fname] = _copy_verified(src / fname, dst / fname)
        log(f"download core_char: copying best_model.pt ({best.get('size', 0) / 2**20:.0f} MiB)")
        copied["best_model.pt"] = _copy_verified(src / "best_model.pt", dst / "best_model.pt", str(best["sha256"]))
        tok_src = src / "tokenizer"
        if not tok_src.is_dir() and tok.get("dir"):
            tok_src = src.parent.parent / tok["dir"]
        if not tok_src.is_dir() or dir_sha256(tok_src) != tok["sha256"]:
            raise EvalError(f"CORE tokenizer folder {tok_src} missing or not matching run_manifest.json")
        tok_dst = dst / "tokenizer"
        if tok_dst.is_dir():
            for extra in [p for p in tok_dst.rglob("*") if p.is_file()
                          and not (tok_src / p.relative_to(tok_dst)).is_file()]:
                extra.unlink()                         # a stale extra file would spoil the folder hash
        for f in sorted(p for p in tok_src.rglob("*") if p.is_file()):
            relp = f.relative_to(tok_src)
            copied[f"tokenizer/{relp.as_posix()}"] = _copy_verified(f, tok_dst / relp)
        if dir_sha256(tok_dst) != tok["sha256"]:
            raise EvalError("copied CORE tokenizer/ does not match run_manifest.json")
        enc_src: Path | None = None
        try:
            enc_src = encoder_config_source(manifest, hf_home_candidates(manifest, src.parent.parent, asr_hf_home))
        except PrepError:
            large = Path(large_dir or Path(root) / "models" / "asr" / "large_char_s1")
            lm = read_json(large / "run_manifest.json", default={}) or {}
            lrev = ((lm.get("config") or {}).get("model") or {}).get("encoder_revision")
            if lrev == CORE["encoder_revision"] and (large / "encoder" / "config.json").is_file():
                enc_src = large / "encoder" / "config.json"
        if enc_src is None:
            raise EvalError("XLS-R encoder config.json not found in the ASR HF cache nor in "
                            "models/asr/large_char_s1/encoder (pass --asr-hf-home)")
        copied["encoder/config.json"] = _copy_verified(enc_src, dst / "encoder" / "config.json",
                                                       CORE["encoder_config_sha256"])
    except PrepError as err:
        raise EvalError(f"download core_char: {err}") from None
    rec = {"name": "core_char", "source": str(src), "revision": f"best_model.pt sha256 {best['sha256']}",
           "best_step": best.get("step"), "best_model_sha256": copied["best_model.pt"],
           "tokenizer_sha256": tok["sha256"], "encoder_revision": CORE["encoder_revision"],
           "encoder_config_source": str(enc_src), "files": {k: {"sha256": v} for k, v in copied.items()},
           "copied_at": utc_now(), "versions": _versions()}
    write_json(dst / "download.json", rec)
    log(f"download core_char: {len(copied)} files verified in {dst}")
    return rec


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m eval.download", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", nargs="+", choices=WHAT, default=list(WHAT))
    ap.add_argument("--force", action="store_true", help="download again although the pinned files match")
    ap.add_argument("--asr-src", default=None,
                    help="CORE char run folder (default: $UZTTS_ASR_ROOT/experiments/core_char_s1)")
    ap.add_argument("--asr-hf-home", default=None, help="the ASR project's HF_HOME (default: from run_manifest)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        for name in args.what:
            if name == "core_char":
                copy_core_char(REPO_ROOT, Path(args.asr_src) if args.asr_src else None,
                               asr_hf_home=Path(args.asr_hf_home) if args.asr_hf_home else None)
            else:
                download_hf(name, REPO_ROOT, force=args.force)
    except EvalError as e:
        log(f"ERROR: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
