"""envs/trackc/omnivoice: pinned requirements, the hash-pinned omnivoice wheel, the setup script's safety flags and
syntax, and the check-env helpers (generation-config comparison, installed files against the wheel RECORD)."""

from __future__ import annotations

import base64
import hashlib
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.m4_matcha.common import RecipeError  # noqa: E402
from recipes.trackc import envcheck as EC  # noqa: E402
from recipes.trackc import pins  # noqa: E402
from recipes.trackc.testing import FakeGenConfig  # noqa: E402

ENV = ROOT / "envs" / "trackc" / "omnivoice"


def _requirements() -> dict[str, str]:
    out = {}
    for line in (ENV / "requirements.in").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            m = re.match(r"^([A-Za-z0-9_.-]+)==([0-9][^\s]*)$", line)
            assert m, f"not ==-pinned: {line!r}"
            out[m.group(1).lower()] = m.group(2)
    return out


def test_requirements_are_pinned_and_match_the_design():
    req = _requirements()
    assert req["torch"] == "2.14.1" and req["torchaudio"] == "2.11.1"
    assert req["transformers"] == pins.TRANSFORMERS_VERSION == "5.21.0"
    assert req["accelerate"] == "1.13.0" and req["pydub"] == "0.25.1" and req["huggingface-hub"] == "2.5.0"
    for name in ("gradio", "tensorboardx", "webdataset", "librosa", "omnivoice"):
        assert name not in req                                # demo / training only; omnivoice comes from the wheel
    eval_lock = {}
    for line in (ROOT / "envs" / "eval" / "requirements.lock").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith("#"):
            k, v = line.split("==", 1)
            eval_lock[k.strip().lower()] = v.strip()
    for name in ("transformers", "huggingface-hub", "tokenizers", "safetensors", "numpy", "soundfile", "soxr",
                 "pyloudnorm", "pytest"):
        assert req[name] == eval_lock[name], name             # the same versions as the proven eval env


def test_wheel_hash_file():
    lines = [ln for ln in (ENV / "omnivoice.hashes.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines == [f"omnivoice=={pins.OMNIVOICE_CODE['version']} --hash=sha256:{pins.OMNIVOICE_CODE['wheel_sha256']}"]


def test_setup_script_flags():
    text = (ENV / "setup_env.sh").read_text(encoding="utf-8")
    assert "\r" not in text and text.startswith("#!/usr/bin/env bash")
    assert "set -euo pipefail" in text
    assert "--no-deps --require-hashes" in text and "omnivoice.hashes.txt" in text
    assert "--index-url \"$TORCH_INDEX\" \"torch==2.14.1\" \"torchaudio==2.11.1\"" in text
    assert 'assert torch.__version__ == "2.14.1+cu132"' in text
    assert 'transformers.__version__ == os.environ["TRANSFORMERS_PIN"]' in text
    assert "-m recipes.trackc.run check-env" in text and "HF_HUB_OFFLINE=1" in text
    assert "requirements.lock" in text and "tests/test_trackc_*.py" in text
    assert "-p 3.12" in text and "OMP_NUM_THREADS" in text
    code = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    for forbidden in ("sbatch", "srun", "hf_hub_download", "snapshot_download", "recipes.trackc.run download"):
        assert forbidden not in code                          # no weights and no Slurm in the env setup


def test_setup_script_syntax():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    res = subprocess.run([bash, "-n", str(ENV / "setup_env.sh")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_gen_config_comparison():
    assert EC.gen_config_mismatches(FakeGenConfig) == {}

    @dataclass
    class Changed(FakeGenConfig):
        num_step: int = 16
        extra: bool = False

    diff = EC.gen_config_mismatches(Changed)
    assert set(diff) == {"num_step", "extra"} and diff["num_step"] == [16, 32]

    @dataclass
    class IntScale(FakeGenConfig):
        guidance_scale: int = 2                               # same value, other type: a difference

    assert set(EC.gen_config_mismatches(IntScale)) == {"guidance_scale"}


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def test_installed_files_are_checked_against_record(tmp_path):
    site = tmp_path / "site"
    files = {"omnivoice/__init__.py": b"x = 1\n", "omnivoice/models/omnivoice.py": b"class OmniVoice: pass\n"}
    for name, data in files.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_bytes(data)
    di = site / pins.OMNIVOICE_RECORD["dist_info"]
    di.mkdir(parents=True)
    rows = [f"{n},sha256={_b64(d)},{len(d)}" for n, d in files.items()]
    rows += ["omnivoice/__pycache__/x.cpython-312.pyc,,", f"{di.name}/RECORD,,"]
    (di / "RECORD").write_text("\n".join(rows) + "\n", encoding="utf-8")
    res = EC.verify_record(site)
    assert res["files"] == 2 and res["modified_files"] == [] and res["record_matches_pin"] is False   # not the wheel
    (site / "omnivoice" / "__init__.py").write_bytes(b"x = 2\n")
    assert EC.verify_record(site)["modified_files"] == ["omnivoice/__init__.py"]
    with pytest.raises(RecipeError):
        EC.verify_record(tmp_path / "nowhere")
