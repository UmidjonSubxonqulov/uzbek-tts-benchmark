"""recipes/trackc/download.py with a fake hf_hub_download: refusals (Windows, offline), token=False and the pinned
revision, size / sha256 verification with removal of a bad file, download.json, and skipping correct files."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.m4_matcha.common import RecipeError  # noqa: E402
from recipes.trackc import download as D  # noqa: E402
from recipes.trackc import pins  # noqa: E402

CONTENT = {"model.safetensors": b"fake weights\n", "vocab.txt": b" \r\na\r\n", "README.md": b"license: test\n"}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HOME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")


def _spec(root: Path, content=CONTENT) -> dict:
    files = {n: (len(b), hashlib.sha256(b).hexdigest()) for n, b in content.items()}
    return {"repo": pins.F5UZ_REPO, "revision": pins.F5UZ_REVISION, "files": files, "dir": pins.F5UZ_DIR,
            "download_json": pins.DOWNLOAD_JSON["f5uz"], "licence": pins.F5UZ_LICENCE,
            "licence_evidence": {"file": "README.md", "sha256": files["README.md"][1]}, "big": ("model.safetensors",)}


class FakeHub:
    def __init__(self, serve=CONTENT):
        self.serve = serve
        self.calls = []

    def __call__(self, *, repo_id, filename, revision, local_dir, token):
        self.calls.append({"repo_id": repo_id, "filename": filename, "revision": revision, "token": token})
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.serve[filename])
        return str(p)


def test_refused_on_windows_and_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(RecipeError, match="login node"):
        D.download("f5uz", tmp_path, hub_download=FakeHub(), spec=_spec(tmp_path))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RecipeError, match="HF_HUB_OFFLINE"):
        D.download("f5uz", tmp_path, hub_download=FakeHub(), spec=_spec(tmp_path))
    assert not (tmp_path / pins.F5UZ_DIR).exists()


def test_verified_download_writes_download_json(tmp_path):
    hub = FakeHub()
    rec = D.download("f5uz", tmp_path, hub_download=hub, spec=_spec(tmp_path))
    assert [c["filename"] for c in hub.calls] == list(CONTENT)
    assert all(c["token"] is False and c["revision"] == pins.F5UZ_REVISION and c["repo_id"] == pins.F5UZ_REPO
               for c in hub.calls)
    on_disk = json.loads((tmp_path / pins.DOWNLOAD_JSON["f5uz"]).read_text(encoding="utf-8"))
    assert on_disk["repo"] == pins.F5UZ_REPO and on_disk["revision"] == pins.F5UZ_REVISION
    assert set(on_disk["files"]) == set(CONTENT) and on_disk["licence"] == pins.F5UZ_LICENCE
    assert on_disk["files"]["README.md"]["sha256"] == hashlib.sha256(CONTENT["README.md"]).hexdigest()
    assert set(on_disk["tool_sha256"]) == {"recipes/trackc/download.py", "recipes/trackc/pins.py"}
    assert rec["licence_evidence"]["file"] == "README.md" and on_disk["downloaded_at"]
    import os

    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1" and os.environ["HF_HOME"] == str(tmp_path / ".cache" / "hf")
    hub2 = FakeHub()
    rec2 = D.download("f5uz", tmp_path, hub_download=hub2, spec=_spec(tmp_path))
    assert hub2.calls == [] and {v["source"] for v in rec2["files"].values()} == {"existing file"}
    hub3 = FakeHub()
    D.download("f5uz", tmp_path, hub_download=hub3, spec=_spec(tmp_path), force=True)
    assert len(hub3.calls) == 3


def test_a_wrong_file_is_removed_and_no_download_json_is_written(tmp_path):
    bad = dict(CONTENT)
    bad["model.safetensors"] = b"fake weightX\n"              # same size, other sha256
    with pytest.raises(RecipeError, match="file removed"):
        D.download("f5uz", tmp_path, hub_download=FakeHub(bad), spec=_spec(tmp_path))
    assert not (tmp_path / pins.F5UZ_DIR / "model.safetensors").exists()
    assert not (tmp_path / pins.DOWNLOAD_JSON["f5uz"]).exists()


def test_the_real_specs_are_complete():
    for model in ("omnivoice", "f5uz"):
        spec = pins.model_spec(model)
        assert spec["licence_evidence"]["sha256"] == spec["files"][spec["licence_evidence"]["file"]][1]
        assert str(spec["dir"]).startswith(str(pins.MODELS_ROOT))
        assert spec["download_json"].parent == spec["dir"].parent
    with pytest.raises(RecipeError):
        D.download("mms", Path("unused"), hub_download=FakeHub())
