"""eval.metrics54_download with a fake snapshot_download: pins, records, the hub-cache layout and refs/main."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import metrics54_download as DL  # noqa: E402
from eval.common import EvalError  # noqa: E402

FILES = {"fold0_s42_best_model.pth": b"w0" * 7, "fold1_s42_best_model.pth": b"w1" * 7, "README.md": b"card"}
BB = {"org/ssl": {"config.json": b"{}", "pytorch_model.bin": b"ssl weights"},
      "timm/cnn": {"model.safetensors": b"cnn weights", "config.json": b"{\"a\": 1}"}}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture()
def pins(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    local = dict(DL.PINS["utmosv2"], sha256={k: _sha(v) for k, v in FILES.items()})
    bb = {"cache_dir": "models/metrics/hf_hub",
          "repos": {repo: {"revision": f"{k + 1:040x}", "license": "apache-2.0",
                           "sha256": {f: _sha(v) for f, v in files.items()}} for k, (repo, files) in
                    enumerate(BB.items())}}
    monkeypatch.setitem(DL.PINS, "utmosv2", local)
    monkeypatch.setitem(DL.PINS, "backbones", bb)
    return local, bb


def fake_local(calls, files=FILES):
    def snap(repo_id, revision, local_dir, allow_patterns):
        calls.append((repo_id, revision, tuple(allow_patterns)))
        d = Path(local_dir)
        for k, v in files.items():
            (d / k).write_bytes(v)
        (d / ".cache").mkdir(exist_ok=True)
        (d / ".cache" / "meta").write_text("hub metadata")
    return snap


def test_local_download_verifies_records_skips_and_forces(tmp_path, pins):
    calls: list = []
    rec = DL.download_local("utmosv2", tmp_path, snapshot=fake_local(calls))
    pin = pins[0]
    assert calls == [(pin["repo"], pin["revision"], tuple(pin["allow_patterns"]))]
    assert set(rec["files"]) == set(FILES) and rec["pinned_sha256_ok"] and rec["license"] == "MIT"
    on_disk = json.loads((tmp_path / pin["dir"] / "download.json").read_text())
    assert on_disk["revision"] == pin["revision"]
    DL.download_local("utmosv2", tmp_path, snapshot=fake_local(calls))
    assert len(calls) == 1                                       # verified: no second download
    DL.download_local("utmosv2", tmp_path, force=True, snapshot=fake_local(calls))
    assert len(calls) == 2
    v = DL.verify_records(["utmosv2"], verify=True, root=tmp_path)["utmosv2"]
    assert v["rehashed"] and v["sha256"] == pin["sha256"]
    assert DL.verify_file("utmosv2", "fold1_s42_best_model.pth", tmp_path) == pin["sha256"]["fold1_s42_best_model.pth"]
    (tmp_path / pin["dir"] / "fold1_s42_best_model.pth").write_bytes(b"tampered")
    with pytest.raises(EvalError, match="pinned"):
        DL.verify_file("utmosv2", "fold1_s42_best_model.pth", tmp_path, verify=True)
    assert DL.verify_file("utmosv2", "fold0_s42_best_model.pth", tmp_path, verify=True)   # other files still fine
    DL.verify_records(["utmosv2"], verify=False, root=tmp_path)    # recorded values only: passes
    (tmp_path / pin["dir"] / "fold1_s42_best_model.pth").unlink()
    with pytest.raises(EvalError, match="missing"):
        DL.verify_records(["utmosv2"], verify=False, root=tmp_path)


def test_mismatch_writes_no_record_and_offline_refuses(tmp_path, pins, monkeypatch):
    bad = dict(FILES, **{"README.md": b"another card"})
    with pytest.raises(EvalError, match="README.md"):
        DL.download_local("utmosv2", tmp_path, snapshot=fake_local([], bad))
    assert not (tmp_path / pins[0]["dir"] / "download.json").exists()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(EvalError, match="HF_HUB_OFFLINE"):
        DL.download_local("utmosv2", tmp_path / "other", snapshot=fake_local([]))
    with pytest.raises(EvalError, match="HF_HUB_OFFLINE"):
        DL.download_backbones(tmp_path / "other", snapshot=lambda **kw: None)
    with pytest.raises(EvalError, match="no download.json"):
        DL.verify_records(["ecapa"], root=tmp_path / "other")


def fake_hub(calls):
    def snap(repo_id, revision, cache_dir, allow_patterns):
        calls.append((repo_id, revision, tuple(allow_patterns)))
        d = DL.repo_cache_dir(Path(cache_dir), repo_id) / "snapshots" / revision
        d.mkdir(parents=True, exist_ok=True)
        for k, v in BB[repo_id].items():
            (d / k).write_bytes(v)                       # plain files (the real hub links into blobs/)
        return str(d)
    return snap


def test_backbones_hub_cache_refs_main_and_verification(tmp_path, pins):
    bb = pins[1]
    calls: list = []
    rec = DL.download_backbones(tmp_path, snapshot=fake_hub(calls))
    assert [c[0] for c in calls] == list(BB) and all(c[1] == bb["repos"][c[0]]["revision"] for c in calls)
    cache = tmp_path / bb["cache_dir"]
    for repo, rp in bb["repos"].items():
        refs = DL.repo_cache_dir(cache, repo) / "refs" / "main"
        assert refs.read_text() == rp["revision"]
        assert rec["repos"][repo]["files"]["config.json"]["sha256"] == rp["sha256"]["config.json"]
    assert not list(cache.rglob("*.tmp*"))                      # refs/main written atomically
    assert (cache / DL.BACKBONES_RECORD).is_file()
    DL.download_backbones(tmp_path, snapshot=fake_hub(calls))
    assert len(calls) == 2                                        # verified: skipped
    v = DL.verify_records(["backbones"], verify=True, root=tmp_path)["backbones"]
    assert set(v) == set(BB) and v["org/ssl"]["revision"] == bb["repos"]["org/ssl"]["revision"]
    refs = DL.repo_cache_dir(cache, "org/ssl") / "refs" / "main"
    refs.write_text("f" * 40)
    with pytest.raises(EvalError, match="refs"):
        DL.verify_records(["backbones"], verify=False, root=tmp_path)
    refs.write_text(bb["repos"]["org/ssl"]["revision"])
    snap = DL.repo_cache_dir(cache, "timm/cnn") / "snapshots" / bb["repos"]["timm/cnn"]["revision"]
    (snap / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(EvalError, match="pinned"):
        DL.verify_records(["backbones"], verify=True, root=tmp_path)
    DL.verify_records(["backbones"], verify=False, root=tmp_path)  # recorded values still match the pins


def _notes_fold_pins() -> dict[str, str]:
    text = (ROOT / "docs" / "research" / "eval_notes.md").read_text(encoding="utf-8")
    sec = text.split("## 5. UTMOSv2", 1)[1].split("\n## ", 1)[0]
    return {f"{m.group(1)}_best_model.pth": m.group(2)
            for m in re.finditer(r"\|\s*(fold\d_s42)\s*\|\s*`([0-9a-f]{64})`\s*\|", sec)}


def test_pin_sanity_and_agreement_with_the_research_notes():
    hexre = re.compile(r"^[0-9a-f]{64}$")
    revre = re.compile(r"^[0-9a-f]{40}$")
    for name in ("utmosv2", "ecapa"):
        pin = DL.PINS[name]
        assert revre.match(pin["revision"]) and all(hexre.match(v) for v in pin["sha256"].values())
        # every pinned file is matched by the download patterns
        assert all(any(fnmatch.fnmatch(f, p) for p in pin["allow_patterns"]) for f in pin["sha256"])
    for repo, rp in DL.PINS["backbones"]["repos"].items():
        assert revre.match(rp["revision"]) and all(hexre.match(v) for v in rp["sha256"].values()), repo
    assert all(hexre.match(v) for v in DL.CODE_PINS.values() if len(v) == 64)
    assert revre.match(DL.CODE_PINS["utmosv2_commit"])
    notes = _notes_fold_pins()
    assert len(notes) == 5
    assert notes == {k: v for k, v in DL.PINS["utmosv2"]["sha256"].items() if k.startswith("fold")}
    text = (ROOT / "docs" / "research" / "eval_notes.md").read_text(encoding="utf-8")
    assert DL.PINS["utmosv2"]["revision"] in text and DL.CODE_PINS["utmosv2_commit"] in text
    for repo, rp in DL.PINS["backbones"]["repos"].items():
        assert rp["revision"] in text, repo
    w2v = DL.PINS["backbones"]["repos"]["facebook/wav2vec2-base"]["sha256"]["pytorch_model.bin"]
    eff = DL.PINS["backbones"]["repos"]["timm/tf_efficientnetv2_s.in21k_ft_in1k"]["sha256"]["model.safetensors"]
    assert w2v in text and eff in text
