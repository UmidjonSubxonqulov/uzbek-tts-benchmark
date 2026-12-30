"""eval/perf54_laptop.py (D-055) without a GPU: cluster paths in synth.json become repo-relative, and the table
marks systems without a record as not measured and carries the record hash."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import perf54_laptop as L  # noqa: E402


def test_repo_relative_strips_cluster_prefix_recursively():
    x = {
        "ckpt": "/home/u/proj/uzbek-tts-benchmark/experiments/m4/checkpoints/step=1.ckpt",
        "list": ["/home/u/proj/uzbek-tts-benchmark/models/f5/vocab.txt", "relative/path.txt", 3],
        "nested": {"keep": "C:/not/cluster", "abs_other": "/opt/other/file"},
    }
    y = L.repo_relative(x)
    assert y["ckpt"] == "experiments/m4/checkpoints/step=1.ckpt"
    assert y["list"] == ["models/f5/vocab.txt", "relative/path.txt", 3]
    assert y["nested"] == {"keep": "C:/not/cluster", "abs_other": "/opt/other/file"}


def test_build_table_marks_missing_and_hashes_records(tmp_path: Path):
    system = L.SYSTEMS[0]
    rec_dir = tmp_path / L.OUT_ROOT / system
    rec_dir.mkdir(parents=True)
    record = {"group": "vits", "status": "ok", "n_measured": 11, "passes": 3,
              "timing": {"rtf_median": 0.01}, "vram_peak_alloc_gib": 0.44,
              "params": {"total": 36285936, "inference_with_prompt": 28285915},
              "adapter": {"dtype": "float32"}, "env": {"torch": "x"}, "host": {"gpu": "y"},
              "controls": {"clean_gpu_monitor": False}}
    (rec_dir / "cuda.json").write_text(json.dumps(record), encoding="utf-8")
    t = L.build_table(root=tmp_path)
    assert t["decision"] == "D-055" and "uncontrolled" in t["note"]
    assert len(t["rows"]) == 2 * len(L.SYSTEMS)
    measured = [r for r in t["rows"] if r.get("status") == "ok"]
    assert len(measured) == 1 and measured[0]["system"] == system and measured[0]["device"] == "cuda"
    assert measured[0]["params_total"] == 36285936 and len(measured[0]["record_sha256"]) == 64
    assert sum(r["status"] == "not_measured" for r in t["rows"]) == 2 * len(L.SYSTEMS) - 1
    assert t["controls"] == {"clean_gpu_monitor": False}
