"""eval/perf54.py (R3, D-053) without a GPU and without the recipe packages: the system registry against the PREREG
5.4 tables, the frozen sentence-list rule (eval/README.md R3), thread pinning, the nvidia-smi monitor, parameter
counting, the measurement loop with a tiny torch model (timing records, eval check, no text in the output,
contamination policy), the OmniVoice adapter with the Track C fake model, the queue plan and the table."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import perf54 as P  # noqa: E402
from recipes.m4_matcha.synth import utterance_seed  # noqa: E402

SENTINEL = "qzsentinelqz"
REAL_PIN = P.pin_threads
SYSTEM = "m3_vits_scratch_s1"


@pytest.fixture(autouse=True)
def _restore_env():
    env, threads = dict(os.environ), torch.get_num_threads()
    yield
    os.environ.clear()
    os.environ.update(env)
    torch.set_num_threads(threads)


# --------------------------------------------------------------------------------------------- fixtures

def write_tts_eval(root: Path, per_cat: int = 12, cats=("c01_okina", "c02_tutuq")) -> list[dict]:
    rows = []
    for c in cats:
        for i in range(1, per_cat + 1):
            rows.append({"id": f"tse_{c}_{i:03d}", "category": c, "text_norm": f"salom {SENTINEL} {'a' * i} dunyo."})
    path = root / P.TTS_EVAL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def write_eval_dir(root: Path, system: str, ids, failures=None, model="vits", sha=None, wave_fn=None) -> Path:
    d = root / P.SYSTEMS[system]["eval_dir"]
    d.mkdir(parents=True, exist_ok=True)
    for uid in ids:
        audio = wave_fn(uid) if wave_fn else np.zeros(1600, dtype=np.float32)
        sf.write(str(d / f"{uid}.wav"), np.clip(audio, -1, 1), 16000, subtype="PCM_16")
    rec = {"model": model, "texts_sha256": sha or P.TTS_EVAL_SHA256, "params": {"seed": 1234},
           "failures": failures or []}
    (d / "synth.json").write_text(json.dumps(rec), encoding="utf-8")
    return d


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    rows = write_tts_eval(tmp_path)
    monkeypatch.setattr(P, "TTS_EVAL_SHA256", hashlib.sha256((tmp_path / P.TTS_EVAL).read_bytes()).hexdigest())
    return tmp_path, rows


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.used = torch.nn.Linear(4, 4)
        self.unused = torch.nn.Linear(4, 3)            # never called at inference

    def forward(self, x):
        return self.used(x)


class FakeAdapter(P.Adapter):
    family = "vits"
    sr = 16000
    calls: list[str] = []

    def load(self):
        torch.manual_seed(0)
        self.net = TinyNet()
        self.notes = {"fake": True}

    def components(self):
        return {"net": self.net}

    def prepare(self, uid, text):
        return [ord(c) % 7 for c in text]

    def seed(self, uid):
        torch.manual_seed(utterance_seed(1234, uid))

    def infer(self, uid, inputs):
        FakeAdapter.calls.append(uid)
        with torch.inference_mode():
            h = self.net(torch.ones(1, 4)).sum() * 0
            wave = torch.rand(160 * len(inputs)) * 0.2 - 0.1 + h
        return wave.float().numpy()

    def to_eval(self, wave):
        return np.clip(np.asarray(wave, dtype=np.float32), -1.0, 1.0)


def fake_wave(rows_by_id):
    a = FakeAdapter(SYSTEM, {"params": {"seed": 1234}}, "cpu")
    a.load()

    def fn(uid):
        a.seed(uid)
        return a.infer(uid, a.prepare(uid, rows_by_id[uid]["text_norm"]))
    return fn


class FakeMonitor:
    def __init__(self, interval, pid, gpu, others, foreign=False, foreign_after=None):
        self.foreign, self.foreign_after, self.n = foreign, foreign_after, 0

    def sample(self):
        self.n += 1

    def start(self):
        pass

    def start_measure(self):
        self.measure = True

    def contaminated(self):
        if self.foreign_after is not None:
            self.foreign_after -= 1
            if self.foreign_after <= 0:
                self.foreign = True
        return self.foreign

    def stop(self):
        return self.summary()

    def summary(self):
        return {"clean": not self.foreign, "samples": self.n, "errors": 0,
                "foreign": [{"gpu_uuid": "GPU-x", "pid": 1, "name": "otherapp"}] if self.foreign else [],
                "own_pid_seen": None, "own_mib_max": None, "loadavg1_max": 1.0, "gpus": {}, "taskset": False}


def setup_run(repo):
    root, rows = repo
    by_id = {r["id"]: r for r in rows}
    pool = P.build_pool(root, rows=rows, systems=[])                 # no eval dirs needed for the rule itself
    measured, warm = P.select_ids(pool["ids"], {r["id"]: r["category"] for r in rows})
    (root / P.IDS_FILE).write_text(P.ids_text(measured), encoding="utf-8")
    (root / P.WARMUP_FILE).write_text(P.ids_text(warm), encoding="utf-8")
    write_eval_dir(root, SYSTEM, measured, wave_fn=fake_wave(by_id))
    return root, measured, warm


class FakeShare:
    foreign = 0.01

    def __init__(self, chosen):
        self.chosen = chosen

    def start(self):
        pass

    def stop(self):
        return {"foreign_share": FakeShare.foreign, "contended": FakeShare.foreign > P.CPU_FOREIGN_MAX}


PIN = {"pinned": True, "chosen": [0, 1], "source": "gpu_numa_node", "distinct_cores": True, "others": []}


@pytest.fixture(autouse=True)
def _pinned(monkeypatch):
    """The laptop cannot pin threads; the measurement loop is tested as if it had (pinning: test_choose_cpus)."""
    def fake_pin(n, prefer, cpus=None):
        os.environ["OMP_NUM_THREADS"] = str(n)
        return dict(PIN)
    monkeypatch.setattr(P, "pin_threads", fake_pin)
    FakeShare.foreign = 0.01


def run(root, out, **kw):
    kw.setdefault("monitor_factory", lambda *a: FakeMonitor(*a))
    kw.setdefault("share_factory", FakeShare)
    return P.run_system(SYSTEM, kw.pop("device", "cpu"), out, root=root, adapter_factory=FakeAdapter, **kw)


# --------------------------------------------------------------------------------------------- registry

def test_registry_is_exactly_the_prereg_54_systems():
    pat = re.compile(r"(?<![A-Za-z0-9_])(m[3-6]_(?:vits|mms|matcha|f5)_[A-Za-z0-9_\-]*?_s\d(?:_init-usc)?|"
                     r"trackc_(?:mms_zeroshot|omnivoice_design|omnivoice_fzref))(?![A-Za-z0-9\-])")
    names = set()
    for f in ("results/metrics54/metrics54_table.json", "results/trackc/metrics54_trackc.json",
              "results/train2/metrics54_train2.json"):
        names |= set(pat.findall((ROOT / f).read_text(encoding="utf-8")))
    assert set(P.SYSTEMS) == names and len(P.SYSTEMS) == 41
    fam = {}
    for info in P.SYSTEMS.values():
        fam[info["family"]] = fam.get(info["family"], 0) + 1
    assert fam == {"vits": 4, "matcha": 33, "f5": 2, "omnivoice": 2}
    assert P.SYSTEMS["m3_vits_scratch_eqsteps_s1"]["eval_dir"] == "experiments/m3_vits_scratch_s1/eval_eqsteps/tts_eval"
    assert P.SYSTEMS["m4_matcha_C_10h_s2_init-usc"]["group"] == "matcha_C"
    with pytest.raises(P.PerfError):
        P.system_info("m4_matcha_B_usc_s1")


# --------------------------------------------------------------------------------------------- sentence lists

def test_readme_rule_first_ten_sorted_per_category_skipping_failures(repo):
    root, rows = repo
    cat = {r["id"]: r["category"] for r in rows}
    ids = [r["id"] for r in rows]
    write_eval_dir(root, "m6_f5_A_s1", [u for u in ids if u != "tse_c01_okina_003"], model="f5tts_v1_base",
                   failures={"tse_c01_okina_003": "too_long"})
    write_eval_dir(root, "m3_vits_scratch_s1", [u for u in ids if u != "tse_c02_tutuq_005"])   # wav missing
    pool = P.build_pool(root, rows=rows, systems=["m6_f5_A_s1", "m3_vits_scratch_s1"])
    assert pool["missing_per_system"] == {"m6_f5_A_s1": 1, "m3_vits_scratch_s1": 1}
    measured, warm = P.select_ids(pool["ids"], cat)
    c1 = [u for u in measured if "c01" in u]
    assert c1 == [f"tse_c01_okina_{i:03d}" for i in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11)]
    assert warm == ["tse_c01_okina_012", "tse_c02_tutuq_012"] and len(measured) == 20
    assert measured == sorted(measured) and not set(measured) & set(warm)
    assert P.cpu_ids(measured, cat) == ["tse_c01_okina_001", "tse_c02_tutuq_001"]
    with pytest.raises(P.PerfError, match="usable ids"):
        P.select_ids(pool["ids"][:15], cat)


def test_pool_refuses_another_tts_eval_and_missing_synth(repo):
    root, rows = repo
    write_eval_dir(root, "m5_mms_ft_s1", [r["id"] for r in rows], sha="0" * 64)
    with pytest.raises(P.PerfError, match="texts"):
        P.build_pool(root, rows=rows, systems=["m5_mms_ft_s1"])
    with pytest.raises(P.PerfError, match="missing"):
        P.build_pool(root, rows=rows, systems=["m6_f5_Asyl_s1"])


def test_id_files_are_plain_sorted_unique(tmp_path):
    f = tmp_path / "ids.txt"
    f.write_text("b\na\n", encoding="utf-8")
    with pytest.raises(P.PerfError, match="sorted"):
        P.read_id_file(f)
    f.write_text("a\na\n", encoding="utf-8")
    with pytest.raises(P.PerfError, match="duplicate"):
        P.read_id_file(f)
    assert P.ids_text(["a", "b"]) == "a\nb\n"


def test_cmd_ids_writes_frozen_lists_and_refuses_changes(repo, monkeypatch, capsys):
    root, rows = repo
    for s in P.SYSTEMS:
        write_eval_dir(root, s, [r["id"] for r in rows])
    assert P.main(["--root", str(root), "ids"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_ids"] == 20 and out["n_warmup"] == 2 and out["cpu_ids"] == ["tse_c01_okina_001", "tse_c02_tutuq_001"]
    assert out["ids_sha256"] == hashlib.sha256((root / P.IDS_FILE).read_bytes()).hexdigest()
    assert SENTINEL not in json.dumps(out)
    (root / P.IDS_FILE).write_text("tse_c01_okina_001\n", encoding="utf-8")
    assert P.main(["--root", str(root), "ids"]) == 1                # a frozen list is never silently replaced
    assert P.main(["--root", str(root), "ids", "--overwrite"]) == 0


# --------------------------------------------------------------------------------------------- threads

def test_choose_cpus_distinct_cores_on_the_gpu_node_and_others_without_siblings():
    # 2 packages x 4 cores x 2 threads: cpu c -> package c % 2, core (c // 2) % 4; siblings c and c + 8
    topo = lambda c: (c % 2, (c // 2) % 4)  # noqa: E731
    allowed = range(16)
    r = P.choose_cpus(3, allowed, topo, prefer={1, 3, 5, 7, 9, 11, 13, 15})
    assert r["source"] == "gpu_numa_node" and r["chosen"] == [1, 3, 5] and r["distinct_cores"]
    assert r["packages"] == [1]
    assert not {1, 3, 5, 9, 11, 13} & set(r["others"]) and 7 in r["others"] and 0 in r["others"]
    r = P.choose_cpus(3, allowed, topo)
    assert r["source"] == "package_0" and r["chosen"] == [0, 2, 4]
    r = P.choose_cpus(6, [0, 2, 4, 6, 8], topo)                       # 4 cores only: siblings fill up
    assert not r["distinct_cores"] and len(r["chosen"]) == 5
    assert P.parse_cpulist("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}


def test_pin_threads_sets_the_thread_variables(monkeypatch):
    info = REAL_PIN(3, None)
    assert os.environ["OMP_NUM_THREADS"] == "3" and os.environ["MKL_NUM_THREADS"] == "3"
    assert "pinned" in info


# --------------------------------------------------------------------------------------------- monitor

APPS = "GPU-aaa, 111, /usr/bin/python3, 900\nGPU-bbb, 222, /opt/otherapp/bin/otherapp, 476\n"
GPUS = "0, GPU-aaa, 50, 1000, 1410, 40\n1, GPU-bbb, 80, 500, 1395, 45\n"


def test_parsers():
    apps = P.parse_apps(APPS)
    assert apps[1] == {"gpu_uuid": "GPU-bbb", "pid": 222, "name": "otherapp", "mib": 476.0}
    assert P.parse_apps("No running processes found\n") == []
    gpus = P.parse_gpus(GPUS)
    assert gpus[0]["uuid"] == "GPU-aaa" and gpus[1]["sm_mhz"] == 1395.0
    assert P.gpu_uuid_of("1", lambda cmd: GPUS) == "GPU-bbb" and P.gpu_uuid_of(None, lambda cmd: GPUS) is None
    with pytest.raises(P.PerfError):
        P.gpu_uuid_of("0,1", lambda cmd: GPUS)


def test_monitor_flags_foreign_processes_on_any_gpu():
    def runner(apps):
        return lambda cmd: apps if "--query-compute-apps" in cmd[1] else GPUS

    m = P.Monitor(1.0, 111, "GPU-aaa", [], runner=runner("GPU-aaa, 111, python, 900\n"), loadavg=lambda: 2.0)
    m.sample()
    assert m.summary()["own_mib_measure_max"] is None
    m.start_measure()
    s = m.summary()
    assert s["clean"] and s["own_pid_seen"] and s["own_mib_max"] == 900.0 and s["loadavg1_max"] == 2.0
    assert s["own_mib_measure_max"] == 900.0 and s["samples"] == 2
    m = P.Monitor(1.0, 111, "GPU-aaa", [], runner=runner(APPS), loadavg=lambda: None)
    m.sample()
    s = m.summary()
    assert not s["clean"] and m.contaminated() and s["foreign"][0]["name"] == "otherapp" and s["foreign"][0]["pid"] == 222
    cpu = P.Monitor(1.0, 111, None, [], runner=runner("GPU-aaa, 111, python, 900\n"), loadavg=lambda: None)
    cpu.sample()
    assert not cpu.summary()["clean"]                          # a CPU run owns no GPU process: any app is foreign
    quiet = P.Monitor(1.0, 111, None, [], runner=runner(""), loadavg=lambda: None)
    quiet.sample()
    assert quiet.summary()["clean"]

    def failing(cmd):
        raise RuntimeError("timeout")
    flaky = P.Monitor(1.0, 111, None, [], runner=failing, loadavg=lambda: None)
    flaky.sample()
    assert flaky.summary()["errors"] == 1 and not flaky.summary()["clean"]          # no good sample at all
    flaky.runner = runner("")
    for _ in range(3):
        flaky.sample()
    assert flaky.summary()["clean"]                            # one failed query in four is tolerated


# --------------------------------------------------------------------------------------------- parameters

def test_count_and_used_params():
    net = TinyNet()
    extra = torch.nn.Linear(2, 2)
    c = P.count_params({"net": net, "extra": extra})
    assert c["total"] == 4 * 4 + 4 + 4 * 3 + 3 + 2 * 2 + 2
    assert c["children"]["net"] == {"used": 20, "unused": 15} and c["dtype"]["net"] == {"float32": 35}
    u = P.used_params({"net": net, "extra": extra}, lambda: net(torch.ones(1, 4)))
    assert u["by_component"] == {"net": 20, "extra": 0} and u["total"] == 20
    shared = P.count_params({"a": net, "b": net})
    assert shared["by_component"] == {"a": 35, "b": 0}
    assert not any(m._forward_pre_hooks for m in net.modules())            # hooks removed


def test_summarise_passes_median_pass():
    rows = []
    for k, t in enumerate((1.0, 3.0, 2.0)):
        rows += [{"pass": k, "id": "a", "time_s": t, "frontend_s": 0.1, "audio_s": 10.0},
                 {"pass": k, "id": "b", "time_s": t, "frontend_s": 0.1, "audio_s": 10.0}]
    s = P.summarise_passes(rows, 3)
    assert s["rtf"] == pytest.approx(0.2) and s["rtf_min"] == pytest.approx(0.1) and s["rtf_max"] == pytest.approx(0.3)
    assert s["utt_rtf"]["median"] == pytest.approx(0.2) and s["audio_s_per_pass"] == 20.0


# --------------------------------------------------------------------------------------------- measurement

def test_run_records_timing_params_eval_check_and_no_text(repo, tmp_path, monkeypatch):
    root, measured, warm = setup_run(repo)
    monkeypatch.setitem(P.PASSES, "cpu", 3)
    FakeAdapter.calls = []
    out = tmp_path / "runs" / SYSTEM / "cpu.json"
    rec, code = run(root, out)
    assert code == 0 and rec["status"] == "done" and rec["clean"] and out.is_file()
    cpu = ["tse_c01_okina_001", "tse_c02_tutuq_001"]
    assert rec["measured_ids"] == cpu and rec["n_warmup"] == 1 and rec["passes"] == 3
    assert FakeAdapter.calls == [warm[0]] + cpu * 3                     # warm-up first, then three passes
    t = rec["timing"]
    assert len(t["per_pass"]) == 3 and t["rtf"] > 0 and len(rec["utterances"]) == 6
    assert rec["params"]["total"] == 35 and rec["params"]["inference"]["total"] == 20
    assert rec["params"]["inference_prompt"]["total"] == 0 and rec["params"]["inference_with_prompt"] == 20
    ec = rec["eval_check"]
    assert ec["n"] == 2 and ec["n_len_equal"] == 2 and ec["n_close"] == 2                 # the same audio
    assert rec["ids_sha256"] == hashlib.sha256((root / P.IDS_FILE).read_bytes()).hexdigest()
    assert rec["env"]["threads"] == P.THREADS and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert rec["vram_peak_alloc_gib"] is None and rec["device"] == "cpu"
    assert SENTINEL not in out.read_text(encoding="utf-8")
    assert rec["cpu_share"]["contended"] is False and rec["issues"] == []
    FakeAdapter.calls = []
    again, code_again = run(root, out)                                  # a resumed line: the valid result is kept
    assert code_again == 0 and again == json.loads(out.read_text(encoding="utf-8")) and FakeAdapter.calls == []
    (root / P.WARMUP_FILE).write_text(P.ids_text(warm[:1]), encoding="utf-8")
    with pytest.raises(P.PerfError, match="made otherwise"):
        run(root, out)                                                  # never replaced by a different setup
    rec2, code2 = run(root, out, overwrite=True)
    assert code2 == 0 and FakeAdapter.calls
    assert len(list((out.parent / "_invalid").glob("cpu.*.json"))) == 1  # the replaced record is archived


def test_run_contamination_exits_3_and_smoke_records_it(repo, tmp_path):
    root, measured, warm = setup_run(repo)
    out = tmp_path / "c.json"
    rec, code = run(root, out, monitor_factory=lambda *a: FakeMonitor(*a, foreign=True))
    assert code == P.EXIT_CONTAMINATED and rec["status"] == "contaminated" and not rec["clean"]
    assert "timing" not in rec                                          # nothing measured
    rec, code = run(root, out, monitor_factory=lambda *a: FakeMonitor(*a, foreign_after=2))
    assert code == P.EXIT_CONTAMINATED and rec["status"] == "contaminated"
    rec, code = run(root, out)                                          # a contaminated file may be replaced
    assert code == 0 and rec["clean"]
    rec, code = run(root, tmp_path / "s.json", smoke=True, allow_foreign=True,
                    monitor_factory=lambda *a: FakeMonitor(*a, foreign=True))
    assert code == 0 and rec["status"] == "done" and rec["smoke"] and not rec["clean"]
    assert rec["n_measured"] == 1 and rec["passes"] == 1


def test_contended_runs_are_measured_again_and_archived(repo, tmp_path):
    root, measured, warm = setup_run(repo)
    out = tmp_path / "runs" / SYSTEM / "cpu.json"
    FakeShare.foreign = 0.3
    rec, code = run(root, out)
    assert code == 0 and rec["status"] == "contended" and rec["issues"] == ["contended"] and rec["clean"]
    assert P.run_gates(rec, "cpu") == ["status", "contended"]
    FakeShare.foreign = 0.01
    FakeAdapter.calls = []
    rec, code = run(root, out)                                          # resubmitted line: measured again
    assert code == 0 and rec["status"] == "done" and FakeAdapter.calls
    archived = [json.loads(p.read_text(encoding="utf-8")) for p in (out.parent / "_invalid").glob("cpu.*.json")]
    assert [a["status"] for a in archived] == ["contended"]


def test_eval_mismatch_is_measured_again_once_only(repo, tmp_path):
    root, measured, warm = setup_run(repo)
    out = tmp_path / "runs" / SYSTEM / "cpu.json"
    rec, _ = run(root, out)
    for expect_calls in (True, False):
        out.write_text(json.dumps({**rec, "status": "eval_mismatch"}), encoding="utf-8")
        FakeAdapter.calls = []
        again, code = run(root, out)
        assert code == 0 and bool(FakeAdapter.calls) is expect_calls
    assert again["status"] == "eval_mismatch"                           # the second mismatch stays, no third try
    assert P._archived(out, "eval_mismatch") == 1


def test_quality_issues_and_gates():
    ok = {"status": "done", "clean": True, "smoke": False, "version": P.VERSION, "device": "cuda", "n_measured": 110,
          "eval_check": {"n": 110, "n_len_equal": 110, "n_close": 110}, "cpu_share": {"contended": False},
          "threads_pin": dict(PIN), "env": {"threads": P.THREADS}}
    assert P.run_gates(ok, "cuda") == []
    assert P.quality_issues({**ok, "eval_check": {"n": 110, "n_len_equal": 110, "n_close": 108}}, "cuda") == \
        ["eval_mismatch"]
    assert P.quality_issues({**ok, "eval_check": {"n": 2, "n_len_equal": 2, "n_close": 2}}, "cuda") == ["eval_mismatch"]
    assert P.quality_issues({**ok, "eval_check": {"n": 110, "n_len_equal": 100, "n_close": 0}}, "cpu") == []
    assert P.quality_issues({**ok, "cpu_share": None}, "cpu") == ["cpu_share_missing"]
    assert P.quality_issues({**ok, "threads_pin": {**PIN, "source": "explicit"}}, "cpu") == ["unpinned"]
    assert P.quality_issues({**ok, "env": {"threads": 4}}, "cpu") == ["unpinned"]
    assert P.run_gates({**ok, "smoke": True, "clean": False}, "cuda") == ["clean", "smoke"]


def test_monitor_phase_is_read_before_the_query():
    """A sample whose query began before start_measure never counts as measurement-phase memory."""
    m = None

    def runner(cmd):
        if "--query-compute-apps" in cmd[1]:
            with m.lock:
                m.measure = True                       # start_measure happens while this query is in flight
            return "GPU-aaa, 111, python, 3758\n"
        return GPUS

    m = P.Monitor(1.0, 111, "GPU-aaa", [], runner=runner, loadavg=lambda: None)
    m.sample()
    assert m.summary()["own_mib_max"] == 3758.0 and m.summary()["own_mib_measure_max"] is None
    m.sample()
    assert m.summary()["own_mib_measure_max"] == 3758.0


def test_explicit_cpus_for_the_smoke_only():
    topo = lambda c: (c % 2, (c // 2) % 4)  # noqa: E731
    r = P.explicit_cpus(2, [4, 6], range(16), topo)
    assert r["source"] == "explicit" and r["chosen"] == [4, 6] and r["distinct_cores"]
    with pytest.raises(P.PerfError):
        P.explicit_cpus(2, [4, 99], range(16), topo)
    with pytest.raises(SystemExit):
        P.main(["run", "--system", SYSTEM, "--device", "cpu", "--out", "x.json", "--cpus", "4,6"])


def test_run_refuses_a_wrong_evaluation_folder(repo, tmp_path):
    root, measured, warm = setup_run(repo)
    d = root / P.SYSTEMS[SYSTEM]["eval_dir"]
    rec = json.loads((d / "synth.json").read_text(encoding="utf-8"))
    rec["model"] = "matcha"
    (d / "synth.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(P.PerfError, match="not a vits"):
        run(root, tmp_path / "x.json")


def test_cli_rejects_allow_foreign_without_smoke():
    with pytest.raises(SystemExit):
        P.main(["run", "--system", SYSTEM, "--device", "cpu", "--out", "x.json", "--allow-foreign"])


# --------------------------------------------------------------------------------------------- OmniVoice adapter

def test_omnivoice_adapter_with_the_fake_model(tmp_path, monkeypatch):
    from recipes.trackc import omnivoice_synth as OS
    from recipes.trackc import pins
    from recipes.trackc.testing import FakeGenConfig, FakeOmniVoice, make_model_dir

    monkeypatch.setattr(OS, "_api", lambda: (FakeOmniVoice, FakeGenConfig))
    d, files = make_model_dir(tmp_path)
    monkeypatch.setattr(pins, "OMNIVOICE_FILES", files)
    sysdef = pins.system("trackc_omnivoice_design")
    params = OS.synth_params(sysdef, 1234, None)
    synth = {"system": "trackc_omnivoice_design", "model": "omnivoice", "params": params,
             "model_files_sha256": {n: s for n, (_, s) in files.items()}}
    a = P.OmniVoiceAdapter("trackc_omnivoice_design", synth, "cpu", tmp_path)
    a.load()
    a.prompt()
    assert FakeOmniVoice.loads[-1]["kwargs"]["dtype"] is torch.float32 and a.notes["dtype"] == "float32"
    a.seed("u1")
    w1 = a.infer("u1", a.prepare("u1", "salom dunyo."))
    a.seed("u1")
    w2 = a.infer("u1", a.prepare("u1", "salom dunyo."))
    assert np.array_equal(w1, w2) and a.to_eval(w1).shape[0] == round(len(w1) * 16000 / 24000)
    c = P.count_params(a.components())
    assert c["by_component"] == {"audio_tokenizer": 1024, "omnivoice": 5007}
    assert a.finish() == {"asr_pipe_loaded": False}
    bad = dict(synth, params={**params, "gen": {**params["gen"], "num_step": 16}})
    b = P.OmniVoiceAdapter("trackc_omnivoice_design", bad, "cpu", tmp_path)
    b.load()
    with pytest.raises(P.PerfError, match="settings differ"):
        b.prompt()
    other = dict(synth, model_files_sha256={"x": "y"})
    with pytest.raises(P.PerfError, match="model files"):
        P.OmniVoiceAdapter("trackc_omnivoice_design", other, "cpu", tmp_path).load()


# --------------------------------------------------------------------------------------------- queue and table

def test_plan_lines_one_lane_gpu_then_cpu():
    lines = P.plan_lines()
    assert len(lines) == 82 and all("--device cuda" in ln for ln in lines[:41])
    assert all("--device cpu" in ln for ln in lines[41:])
    assert lines[0].startswith("envs/vits/.venv/bin/python -m eval.perf54 run --system m3_vits_scratch_s1 ")
    assert any(ln.startswith("envs/trackc/omnivoice/.venv/bin/python") for ln in lines)
    assert "experiments/perf54/m4_matcha_A_full_s1/cuda.json" in "\n".join(lines)
    smoke = P.plan_lines(True, P.SMOKE_SYSTEMS)
    assert len(smoke) == 24 and all(ln.endswith("--smoke --allow-foreign") for ln in smoke)
    assert all("experiments/perf54_smoke/" in ln for ln in smoke)


def test_plan_queue_writes_gpu0_only(tmp_path, capsys):
    assert P.main(["plan-queue", "--out", str(tmp_path / "q")]) == 0
    text = (tmp_path / "q" / "gpu0.txt").read_text(encoding="utf-8")
    assert "STRICT" in text and "UZTTS_FOREIGN_GPU_OK_MIB" in text and not (tmp_path / "q" / "gpu1.txt").exists()
    assert not text.startswith("﻿") and "\r" not in text


def _fake_run(name, device, **over):
    rec = {"status": "done", "clean": True, "smoke": False, "ids_sha256": "i" * 64, "warmup_sha256": "w" * 64,
           "version": P.VERSION, "system": name, "device": device, "n_measured": 110, "passes": 3,
           "timing": {"rtf": 0.01, "rtf_min": 0.009, "rtf_max": 0.011, "utt_rtf": {"median": 0.012},
                      "utt_time_s": {"median": 0.08}, "audio_s_per_pass": 800.0, "frontend_s_per_pass": 0.1},
           "eval_check": {"n": 110, "n_len_equal": 110, "n_close": 110}, "perf54_sha256": "p" * 64,
           "recipe_sha256": {"recipes/m4_matcha/synth.py": "r" * 64},
           "vram_peak_alloc_gib": 0.5 if device == "cuda" else None, "params": {
               "total": 100, "inference": {"total": 80}, "by_component": {"m": 100}, "dtype": {"m": {"float32": 100}}},
           "env": {"threads": 8}, "threads_pin": dict(PIN), "monitor": {"own_mib_max": 900, "loadavg1_max": 2},
           "cpu_share": {"foreign_share": 0.01, "contended": False}}
    rec.update(over)
    return rec


def test_table_uses_only_clean_complete_runs(tmp_path):
    runs = tmp_path / "runs"
    for name in ("m4_matcha_B_full_s1", "m4_matcha_B_full_s2"):
        for device in ("cuda", "cpu"):
            p = runs / name / f"{device}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(_fake_run(name, device)), encoding="utf-8")
    (runs / "m4_matcha_B_full_s2" / "cpu.json").write_text(
        json.dumps(_fake_run("m4_matcha_B_full_s2", "cpu", clean=False, status="contaminated")), encoding="utf-8")
    t = P.build_table(tmp_path, Path("runs"), "i" * 64, "w" * 64)
    assert not t["complete"]
    assert "m4_matcha_B_full_s2/cpu: status,clean" in t["problems"]
    assert "cuda" in t["rows"]["m4_matcha_B_full_s1"] and "cpu" not in t["rows"]["m4_matcha_B_full_s2"]
    g = t["groups"]["matcha_B"]
    assert g["cuda_rtf"]["n"] == 2 and g["cpu_rtf"]["n"] == 1 and g["cuda_params_total"]["median"] == 100
    assert sum(1 for p in t["problems"] if p.endswith("missing")) == 2 * 41 - 4
    other = P.build_table(tmp_path, Path("runs"), "x" * 64, "w" * 64)
    assert "m4_matcha_B_full_s1/cuda: ids" in other["problems"]
    p = runs / "m4_matcha_B_full_s1" / "cuda.json"
    p.write_text(json.dumps(_fake_run("m4_matcha_B_full_s1", "cuda", eval_check={"n": 110, "n_len_equal": 110,
                                                                                   "n_close": 109})), encoding="utf-8")
    p2 = runs / "m4_matcha_B_full_s2" / "cuda.json"
    p2.write_text(json.dumps(_fake_run("m4_matcha_B_full_s2", "cuda", perf54_sha256="q" * 64)), encoding="utf-8")
    t = P.build_table(tmp_path, Path("runs"), "i" * 64, "w" * 64)
    assert "m4_matcha_B_full_s1/cuda: eval_mismatch" in t["problems"] and "cuda" not in t["rows"]["m4_matcha_B_full_s1"]
    assert "runs made with 2 versions of eval/perf54.py" in t["problems"]
    p.write_text(json.dumps(_fake_run("m4_matcha_B_full_s1", "cuda", cpu_share={"foreign_share": 0.3,
                                                                                  "contended": True})), encoding="utf-8")
    p2.write_text(json.dumps(_fake_run("m4_matcha_B_full_s2", "cuda", cpu_share=None)), encoding="utf-8")
    t = P.build_table(tmp_path, Path("runs"), "i" * 64, "w" * 64)
    assert "m4_matcha_B_full_s1/cuda: contended" in t["problems"]
    assert "m4_matcha_B_full_s2/cuda: cpu_share_missing" in t["problems"]
    t = P.build_table(tmp_path, Path("runs"), "i" * 64, "w" * 64, "z" * 64)
    assert "m4_matcha_B_full_s1/cpu: perf54_sha" in t["problems"] and not t["rows"]["m4_matcha_B_full_s1"].get("cpu")


def test_cpu_share_from_proc_files(tmp_path, monkeypatch):
    stat = tmp_path / "stat"
    me = tmp_path / "self"

    def write(c0, c1, c48, own):
        # cpuN user nice system idle iowait irq softirq steal
        stat.write_text("\n".join(["cpu  1 1 1 1 1 1 1 1", f"cpu0 {c0} 0 0 {1000 - c0} 0 0 0 0",
                                   f"cpu1 {c1} 0 0 {1000 - c1} 0 0 0 0",
                                   f"cpu48 {c48} 0 0 {1000 - c48} 0 0 0 0"]) + "\n")
        me.write_text("123 (python x) R " + " ".join(["0"] * 10) + f" {own} 0 " + " ".join(["0"] * 30))

    sysfs = tmp_path / "sys"
    for c, sib in ((0, "0,48"), (1, "1,49"), (48, "0,48")):
        d = sysfs / f"cpu{c}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(sib + "\n")
    assert P.siblings_of([0, 1], sysfs) == {48, 49}
    write(0, 0, 0, 0)
    assert P.proc_stat_cpus({0, 48}, stat) == {0: (0, 1000), 48: (0, 1000)} and P.self_cpu_ticks(me) == 0
    real_stat, real_self = P.proc_stat_cpus, P.self_cpu_ticks
    monkeypatch.setattr(P, "proc_stat_cpus", lambda cpus: real_stat(cpus, stat))
    monkeypatch.setattr(P, "self_cpu_ticks", lambda: real_self(me))
    monkeypatch.setattr(P, "siblings_of", lambda cpus: {48})
    cs = P.CpuShare([0])
    cs.start()
    write(0, 0, 0, 0)                                      # baseline
    stat_after = (900, 0, 50)                              # cpu0 busy 900, of which ours 850; sibling busy 50
    write(stat_after[0], 0, stat_after[2], 850)
    cs.s0 = {0: (0, 0), 48: (0, 0)}
    cs.p0 = 0
    r = cs.stop()
    assert r["foreign_share"] == pytest.approx((50 + 50) / 1000) and r["own_share"] == 0.85 and not r["contended"]
    write(900, 0, 200, 850)
    r = cs.stop()
    assert r["contended"] and r["foreign_share"] == pytest.approx(0.25)
