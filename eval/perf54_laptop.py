"""R3 on the laptop (D-054 section 4, D-055): RTF (GPU and CPU, batch 1), peak VRAM and parameter count of one
representative system per architecture group, on an NVIDIA GeForce RTX 4050 Laptop GPU and the laptop CPU.

This is NOT the D-053 measurement: there is no clean-GPU monitor, no thread pinning, no foreign-CPU gate and no
check against the evaluation's wavs (the audio stays on the cluster). The measurement core is the D-053 one: the
adapters, timed region, id lists, warm-up, passes and thread count of `eval.perf54` are imported unchanged. The
evaluation's synth.json is read from the laptop copy; absolute cluster paths in it are made repo-relative, and every
checkpoint / vocoder / vocab / reference is still checked against the sha256 recorded in that synth.json. No audio is
written. The GPU state (utilisation, clocks, temperature, power) is sampled with nvidia-smi during the run.

usage (repo root; one family venv per system, see D-055):
  set PYTHONDONTWRITEBYTECODE=1
  <venv>/python -m eval.perf54_laptop run --system m4_matcha_B_full_s1 --device cuda
  <venv>/python -m eval.perf54_laptop table          # -> results/perf_laptop/perf_laptop_table.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from eval.common import REPO_ROOT, log, rel, sha256_file, utc_now, write_json

TOOL = "eval.perf54_laptop"
VERSION = 1
OUT_ROOT = Path("experiments") / "perf54_laptop"
TABLE_OUT = Path("results") / "perf_laptop" / "perf_laptop_table.json"
SYSTEMS = ("m3_vits_scratch_s1", "m4_matcha_A_full_s1", "m4_matcha_B_full_s1", "m4_matcha_C_full_s1",
           "m6_f5_A_s1", "m6_f5_Asyl_s1", "trackc_omnivoice_design")
SMI_FIELDS = "utilization.gpu,memory.used,temperature.gpu,clocks.sm,power.draw,pstate"


def repo_relative(x: Any) -> Any:
    """Cluster absolute paths (".../uzbek-tts-benchmark/<rel>") -> "<rel>", recursively."""
    if isinstance(x, dict):
        return {k: repo_relative(v) for k, v in x.items()}
    if isinstance(x, list):
        return [repo_relative(v) for v in x]
    if isinstance(x, str) and x.startswith("/") and "/uzbek-tts-benchmark/" in x:
        return x.split("/uzbek-tts-benchmark/", 1)[1]
    return x


class SmiSampler(threading.Thread):
    """nvidia-smi every `interval` s; keeps the samples (no gate: the laptop is not a controlled machine)."""

    def __init__(self, interval: float = 2.0):
        super().__init__(daemon=True)
        self.interval, self.samples, self.errors, self._stop = interval, [], 0, threading.Event()
        self.phase = "load"

    def one(self) -> None:
        try:
            out = subprocess.run(["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
            vals = [v.strip() for v in out.split(",")]
            self.samples.append({"t": round(time.time(), 2), "phase": self.phase,
                                 **dict(zip(SMI_FIELDS.split(","), vals))})
        except Exception:  # noqa: BLE001 - a failed sample is only counted
            self.errors += 1

    def run(self) -> None:
        while not self._stop.wait(self.interval):
            self.one()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        meas = [s for s in self.samples if s["phase"] == "measure"]

        def num(k: str) -> list[float]:
            out = []
            for s in meas:
                try:
                    out.append(float(s[k]))
                except (KeyError, ValueError):
                    pass
            return out

        summ = {"samples": len(self.samples), "measure_samples": len(meas), "errors": self.errors}
        for k in ("utilization.gpu", "temperature.gpu", "clocks.sm", "power.draw", "memory.used"):
            v = num(k)
            if v:
                summ[k] = {"min": min(v), "median": sorted(v)[len(v) // 2], "max": max(v)}
        summ["pstates"] = sorted({s.get("pstate") for s in meas if s.get("pstate")})
        return summ


def peak_working_set_mib() -> float | None:
    """Windows PeakWorkingSetSize of this process (ctypes; None elsewhere)."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    h = ctypes.windll.kernel32.GetCurrentProcess()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
        return None
    return round(c.PeakWorkingSetSize / 2**20, 1)


def host_info() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "machine": platform.machine(),
                            "processor": platform.processor(), "logical_cpus": os.cpu_count()}
    if os.name == "nt":
        try:
            ps = ("Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name; "
                  "(Get-CimInstance Win32_Battery | Select-Object -First 1 -ExpandProperty BatteryStatus); "
                  "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum")
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                                 timeout=60).stdout.strip().splitlines()
            info["cpu_name"] = out[0].strip() if out else None
            info["battery_status"] = out[1].strip() if len(out) > 1 else None   # 2 = on AC power
            info["physical_cores"] = out[2].strip() if len(out) > 2 else None
        except Exception as e:  # noqa: BLE001
            info["host_query_error"] = type(e).__name__
    try:
        info["nvidia_driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name",
                                                "--format=csv,noheader"], capture_output=True, text=True,
                                               timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        info["nvidia_driver"] = None
    return info


def run_system(system: str, device: str, out: Path, root: Path = REPO_ROOT) -> dict[str, Any]:
    from eval import perf54 as P

    t_start = time.time()
    if system not in SYSTEMS:
        raise P.PerfError(f"{system} is not one of the laptop representatives {SYSTEMS}")
    if device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise P.PerfError("set CUDA_VISIBLE_DEVICES= (empty) before a CPU run")
    info = P.system_info(system)
    family = info["family"]
    smi = SmiSampler()
    smi.one()
    smi.start()
    import torch

    torch.set_num_threads(P.THREADS)
    if device == "cuda" and not torch.cuda.is_available():
        raise P.PerfError("CUDA is not available")
    if device == "cpu":
        # Windows CUDA torch with CUDA_VISIBLE_DEVICES= : cudnn.version() raises (min() over zero devices); a CPU run
        # uses no cuDNN, so report it as unavailable (eval/perf54.py, frozen in D-053, stays unchanged).
        torch.backends.cudnn.is_available = lambda: False
    rows_tts = {r["id"]: r for r in P.read_tts_eval(root)}
    category = {u: str(r["category"]) for u, r in rows_tts.items()}
    ids_path, warm_path = root / P.IDS_FILE, root / P.WARMUP_FILE
    measured, warm = P.read_id_file(ids_path), P.read_id_file(warm_path)
    if device == "cpu":
        measured = P.cpu_ids(measured, category)
    n_warm, passes = P.N_WARMUP[device], P.PASSES[device]
    warm = warm[:n_warm]
    synth_path = root / info["eval_dir"] / "synth.json"
    synth = repo_relative(json.loads(synth_path.read_text(encoding="utf-8")))
    if synth.get("model") != P.SYNTH_MODEL[family] or synth.get("texts_sha256") != P.TTS_EVAL_SHA256:
        raise P.PerfError(f"{system}: {rel(synth_path)} is not a {family} TTS-Eval synthesis")
    rec: dict[str, Any] = {
        "kind": "perf54_laptop", "tool": TOOL, "version": VERSION, "decision": "D-054 section 4 / D-055",
        "system": system, "family": family, "group": info["group"], "device": device, "started_at": utc_now(),
        "ids_sha256": sha256_file(ids_path), "warmup_sha256": sha256_file(warm_path), "n_measured": len(measured),
        "n_warmup": len(warm), "passes": passes, "measured_ids": measured, "eval_synth": rel(synth_path),
        "eval_synth_sha256": sha256_file(synth_path), "perf54_sha256": sha256_file(Path(P.__file__)),
        "perf54_laptop_sha256": sha256_file(Path(__file__)),
        "recipe_sha256": {f: sha256_file(root / f) for f in P.RECIPE_FILES[family] if (root / f).is_file()},
        "env_vars": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "HF_HUB_OFFLINE",
                                                    "CUDA_VISIBLE_DEVICES")},
        "env": P._env_info(torch, device), "host": host_info(),
        "controls": {"clean_gpu_monitor": False, "thread_pinning": False, "foreign_cpu_gate": False,
                     "eval_wav_check": False, "audio_written": False},
    }
    adapter = P.ADAPTERS[family](system, synth, device, root)
    cuda = device == "cuda"

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    t0 = time.perf_counter()
    adapter.load()
    sync()
    rec["load_s"] = round(time.perf_counter() - t0, 3)
    rec["vram_static_gib"] = round(torch.cuda.memory_allocated() / 2**30, 4) if cuda else None
    comps = adapter.components()
    params = P.count_params(comps)

    def one(uid: str) -> Any:
        inputs = adapter.prepare(uid, rows_tts[uid]["text_norm"])
        adapter.seed(uid)
        return adapter.infer(uid, inputs)

    prompt_ids: dict[int, int] = {}
    utt_ids: dict[int, int] = {}
    params["inference_prompt"] = P.used_params(comps, adapter.prompt, prompt_ids)
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    params["inference"] = P.used_params(comps, lambda: one(warm[0]), utt_ids)
    params["inference_with_prompt"] = sum({**prompt_ids, **utt_ids}.values())
    for uid in warm[1:]:
        one(uid)
    sync()
    rec["params"] = params
    gc.collect()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    smi.phase = "measure"
    import numpy as np

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for k in range(passes):
        gc.collect()
        gc.disable()
        try:
            for uid in measured:
                f0 = time.perf_counter()
                inputs = adapter.prepare(uid, rows_tts[uid]["text_norm"])
                f1 = time.perf_counter()
                adapter.seed(uid)
                sync()
                s0 = time.perf_counter()
                wave = adapter.infer(uid, inputs)
                sync()
                s1 = time.perf_counter()
                a = np.asarray(wave)
                if a.size == 0 or not np.isfinite(a).all():
                    failures.append({"pass": k, "id": uid, "reason": "empty" if a.size == 0 else "non-finite"})
                    continue
                rows.append({"pass": k, "id": uid, "time_s": s1 - s0, "frontend_s": f1 - f0,
                             "samples": int(a.shape[-1]), "audio_s": a.shape[-1] / adapter.sr})
        finally:
            gc.enable()
        log(f"{system} {device}: pass {k + 1}/{passes} done")
    sync()
    smi.phase = "after"
    rec["vram_peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 4) if cuda else None
    rec["vram_peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 4) if cuda else None
    rec["peak_working_set_mib"] = peak_working_set_mib()
    rec.update(adapter.finish())
    rec["timing"] = P.summarise_passes(rows, passes)
    rec["utterances"] = [{**r, "time_s": round(r["time_s"], 6), "frontend_s": round(r["frontend_s"], 6),
                          "audio_s": round(r["audio_s"], 6)} for r in rows]
    rec["failures"] = failures
    rec["adapter"] = {"family": family, "native_sr": adapter.sr, "frontend_in_region": adapter.frontend_in_region,
                      **adapter.notes}
    rec["gpu_state"] = smi.stop()
    rec["status"] = "failures" if failures else "done"
    rec["finished_at"] = utc_now()
    rec["wall_s"] = round(time.time() - t_start, 2)
    write_json(out, rec)
    return rec


def build_table(root: Path = REPO_ROOT) -> dict[str, Any]:
    rows = []
    for system in SYSTEMS:
        for device in ("cuda", "cpu"):
            p = root / OUT_ROOT / system / f"{device}.json"
            if not p.exists():
                rows.append({"system": system, "device": device, "status": "not_measured"})
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            t = r.get("timing") or {}
            rows.append({
                "system": system, "group": r.get("group"), "device": device, "status": r.get("status"),
                "n_measured": r.get("n_measured"), "passes": r.get("passes"), "timing": t,
                "vram_peak_alloc_gib": r.get("vram_peak_alloc_gib"),
                "vram_peak_reserved_gib": r.get("vram_peak_reserved_gib"),
                "vram_static_gib": r.get("vram_static_gib"), "peak_working_set_mib": r.get("peak_working_set_mib"),
                "params_total": (r.get("params") or {}).get("total"),
                "params_inference_with_prompt": (r.get("params") or {}).get("inference_with_prompt"),
                "load_s": r.get("load_s"), "dtype": (r.get("adapter") or {}).get("dtype"),
                "gpu_state": r.get("gpu_state"), "record_sha256": sha256_file(p), "record": rel(p),
            })
    env = {}
    for system in SYSTEMS:
        p = root / OUT_ROOT / system / "cuda.json"
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            env = {"env": r.get("env"), "host": r.get("host"), "controls": r.get("controls")}
            break
    return {"kind": "perf54_laptop_table", "tool": TOOL, "version": VERSION, "decision": "D-055", "built_at": utc_now(),
            "note": "laptop, uncontrolled environment; not the D-053 A100 measurement", **env, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eval.perf54_laptop")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--system", required=True, choices=SYSTEMS)
    r.add_argument("--device", required=True, choices=("cuda", "cpu"))
    sub.add_parser("table")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        out = REPO_ROOT / OUT_ROOT / args.system / f"{args.device}.json"
        rec = run_system(args.system, args.device, out)
        t = rec.get("timing") or {}
        log(f"{args.system} {args.device}: {rec['status']} rtf {t.get('rtf')} vram {rec.get('vram_peak_alloc_gib')} "
            f"wall {rec['wall_s']} s")
        return 0 if rec["status"] == "done" else 1
    table = build_table()
    write_json(REPO_ROOT / TABLE_OUT, table)
    log(f"wrote {TABLE_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
