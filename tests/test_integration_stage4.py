"""Integration checks across the stage-4 modules (eval toolkit, RQ2 VITS/MMS, RQ3-F5) and the Matcha recipe.

- `python -m recipes.m4_matcha.run budget` accepts the VITS and F5 smoke.json files and gives the same max steps as
  each recipe's own `budget` command, and the HiFi-GAN default is unchanged.
- Every queue block of docs/RUNBOOK_stage4-6.md (a ```text block whose first line is `# queues/<name>/gpuK.txt`):
  - parses with the target module's real argparse CLI once the placeholders are filled in;
  - names the right env for its module;
  - keeps the D-023 worker limits, never downloads, and passes `--device cuda` to eval GPU lines;
  - takes every `--init` from a run trained earlier in the same lane (a failing line stops only its own lane);
  - writes selection folders where eval.select's layouts look for them;
  - selects exactly the runs that the training queues train.
Nothing is run. Only the standard library, numpy and the repo's light modules are imported, so this runs in every env.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

RUNBOOK = REPO / "docs" / "RUNBOOK_stage4-6.md"
PLACEHOLDERS = {"S_USC_08D": "00045000", "S_M3": "200000", "S_M5": "30000", "S_F5": "90000", "S_USC": "45000",
                "H_USC": "6", "TTS_EVAL": "data/tts_eval/tts_eval.jsonl"}
ENV_OF = {"recipes.m4_matcha.run": "matcha", "recipes.vocoder_hifigan.run": "matcha", "recipes.m3m5_vits.run": "vits",
          "recipes.m6_f5.run": "f5", "eval.score": "eval", "eval.judges": "eval", "eval.download": "eval"}
SAMPLE_CKPT = "experiments/m4_matcha_B_full_s1/checkpoints/step=00005000.ckpt"


# --------------------------------------------------------------------------------------------- runbook parsing

def queue_blocks() -> dict[str, list[str]]:
    """{'queues/<name>/gpuK.txt[ (excerpt)]': lines} of the runbook's queue blocks."""
    text = RUNBOOK.read_text(encoding="utf-8")
    out: dict[str, list[str]] = {}
    for m in re.finditer(r"```text\n(.*?)```", text, re.S):
        body = m.group(1).splitlines()
        head = re.match(r"^# (queues/[\w.-]+/gpu[01]\.txt)(.*)$", body[0]) if body else None
        if head:
            key = head.group(1) + (" (excerpt)" if "excerpt" in head.group(2) else "")
            assert key not in out, f"two runbook blocks for {key}"
            out[key] = body
    return out


def fill(line: str) -> str:
    for k, v in PLACEHOLDERS.items():
        line = re.sub(rf"\b{k}\b", v, line)
    return line


def commands(line: str) -> list[str]:
    """The python commands one queue line runs: a for-loop body, and any "$(...)" inside it, in order."""
    m = re.match(r"^for (\w+) in (\S+); do (.*); done$", line)
    if m:
        var, glob, body = m.groups()
        body = re.sub(r"\s*\|\|\s*exit 1\s*$", "", body)
        sample = glob.replace("*", "00005000")
        body = re.sub(rf'\$\(basename "\${var}" (\.\w+)\)', lambda g: Path(sample).name[:-len(g.group(1))], body)
        line = body.replace(f'"${var}"', sample)
    inner = [x for x in re.findall(r'"\$\(([^()]*)\)"', line)]
    line = re.sub(r'"\$\(([^()]*)\)"', SAMPLE_CKPT, line)
    return [*inner, line]


def parse(cmd: str) -> tuple[str, str, list[str]]:
    argv = shlex.split(cmd)
    assert len(argv) >= 3 and argv[1] == "-m", cmd
    m = re.match(r"^envs/(\w+)/\.venv/bin/python$", argv[0])
    assert m, f"not an envs/<name>/.venv python: {cmd}"
    return m.group(1), argv[2], argv[3:]


def parser_for(module: str):
    import importlib

    return importlib.import_module(module).build_parser()


def opt(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args else None


# --------------------------------------------------------------------------------------------- budget entry point

def _vits_smoke(**kw) -> dict:
    s = {"model": "vits", "init": "mms", "sec_per_step": 0.5, "step_intervals_timed": 300, "epoch_overhead_s": 4.0,
         "val_sec_per_item": 0.2, "startup_s": 60.0, "batch_size": 64, "train_items_full": 15000,
         "val_items_full": 25, "val_every_steps_full": 2000, "loader_probe": {"ok": True, "sec_per_batch": 0.3}}
    s.update(kw)
    return s


def _f5_smoke(variant: str, sec: float) -> dict:
    from recipes.m6_f5 import common as FC

    t = [0.0]
    timer = FC.FrameStepTimer(warmup=2, clock=lambda: t[0])
    timer.fit_start()
    t[0] += 30.0
    for _ in range(6):
        timer.epoch_start()
        t[0] += 2.0
        for _ in range(5):
            timer.batch_start(40, frames=30000)
            t[0] += sec
            timer.batch_end()
    timer.fit_end()
    return {"kind": "smoke", "model": "f5tts_v1_base", "variant": variant, **timer.summary(),
            "save_snapshot_s": 20.0, "save_last_s": 40.0, "steps_per_epoch_full": 350,
            "padded_frames_per_batch_full": 36000.0, "loader_probe": {"sec_per_batch": 0.1}}


def _write(tmp: Path, name: str, obj: dict) -> str:
    p = tmp / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)


def test_matcha_budget_cli_accepts_vits_and_f5_smokes(tmp_path, capsys):
    from recipes.m3m5_vits import budget as VB
    from recipes.m4_matcha import run as MR
    from recipes.m6_f5 import common as FC

    vits = {"mms": _vits_smoke(), "scratch": _vits_smoke(init="scratch", sec_per_step=0.6)}
    paths = [_write(tmp_path, f"vits_{k}.json", s) for k, s in vits.items()]
    for hours in (55, 8):
        assert MR.main(["budget", "--smoke", *paths, "--hours", str(hours), "--ckpt-every", "2500"]) == 0
        got = json.loads(capsys.readouterr().out)
        want = VB.budget(dict(zip(paths, vits.values())), hours=hours, ckpt_every=2500)
        assert got["max_steps"] == want["max_steps"] > 0 and got["max_steps"] % 2500 == 0
        assert got["slowest"].endswith("vits_scratch.json")
        assert got["slowest_sec_per_step_effective"] == pytest.approx(want["slowest_sec_per_step_effective"])

    f5 = {"A": _f5_smoke("A", 0.50), "Asyl": _f5_smoke("Asyl", 0.52)}
    paths = [_write(tmp_path, f"f5_{k}.json", s) for k, s in f5.items()]
    assert MR.main(["budget", "--smoke", *paths, "--hours", "15", "--ckpt-every", "5000", "--last-every", "2000"]) == 0
    got = json.loads(capsys.readouterr().out)
    want = FC.plan_budget(dict(zip(paths, f5.values())), hours=15, ckpt_every=5000, last_every=2000)
    assert got["max_steps"] == want["max_steps"] > 0 and got["slowest"].endswith("f5_Asyl.json")
    assert got["slowest_sec_per_step_effective"] == pytest.approx(want["slowest_sec_per_step_effective"])
    assert MR.main(["budget", "--smoke", *paths, "--hours", "15", "--ckpt-every", "5000"]) == 0   # F5 default 2000
    assert json.loads(capsys.readouterr().out)["max_steps"] == want["max_steps"]


def test_hifigan_budget_default_is_unchanged(tmp_path, capsys):
    from recipes.m4_matcha import common as C
    from recipes.m4_matcha import run as MR

    voc = {"model": "hifigan_v1", "sec_per_step": 0.19, "step_intervals_timed": 400, "batch_size": 16,
           "val_sec_per_item": 0.05, "val_items_full": 300, "epoch_overhead_s": 3.0, "startup_s": 30.0,
           "train_items_full": 16000}
    path = _write(tmp_path, "voc.json", voc)
    assert MR.main(["budget", "--smoke", path, "--hours", "25"]) == 0
    got = json.loads(capsys.readouterr().out)
    row = C.smoke_budget_row(voc, train_items=16000, val_every_steps=1000)
    assert got["smokes"][path]["val_every_steps"] == 1000
    assert got["slowest_sec_per_step_effective"] == pytest.approx(row["sec_per_step_effective"])


# --------------------------------------------------------------------------------------------- runbook queues

def test_runbook_has_every_queue_file():
    blocks = queue_blocks()
    for q in ("stage4_smoke", "select1", "train2", "select2"):
        assert {f"queues/{q}/gpu0.txt", f"queues/{q}/gpu1.txt"} <= set(blocks), q
    assert {"queues/eval1/gpu0.txt (excerpt)", "queues/eval1/gpu1.txt (excerpt)"} <= set(blocks)
    for key, body in blocks.items():
        for line in body:
            assert "\r" not in line and line.isascii(), f"{key}: non-ASCII or CR (queue files must be ASCII)"


def test_runbook_queue_lines_parse_with_the_real_clis():
    seen = 0
    for key, body in queue_blocks().items():
        for n, raw in enumerate(body, 1):
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            assert not re.search(r"\$\{?[A-Za-z]", re.sub(r'"\$\([^()]*\)"|\$\(basename [^)]*\)|"\$c"|\$c\b', "", raw)), \
                f"{key}:{n}: unexpanded shell variable"
            for cmd in commands(fill(raw)):
                env, module, args = parse(cmd)
                where = f"{key}:{n}: {cmd[:90]}"
                if module == "eval.select":
                    want = {"synth": "matcha", "score": "eval", "pick": "eval"}.get(args[0])
                else:
                    want = ENV_OF.get(module)
                    assert want, f"{where}: unexpected module"
                if want:
                    assert env == want, f"{where}: env {env}, want {want}"
                assert module != "eval.download" and args[:1] != ["download"], f"{where}: downloads are login-node work"
                try:
                    parser_for(module).parse_args(args)
                except SystemExit as e:  # argparse error
                    raise AssertionError(f"{where}: argparse exit {e.code}") from None
                # D-023: spawned workers per lane
                if module == "recipes.m4_matcha.run":
                    assert int(opt(args, "--workers") or 8) <= 8, where
                    for o in [a for a in args if a.startswith("data.num_workers=")]:
                        assert int(o.split("=")[1]) <= 8, where
                elif module in ("recipes.m3m5_vits.run", "recipes.m6_f5.run"):
                    assert int(opt(args, "--workers") or 0) <= 8 and int(opt(args, "--val-workers") or 0) <= 2, where
                if module in ("eval.score", "eval.judges") or (module == "eval.select" and args[0] == "score"):
                    assert opt(args, "--device") == "cuda", f"{where}: GPU lane without --device cuda"
                seen += 1
    assert seen > 100


def _lane_commands(key: str) -> list[tuple[str, list[str]]]:
    out = []
    for raw in queue_blocks()[key]:
        if raw.strip() and not raw.lstrip().startswith("#"):
            for cmd in commands(fill(raw)):
                _, module, args = parse(cmd)
                out.append((module, args))
    return out


def _train_outs(path: Path) -> list[str]:
    outs = []
    for raw in path.read_text(encoding="ascii").splitlines():
        if raw.strip() and not raw.startswith("#"):
            args = shlex.split(raw)
            if "train" in args and "--out" in args:
                outs.append(opt(args, "--out"))
    return outs


def test_runbook_lanes_have_no_cross_lane_dependencies():
    for q in ("train2",):
        for lane in ("gpu0", "gpu1"):
            trained: list[str] = []
            for module, args in _lane_commands(f"queues/{q}/{lane}.txt"):
                init = opt(args, "--init") if module == "recipes.m4_matcha.run" else None   # VITS: mms|scratch
                if init:
                    run = Path(init).parent.parent.as_posix()
                    assert Path(init).parent.name == "checkpoints" and run in trained, \
                        f"{q}/{lane}: --init {init} is not trained earlier in this lane"
                    assert Path(init).name == f"step={int(PLACEHOLDERS['S_USC']):08d}.ckpt"   # the final step file
                if args[:1] == ["train"]:
                    trained.append(opt(args, "--out"))
                if args[:1] == ["synth"] and opt(args, "--run"):                  # VITS selection after its training
                    assert opt(args, "--run") in trained
                if module == "recipes.m6_f5.run" and args[0] in ("valloss", "synth"):
                    run = opt(args, "--out") if args[0] == "valloss" else Path(opt(args, "--ckpt")).parent.parent.as_posix()
                    assert run in trained, f"{q}/{lane}: {args[0]} of {run} before its training"
            assert any(Path(t).name.endswith("_init-usc") for t in trained) == (lane == "gpu1")


def test_runbook_selection_matches_the_training_queues_and_eval_layouts():
    from eval import select as SEL

    # the vocoder of every Matcha selection line is the final file of train1's HiFi-GAN line
    voc_line = next(ln for f in ("gpu0", "gpu1") for ln in (REPO / "queues" / "train1" / f"{f}.txt")
                    .read_text(encoding="ascii").splitlines() if "recipes.vocoder_hifigan.run train" in ln)
    a = shlex.split(voc_line)
    want_voc = f"{opt(a, '--out')}/checkpoints/g_{int(opt(a, '--max-steps')):08d}"
    train1 = set(_train_outs(REPO / "queues" / "train1" / "gpu0.txt") + _train_outs(REPO / "queues" / "train1" / "gpu1.txt"))
    train1.discard(opt(a, "--out"))
    train2 = {opt(args, "--out") for lane in ("gpu0", "gpu1") for _, args in _lane_commands(f"queues/train2/{lane}.txt")
              if args[:1] == ["train"]}
    usc = {r for r in train2 if "_usc_" in r}
    for q, runs in (("select1", train1), ("select2", train2 - usc)):
        synth, score = [], []
        for lane in ("gpu0", "gpu1"):
            for module, args in _lane_commands(f"queues/{q}/{lane}.txt"):
                assert module == "eval.select"
                if args[0] == "synth":
                    assert opt(args, "--vocoder") == want_voc
                    synth.append(opt(args, "--run"))
                else:
                    assert opt(args, "--run") in synth or not opt(args, "--run").startswith("experiments/m4_matcha"), \
                        f"{q}: Matcha score before its synth"
                    score.append(opt(args, "--run"))
        assert sorted(score) == sorted(runs) and len(set(score)) == len(score), q
        assert set(synth) == {r for r in runs if r.startswith("experiments/m4_matcha")}, q
    # the recipes' selection synthesis writes where eval.select's layouts read
    for lane in ("gpu0", "gpu1"):
        for module, args in _lane_commands(f"queues/train2/{lane}.txt"):
            if module == "recipes.m3m5_vits.run" and args[0] == "synth":
                assert opt(args, "--out") == f"{opt(args, '--run')}/{SEL.LAYOUTS['vits'].synth_root}"
            if module == "recipes.m6_f5.run" and args[0] == "synth":
                ck = Path(opt(args, "--ckpt"))
                step = int(SEL.F5_CKPT_RE.match(ck.name).group(1))
                run = ck.parent.parent
                assert Path(opt(args, "--out")) == SEL.LAYOUTS["f5"].step_dir(run, step)
                assert opt(args, "--durations") == "experiments/m6_f5_durations/val50.json"
                assert opt(args, "--ids") == SEL.SELECTION_IDS and opt(args, "--texts") == SEL.VAL_MANIFEST
            if module == "recipes.m3m5_vits.run" and args[0] == "synth":
                assert opt(args, "--ids") == SEL.SELECTION_IDS and opt(args, "--texts") == SEL.VAL_MANIFEST
