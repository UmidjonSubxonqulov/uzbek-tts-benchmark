"""recipes/trackc/plan.py (`plan-queue`): every line parses with the target module's real argparse CLI, lanes keep
synthesis before scoring, loudness folder naming, anchors only add `_scores_lufs23` folders, no Slurm command,
file format (UTF-8, no BOM, LF), subsets, the MMS OOV flag, the planned time, and append-only writing."""

from __future__ import annotations

import importlib
import json
import re
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes.m4_matcha.common import RecipeError  # noqa: E402
from recipes.trackc import pins  # noqa: E402
from recipes.trackc import plan as PL  # noqa: E402
from recipes.trackc import run as R  # noqa: E402

ALL = list(pins.SYSTEMS)
ENV_OF = {"recipes.m3m5_vits.run": "envs/vits", "recipes.m6_f5.run": "envs/f5", "eval.score": "envs/eval",
          "recipes.trackc.run": "envs/trackc/omnivoice"}
FROZEN = {f"experiments/{s}/eval/{x}_scores" for s, _, sets in pins.ANCHORS for x in sets} | \
    {"experiments/reference_audio/feruza_test_scores"}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("HF_HUB_DISABLE_TELEMETRY", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)


def commands(lines):
    return [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def parse(line: str):
    argv = shlex.split(line)
    if argv[:2] == ["bash", "tools/cluster/retry.sh"]:
        assert argv[2].isdigit() and argv[3].isdigit()
        argv = argv[4:]
    m = re.match(r"^(envs/[\w/]+)/\.venv/bin/python$", argv[0])
    assert m and argv[1] == "-m", line
    module, args = argv[2], argv[3:]
    assert ENV_OF[module] == m.group(1), line
    ns = importlib.import_module(module).build_parser().parse_args(args)
    return module, args, ns


def opt(args, name):
    return args[args.index(name) + 1] if name in args else None


def test_every_line_parses_with_the_real_cli_and_lanes_keep_their_order():
    lanes = PL.queue_lines(ALL)
    n_score = 0
    for lane, lines in lanes.items():
        made: set[str] = set()
        for line in commands(lines):
            module, args, ns = parse(line)
            if module == "eval.score":
                n_score += 1
                wavs, out = opt(args, "--wavs"), opt(args, "--out")
                assert opt(args, "--device") == "cuda" and opt(args, "--system")
                if wavs.startswith("experiments/trackc_"):
                    assert wavs in made, f"{lane}: scoring before synthesis: {line}"
                    assert out.startswith(wavs + "_scores")
                else:
                    assert opt(args, "--system") in {a[0] for a in pins.ANCHORS}
                assert out not in FROZEN, line                       # frozen A/B / GT folders are never written
                if out.endswith("_scores_lufs23"):
                    assert opt(args, "--lufs") == "-23" and ns.lufs == -23.0
                else:
                    assert out.endswith("_scores") and "--lufs" not in args
                assert opt(args, "--refs") == pins.SETS[re.sub(r"_scores(_lufs23)?$", "", Path(out).name)]
            elif ns.cmd == "synth":
                made.add(opt(args, "--out"))
            else:
                assert ns.cmd == "smoke" and module == "recipes.trackc.run"
    lane0, lane1 = commands(lanes["gpu0"]), commands(lanes["gpu1"])
    assert len(lane0) == 1 + 6 + 6 + 7 and len(lane1) == 6 + 4 + 1 + 6
    assert n_score == 4 * 2 * 2 + 11                                  # 4 systems x 2 sets x 2 + 11 anchor lines
    assert "smoke --system trackc_omnivoice_design" in lane0[13]      # after MMS and the anchors
    assert "smoke --system trackc_omnivoice_fzref" in lane1[10]       # after F5-uz and the m6_f5 anchors
    for lane in (lane0, lane1):                                       # OmniVoice cannot block the other lines
        first = min(i for i, ln in enumerate(lane) if "envs/trackc/omnivoice" in ln)
        assert all("trackc_omnivoice" in ln for ln in lane[first:])
        assert not any("trackc_omnivoice" in ln for ln in lane[:first])
    for lane in (lane0, lane1):                                       # each synth line is followed by its two scores
        for i, line in enumerate(lane):
            if " synth " in line:
                out = opt(shlex.split(line), "--out")
                assert opt(shlex.split(lane[i + 1]), "--wavs") == out == opt(shlex.split(lane[i + 2]), "--wavs")
                assert lane[i + 1].count("--lufs -23") == 1 and "--lufs" not in lane[i + 2]


def test_literal_lines_of_the_design():
    lanes = PL.queue_lines(ALL)
    lane0, lane1 = commands(lanes["gpu0"]), commands(lanes["gpu1"])
    assert lane0[0] == ("envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth --ckpt models/mms_tts_uzb_cyrillic/hf "
                        "--texts data/tts_eval/tts_eval_v1.jsonl --out experiments/trackc_mms_zeroshot/eval/tts_eval")
    assert lane0[1] == ("envs/eval/.venv/bin/python -m eval.score --device cuda --wavs "
                        "experiments/trackc_mms_zeroshot/eval/tts_eval --refs data/tts_eval/tts_eval_v1.jsonl --lufs -23 "
                        "--out experiments/trackc_mms_zeroshot/eval/tts_eval_scores_lufs23 --system trackc_mms_zeroshot")
    assert ("envs/eval/.venv/bin/python -m eval.score --device cuda --wavs data/processed/feruza/wav16k --refs "
            "data/manifests/feruza_test.jsonl --lufs -23 --out experiments/reference_audio/feruza_test_scores_lufs23 "
            "--system ground_truth") in lane0
    assert lane0[14] == ("envs/trackc/omnivoice/.venv/bin/python -m recipes.trackc.run synth --system "
                        "trackc_omnivoice_design --device cuda --texts data/tts_eval/tts_eval_v1.jsonl --out "
                        "experiments/trackc_omnivoice_design/eval/tts_eval")
    assert lane1[0] == ("envs/f5/.venv/bin/python -m recipes.m6_f5.run synth --ckpt "
                        "models/trackc/f5_uzbek/hf/model.safetensors --weights ema --variant A --vocab "
                        "models/trackc/f5_uzbek/hf/vocab.txt --device cuda --texts data/tts_eval/tts_eval_v1.jsonl "
                        "--durations experiments/m6_f5_durations/tts_eval.json --out "
                        "experiments/trackc_f5uz_fzref/eval/tts_eval --sr 16000")
    for s in pins.SETS:
        f5 = [ln for ln in lane1 if "recipes.m6_f5.run synth" in ln and f"eval/{s} " in ln + " "]
        assert len(f5) == 1 and f"--durations experiments/m6_f5_durations/{s}.json" in f5[0]
        assert "--weights ema --variant A" in f5[0] and f5[0].endswith("--sr 16000")


def test_no_slurm_commands_and_the_header_has_the_submit_line():
    lanes = PL.queue_lines(ALL, decision="D-044")
    for lines in lanes.values():
        for line in commands(lines):
            for word in ("sbatch", "srun", "scancel", "submit.sh"):
                assert word not in line
    assert lanes["gpu0"][0].startswith("# Track C evaluation (D-044")
    assert ("#   UZTTS_FOREIGN_GPU_OK_MIB=8192 bash tools/cluster/submit.sh trackc1 queues/trackc1 --time 0-04:00:00"
            in lanes["gpu0"])


def test_subsets_mms_oov_retry_and_time():
    lanes = PL.queue_lines(["trackc_mms_zeroshot", "trackc_omnivoice_design"], mms_oov="drop")
    text = "\n".join(commands(lanes["gpu0"] + lanes["gpu1"]))
    assert "trackc_f5uz_fzref" not in text and "trackc_omnivoice_fzref" not in text
    assert "m6_f5_A_s1/eval/tts_eval_scores_lufs23" in "\n".join(commands(lanes["gpu1"]))   # anchors stay, lane 1
    mms = [ln for ln in commands(lanes["gpu0"]) if "recipes.m3m5_vits.run synth" in ln]
    assert len(mms) == 2 and all(ln.endswith(" --oov drop") for ln in mms)
    plain = PL.queue_lines(["trackc_mms_zeroshot"])
    assert not any("--oov" in ln for ln in commands(plain["gpu0"]))
    bare = PL.queue_lines(["trackc_mms_zeroshot"], anchors=False)
    assert len(commands(bare["gpu0"])) == 6 and commands(bare["gpu1"]) == []
    one = PL.queue_lines(["trackc_omnivoice_design"], sets=["feruza_test"], anchors=False)
    assert all("tts_eval" not in ln for ln in commands(one["gpu0"]))
    full = PL.queue_lines(ALL)
    for lines in full.values():
        assert PL.lane_hours(lines) <= PL.MAX_LANE_HOURS
    wrapped = PL.queue_lines(ALL, retry=(3, 600))
    for line in commands(wrapped["gpu0"] + wrapped["gpu1"]):
        assert line.startswith("bash tools/cluster/retry.sh 3 600 ")
        parse(line)
    with pytest.raises(RecipeError):
        PL.queue_lines(["trackc_nope"])
    with pytest.raises(RecipeError):
        PL.queue_lines(ALL, sets=["fleurs"])


def test_write_queue_is_append_only_utf8_lf(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(R, "REPO_ROOT", tmp_path)
    out = tmp_path / "queues" / "trackc1"
    rc = R.main(["plan-queue", "--systems", *ALL, "--out", str(out)])
    assert rc == 0 and "WARNING" in capsys.readouterr().out          # no MMS text checks yet
    for lane in ("gpu0", "gpu1"):
        data = (out / f"{lane}.txt").read_bytes()
        assert not data.startswith(b"\xef\xbb\xbf") and b"\r" not in data and data.endswith(b"\n")
        data.decode("utf-8")
    assert R.main(["plan-queue", "--systems", *ALL, "--out", str(out)]) == 0      # identical: unchanged
    assert R.main(["plan-queue", "--systems", "trackc_mms_zeroshot", "--out", str(out)]) == 1   # would change
    d = tmp_path / pins.TEXT_CHECK_DIR
    d.mkdir(parents=True)
    rec = {"kind": "trackc_text_check", "model": "mms", "texts": pins.SETS["feruza_test"], "ids_file": None,
           "items_with_oov": 3}
    (d / "mms_feruza_test.json").write_text(json.dumps(rec), encoding="utf-8")
    assert R.main(["plan-queue", "--systems", "trackc_mms_zeroshot", "--out", str(tmp_path / "q2")]) == 1
    assert R.main(["plan-queue", "--systems", "trackc_mms_zeroshot", "--mms-oov", "drop", "--out",
                   str(tmp_path / "q2")]) == 0
