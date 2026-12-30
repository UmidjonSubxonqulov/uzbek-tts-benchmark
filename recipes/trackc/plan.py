"""`plan-queue`: the Track C evaluation queue (README "Queue"), for the approved systems only.

    python -m recipes.trackc.run plan-queue --systems trackc_mms_zeroshot trackc_omnivoice_design \
        [trackc_omnivoice_fzref] [trackc_f5uz_fzref] [--no-anchors] [--mms-oov error|drop] [--decision D-044] \
        --out queues/trackc1

Lane 0: MMS zero-shot, the anchors ground truth (FeruzaSpeech test) and m4_matcha_B_full_s1..s3 rescored at -23 LUFS,
then the OmniVoice voice-design smoke and synthesis (P0). Lane 1: F5-uz (P1), the anchors m6_f5_A_s1 and m6_f5_Asyl_s1
at -23 LUFS, then the OmniVoice P1 smoke and synthesis. OmniVoice comes last in both lanes, so a failing smoke or an
aborted OmniVoice run (exit 1 stops its lane) cannot block the other systems or the anchors (the design draft had the
lane-0 smoke first; moved for the reason it gives for lane 1). In each lane a synthesis line comes first and its two
scoring lines follow it: primary `--lufs -23`
(`<set>_scores_lufs23`) and the raw sensitivity analysis (`<set>_scores`, the configuration of every A/B folder).
Anchor lines write only new `_scores_lufs23` folders; existing `_scores` folders are never touched.

Queue files are append-only once submitted (tools/cluster/README): `write_queue` writes UTF-8 without BOM with LF
and refuses to change an existing file (an identical one is left as it is). Nothing here submits anything.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from recipes.m4_matcha.common import RecipeError
from recipes.trackc import pins

PY = {"vits": "envs/vits/.venv/bin/python", "f5": "envs/f5/.venv/bin/python", "eval": "envs/eval/.venv/bin/python",
      "omnivoice": f"{pins.ENV_OMNIVOICE.as_posix()}/.venv/bin/python"}
DEFAULT_SETS = ("tts_eval", "feruza_test")
LANE0_ANCHORS = ("ground_truth", "m4_matcha_B_full_s1", "m4_matcha_B_full_s2", "m4_matcha_B_full_s3")
LANE1_ANCHORS = ("m6_f5_A_s1", "m6_f5_Asyl_s1")
TIME_LIMIT = "0-04:00:00"
FOREIGN_GPU_OK_MIB = 8192
# Planning minutes per line (eval1a: 85 lines in 75 min; F5 TTS-Eval synthesis ~30 min; OmniVoice ~10-25 min per
# set, the upper end is used).
MINUTES = {"smoke": 5.0, "mms_synth": 3.0, "omnivoice_synth": 25.0, "f5_synth": 30.0, "score": 5.0}
MAX_LANE_HOURS = 3.5


def texts_of(set_: str) -> str:
    if set_ not in pins.SETS:
        raise RecipeError(f"unknown text set {set_!r}; known: {list(pins.SETS)}")
    return pins.SETS[set_]


def wav_dir(system: str, set_: str) -> str:
    return f"experiments/{system}/eval/{set_}"


def score_out(out_dir: str, set_: str, lufs: bool) -> str:
    return f"{out_dir}/{set_}_scores_lufs23" if lufs else f"{out_dir}/{set_}_scores"


def score_line(system: str, wavs: str, set_: str, out_dir: str, lufs: bool) -> str:
    return (f"{PY['eval']} -m eval.score --device cuda --wavs {wavs} --refs {texts_of(set_)}"
            + (" --lufs -23" if lufs else "") + f" --out {score_out(out_dir, set_, lufs)} --system {system}")


def synth_line(system: str, set_: str, mms_oov: str = "error") -> str:
    d = pins.system(system)
    texts, out = texts_of(set_), wav_dir(system, set_)
    if d["model"] == "mms":
        return (f"{PY['vits']} -m recipes.m3m5_vits.run synth --ckpt {d['ckpt']} --texts {texts} --out {out}"
                + (" --oov drop" if mms_oov == "drop" else ""))
    if d["model"] == "f5uz":
        return (f"{PY['f5']} -m recipes.m6_f5.run synth --ckpt {d['ckpt']} --weights {d['weights']} --variant "
                f"{d['variant']} --vocab {d['vocab']} --device cuda --texts {texts} --durations "
                f"experiments/m6_f5_durations/{set_}.json --out {out} --sr 16000")
    return f"{PY['omnivoice']} -m recipes.trackc.run synth --system {system} --device cuda --texts {texts} --out {out}"


def smoke_line(system: str) -> str:
    return (f"{PY['omnivoice']} -m recipes.trackc.run smoke --system {system} --device cuda --out "
            f"experiments/trackc_smoke/{system}")


def system_block(system: str, sets: Sequence[str], mms_oov: str = "error") -> list[str]:
    lines: list[str] = []
    for s in sets:
        lines.append(synth_line(system, s, mms_oov))
        lines.append(score_line(system, wav_dir(system, s), s, f"experiments/{system}/eval", True))
        lines.append(score_line(system, wav_dir(system, s), s, f"experiments/{system}/eval", False))
    return lines


def anchor_lines(names: Sequence[str], sets: Sequence[str]) -> list[str]:
    lines: list[str] = []
    for name, tmpl, asets in pins.ANCHORS:
        if name not in names:
            continue
        out_dir = "experiments/reference_audio" if name == "ground_truth" else f"experiments/{name}/eval"
        for s in sets:
            if s in asets:
                lines.append(score_line(name, tmpl.format(set=s), s, out_dir, True))
    return lines


def _retry(line: str, retry: tuple[int, int] | None) -> str:
    return line if retry is None else f"bash tools/cluster/retry.sh {int(retry[0])} {int(retry[1])} {line}"


def line_minutes(line: str) -> float:
    if " -m eval.score " in line:
        return MINUTES["score"]
    if " smoke " in line:
        return MINUTES["smoke"]
    if "recipes.m3m5_vits.run synth" in line:
        return MINUTES["mms_synth"]
    if "recipes.m6_f5.run synth" in line:
        return MINUTES["f5_synth"]
    if "recipes.trackc.run synth" in line:
        return MINUTES["omnivoice_synth"]
    return 0.0


def lane_hours(lines: Sequence[str]) -> float:
    return round(sum(line_minutes(ln) for ln in lines if ln.strip() and not ln.lstrip().startswith("#")) / 60.0, 2)


def queue_lines(systems: Sequence[str], sets: Sequence[str] = DEFAULT_SETS, *, anchors: bool = True,
                mms_oov: str = "error", retry: tuple[int, int] | None = None, decision: str = "D-04x",
                queue: str = "queues/trackc1") -> dict[str, list[str]]:
    """{"gpu0": [...], "gpu1": [...]}: header comments, then the lines of the approved `systems` (module docstring)."""
    systems = list(dict.fromkeys(systems))
    unknown = [s for s in systems if s not in pins.SYSTEMS]
    if unknown or not systems:
        raise RecipeError(f"unknown or no systems {unknown}; known: {sorted(pins.SYSTEMS)}")
    sets = list(dict.fromkeys(sets))
    for s in sets:
        texts_of(s)
    if mms_oov not in ("error", "drop"):
        raise RecipeError("--mms-oov must be error or drop")
    tag = Path(queue).name
    lane0: list[str] = []
    lane1: list[str] = []
    parts0: list[str] = []
    parts1: list[str] = []
    if "trackc_mms_zeroshot" in systems:
        lane0 += system_block("trackc_mms_zeroshot", sets, mms_oov)
        parts0.append("MMS zero-shot" + (" (--oov drop)" if mms_oov == "drop" else ""))
    if anchors:
        a0 = anchor_lines(LANE0_ANCHORS, sets)
        if a0:
            lane0 += a0
            parts0.append("anchors ground truth + Matcha B_full at -23 LUFS")
    if "trackc_omnivoice_design" in systems:      # last: an OmniVoice failure cannot block MMS or the anchors
        lane0.append(smoke_line("trackc_omnivoice_design"))
        lane0 += system_block("trackc_omnivoice_design", sets)
        parts0.append("then OmniVoice smoke + voice design (P0)")
    if "trackc_f5uz_fzref" in systems:
        lane1 += system_block("trackc_f5uz_fzref", sets)
        parts1.append("F5 Uzbek (mrmuminov, P1 = D-F5-6 reference, D-F5-5 durations, D-F5-9 settings, EMA weights)")
    if anchors:
        a1 = anchor_lines(LANE1_ANCHORS, sets)
        if a1:
            lane1 += a1
            parts1.append("anchors m6_f5 A/Asyl at -23 LUFS")
    if "trackc_omnivoice_fzref" in systems:
        lane1.append(smoke_line("trackc_omnivoice_fzref"))
        lane1 += system_block("trackc_omnivoice_fzref", sets)
        parts1.append("then OmniVoice with the P1 reference")
    lane0 = [_retry(ln, retry) for ln in lane0]
    lane1 = [_retry(ln, retry) for ln in lane1]
    submit = (f"UZTTS_FOREIGN_GPU_OK_MIB={FOREIGN_GPU_OK_MIB} bash tools/cluster/submit.sh {tag} {queue} "
              f"--time {TIME_LIMIT}")
    head0 = [f"# Track C evaluation ({decision}, recipes/trackc/README.md), lane 0: "
             + (", ".join(parts0) or "empty") + ".",
             "# TTS-Eval = data/tts_eval/tts_eval_v1.jsonl (D-037). Primary scoring --lufs -23 (<set>_scores_lufs23), "
             "sensitivity raw (<set>_scores). Relaxed check (D-038):",
             f"#   {submit}",
             f"# Planned lane time ~{lane_hours(lane0)} h (generated by python -m recipes.trackc.run plan-queue)."]
    head1 = [f"# Track C evaluation ({decision}), lane 1: " + (", ".join(parts1) or "empty") + ".",
             f"# Planned lane time ~{lane_hours(lane1)} h (generated by python -m recipes.trackc.run plan-queue)."]
    return {"gpu0": head0 + lane0, "gpu1": head1 + lane1}


def write_queue(out: Path, lanes: dict[str, list[str]]) -> dict[str, Any]:
    """Write <out>/gpu0.txt and gpu1.txt (UTF-8, no BOM, LF). An existing file must already hold exactly this text."""
    out = Path(out)
    texts = {lane: ("\n".join(lines) + "\n").encode("utf-8") for lane, lines in lanes.items()}
    for lane, data in texts.items():
        p = out / f"{lane}.txt"
        if p.exists() and p.read_bytes() != data:
            raise RecipeError(f"{p} exists with other content; queue files are append-only (tools/cluster/README). "
                              "Use a new --out or edit by hand before the first submit")
    out.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {}
    for lane, data in texts.items():
        p = out / f"{lane}.txt"
        if p.exists():
            status[lane] = "unchanged"
            continue
        p.write_bytes(data)
        status[lane] = "written"
    return {"out": out.as_posix(), "files": status,
            "lane_hours": {lane: lane_hours(lines) for lane, lines in lanes.items()}}
