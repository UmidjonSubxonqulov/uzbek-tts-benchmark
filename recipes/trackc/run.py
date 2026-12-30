"""CLI of Track C (D-034; recipes/trackc/README.md). Run from the repo root:

    python -m recipes.trackc.run download --model {omnivoice,f5uz} [--force]          # login node (network), envs/eval
    python -m recipes.trackc.run check-env --system trackc_omnivoice_design --write envs/trackc/omnivoice/check_env.json
    python -m recipes.trackc.run check-text --system <name> --texts <jsonl> [--write <json>]   # counts only
    python -m recipes.trackc.run card --system <name>                                  # -> experiments/<name>/trackc.json
    python -m recipes.trackc.run smoke --system <omnivoice system> --device cuda --out <dir>
    python -m recipes.trackc.run synth --system <omnivoice system> --texts <jsonl> --out <dir> [--ids FILE]
        [--device cuda] [--seed 1234] [--overwrite]
    python -m recipes.trackc.run levels --wavs <dir> [--refs <jsonl>] --write <json>
    python -m recipes.trackc.run plan-queue --systems ... [--no-anchors] [--mms-oov error|drop] --out queues/trackc1

Envs: download and levels in envs/eval; check-env, smoke, synth and the OmniVoice check-text in
envs/trackc/omnivoice; the MMS check-text and card in envs/vits; the F5-uz check-text and card in envs/f5. MMS and
F5-uz are synthesised by their own recipes (`synth` refuses them and prints the command). Model settings come only
from recipes/trackc/pins.py. Exit codes: 0 done, 1 error / aborted / smoke failed, 2 usage, 143 stopped by SIGTERM.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from recipes.m4_matcha.common import REPO_ROOT, RecipeError, log, write_json
from recipes.trackc import pins

EXIT_TERMINATED = 143


def _p(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_download(args) -> int:
    from recipes.trackc.download import download

    rec = download(args.model, REPO_ROOT, force=args.force)
    _print({k: {"size": v["size"], "sha256": v["sha256"]} for k, v in rec["files"].items()})
    return 0


def cmd_check_env(args) -> int:
    from recipes.trackc.envcheck import check_env

    if pins.system(args.system)["model"] != "omnivoice":
        raise RecipeError("check-env checks envs/trackc/omnivoice; MMS and F5-uz use envs/vits and envs/f5 as they are")
    _print(check_env(_p(args.write) if args.write else None, REPO_ROOT))
    return 0


def cmd_check_text(args) -> int:
    from recipes.trackc.text import run_check

    res = run_check(args.system, _p(args.texts), ids=_p(args.ids) if args.ids else None, root=REPO_ROOT,
                    tokenizer_dir="auto" if args.tokenizer_dir is None else (args.tokenizer_dir or None),
                    vocab=_p(args.vocab) if args.vocab else None)
    if args.write:
        write_json(_p(args.write), res)
    _print(res)
    return 0


def cmd_card(args) -> int:
    from recipes.trackc.card import card

    rec = card(args.system, REPO_ROOT, decision=args.decision)
    _print({"system": rec["system"], "written": f"experiments/{rec['system']}/trackc.json",
            "headers_match_pins": rec["model_files"].get("headers_match_pins"),
            "text_checks": sorted(rec["text"]["checks"]), "oov_decision": rec["text"].get("oov_decision")})
    return 0


def _refuse_other_recipe(system: str) -> int:
    from recipes.trackc import plan as PL

    d = pins.system(system)
    if d["model"] == "omnivoice":
        return 0
    log(f"ERROR: {system} is synthesised by {d['recipe']} in {d['env']}, e.g.:")
    for s in pins.SETS:
        print(PL.synth_line(system, s))
    return 1


def cmd_smoke(args) -> int:
    from recipes.trackc import omnivoice_synth as OS

    if _refuse_other_recipe(args.system):
        return 1
    rec = OS.smoke(args.system, _p(args.out), device=args.device, root=REPO_ROOT,
                   verify="all" if args.verify else "big")
    return 0 if rec["passed"] else 1


def cmd_synth(args) -> int:
    from recipes.trackc import omnivoice_synth as OS

    if _refuse_other_recipe(args.system):
        return 1
    rec = OS.synthesize(args.system, _p(args.texts), _p(args.out), ids=_p(args.ids) if args.ids else None,
                        device=args.device, seed=args.seed, overwrite=args.overwrite, root=REPO_ROOT,
                        verify="all" if args.verify else "big", max_fail_frac=args.max_fail_frac)
    return {"done": 0, "stopped": EXIT_TERMINATED}.get(rec["status"], 1)


def cmd_levels(args) -> int:
    from recipes.trackc.levels import levels

    res = levels(_p(args.wavs), _p(args.refs) if args.refs else None, REPO_ROOT)
    write_json(_p(args.write), res)
    _print(res)
    return 0


def cmd_plan_queue(args) -> int:
    from recipes.trackc import plan as PL
    from recipes.trackc import text as TXC

    if "trackc_mms_zeroshot" in args.systems:
        decided = TXC.oov_decision(TXC.collect_checks(REPO_ROOT).get("mms", {}))
        if decided is None:
            log("WARNING: the MMS check-text results of both sets are not under experiments/trackc/text_check/; the "
                f"OOV rule (D5) is not verified (--mms-oov {args.mms_oov})")
        elif decided != args.mms_oov:
            raise RecipeError(f"the MMS text checks give --oov {decided} (D5), not --mms-oov {args.mms_oov}")
    retry = tuple(args.retry) if args.retry else None
    lanes = PL.queue_lines(args.systems, args.sets, anchors=not args.no_anchors, mms_oov=args.mms_oov, retry=retry,
                           decision=args.decision, queue=Path(args.out).as_posix())
    _print(PL.write_queue(_p(args.out), lanes))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m recipes.trackc.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    systems = sorted(pins.SYSTEMS)

    p = sub.add_parser("download", help="pinned checkpoint files into models/trackc/<model>/hf (login node)")
    p.add_argument("--model", choices=("omnivoice", "f5uz"), required=True)
    p.add_argument("--force", action="store_true", help="fetch again even when a file already verifies")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("check-env", help="import / version / API / installed-source checks of envs/trackc/omnivoice")
    p.add_argument("--system", choices=pins.OMNIVOICE_SYSTEMS, default="trackc_omnivoice_design")
    p.add_argument("--write", default=None)
    p.set_defaults(fn=cmd_check_env)

    p = sub.add_parser("check-text", help="count-only text check of a system on a text set")
    p.add_argument("--system", choices=systems, required=True)
    p.add_argument("--texts", required=True, help="JSONL (id, text_norm), TSV or plain lines")
    p.add_argument("--ids", default=None)
    p.add_argument("--write", default=None, help="e.g. experiments/trackc/text_check/<model>_<set>.json")
    p.add_argument("--tokenizer-dir", default=None,
                   help="OmniVoice: tokenizer folder (default models/trackc/omnivoice/hf when present; '' = none)")
    p.add_argument("--vocab", default=None, help="F5-uz: model vocab.txt (default models/trackc/f5_uzbek/hf)")
    p.set_defaults(fn=cmd_check_text)

    p = sub.add_parser("card", help="system card -> experiments/<system>/trackc.json")
    p.add_argument("--system", choices=systems, required=True)
    p.add_argument("--decision", default="D-04x", help="the DECISIONS entry of Track C")
    p.set_defaults(fn=cmd_card)

    p = sub.add_parser("smoke", help="OmniVoice smoke: own sentences + determinism -> <out>/smoke.json")
    p.add_argument("--system", choices=systems, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--verify", action="store_true", help="re-hash every model file (default: the two safetensors)")
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("synth", help="OmniVoice synthesis -> <out>/<id>.wav (16 kHz PCM16) + synth.json")
    p.add_argument("--system", choices=systems, required=True)
    p.add_argument("--texts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ids", default=None, help="only these ids (one per line)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verify", action="store_true", help="re-hash every model file (default: the two safetensors)")
    p.add_argument("--max-fail-frac", type=float, default=0.05,
                   help="abort when more than max(10, this x items) utterances failed (a broken setup guard; "
                        "raising it needs a DECISIONS entry)")
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("levels", help="descriptive loudness / level audit of a wav folder (numbers only)")
    p.add_argument("--wavs", required=True)
    p.add_argument("--refs", default=None, help="JSONL whose ids select the wavs (only `id` is read)")
    p.add_argument("--write", required=True)
    p.set_defaults(fn=cmd_levels)

    p = sub.add_parser("plan-queue", help="queues/<tag>/gpu{0,1}.txt for the approved systems")
    p.add_argument("--systems", nargs="+", choices=systems, required=True)
    p.add_argument("--sets", nargs="+", choices=tuple(pins.SETS), default=list(pins.SETS))
    p.add_argument("--no-anchors", action="store_true")
    p.add_argument("--mms-oov", choices=("error", "drop"), default="error")
    p.add_argument("--retry", type=int, nargs=2, metavar=("ATTEMPTS", "WAIT_S"), default=None,
                   help="wrap every line in tools/cluster/retry.sh ATTEMPTS WAIT_S (default: no wrapper)")
    p.add_argument("--decision", default="D-04x")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_plan_queue)
    return ap


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # D-024
        os.environ.setdefault(k, "4")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except RecipeError as e:
        log(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
