"""PREREG 4 checkpoint selection: lowest CER of the selection ASR (LARGE char) on the 50 fixed val sentences.

The same rule for every run (PREREG 4 "all runs, the same rule"); only the way checkpoints, their synthesis folders
and the validation loss are found depends on the recipe (`--layout`, detected from `<run>/checkpoints` by default):

| layout | checkpoints | synthesis folder of step N (who writes it) | validation loss (tie rule) |
|---|---|---|---|
| matcha | `checkpoints/step=N.ckpt` | `selection/stepNNNNNNNN/` (`eval.select synth`, done.json) | TensorBoard `loss/val_epoch`, else `loss/val`, at the largest logged step <= N |
| vits | complete `checkpoints/checkpoint-N/` (recipes.m3m5_vits.checkpoints) | `selection/stepNNNNNNNN/` (`recipes.m3m5_vits.run synth --run ... --out <run>/selection`, done.json) | TensorBoard `loss/val` (val_loss_mel_kl) at the largest step <= N |
| f5 | `checkpoints/step=N.pt` | `synth/val50_step=NNNNNNNN/` (`recipes.m6_f5.run synth`, synth.json) | `val_loss.json` `steps[N].val_loss` (`run.py valloss`), exact step |

`--step-dirs DIR` (folders named `...step<N>`, `...step_<N>` or `...step=<N>` inside DIR) and `--val-loss SPEC`
(`tensorboard:<tag>[,<tag>...]`, `json:<file>` in the F5 format, `jsonl:<file>:<key>` rows with `step`, or `none`;
files relative to the run) override the layout. Every checkpoint of the layout must have a synthesised folder
(`--ckpts` restricts the set).

    envs/matcha/.venv/bin/python -m eval.select synth --run experiments/<run_id> \
        --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000 [--ckpts all | 5000 10000 ...]   # Matcha only
    envs/eval/.venv/bin/python -m eval.select score --run experiments/<run_id> [--layout auto|matcha|vits|f5]
    python -m eval.select pick --run experiments/<run_id>          # re-decide from existing scores (no GPU)
    python -m eval.select chosen --run experiments/<run_id>        # print the chosen checkpoint path

Queue placement: selection needs the finished vocoder (`g_00200000` appears only at the end of the 200k-step
HiFi-GAN run, about 41 h into queues/train1 lane 0) and a finished training run. Put the selection lines in their
own queue and job, submitted after the training job has ended; never insert them into a running or already
started queue (job.sbatch done-markers are per line number, and a failing line stops its lane).

`synth` (envs/matcha: Matcha + HiFi-GAN) synthesises the 50 ids of data/manifests/selection_val50_ids.txt (texts
`text_norm` from data/manifests/feruza_val.jsonl) for every saved `checkpoints/step=*.ckpt` with
`recipes.m4_matcha.synth.synthesize` in-process, i.e. exactly `run synth` (10 ODE steps, temperature 0.667, length
scale 1.0, denoiser 0.00025, per-utterance seed from the id, 16 kHz PCM16 via soxr VHQ) into
`<run>/selection/step<NNNNNNNN>/<id>.wav`, then writes `done.json` there. A checkpoint whose done.json matches (same
checkpoint file size / mtime, vocoder sha256, texts sha256, all wavs present) is skipped without loading anything.

`score` (envs/eval) scores every synthesised checkpoint with `large_char` through `eval.score` (rows in
`<step folder>/score_large_char/`, resumable; the ASR is loaded at most once, and only if some step has rows to
do), reads the validation loss, and writes `<run>/selection.json`. Every step's score folder is passed through
eval.score again (cheap when complete): a missing summary.json is rebuilt from config.json + rows, and a folder
whose audio changed since it was scored (eval.score AudioChanged) is moved to `score_large_char.stale-<time>` and
scored again. Outputs the synthesiser declared failed in its synth.json count as CER 1.0 (PREREG 4).

The selection ids file must be the frozen one (sha256 and 50 ids from data/manifests/freeze_train1.json, D-025), and
the val manifest must match its frozen sha256; `--allow-unfrozen` overrides both and is recorded.

Rule (PREREG 4): lowest corpus CER (sum of character errors / sum of reference characters over the 50 sentences,
score_norm on both sides, eval.metrics). All checkpoints share the same 50 references, so CER ties are ties of the
integer error counts (no float comparison). Ties go to the lower validation loss, then to the later step. A
checkpoint without a validation loss sorts after those with one at the val-loss stage. Only the layout's
checkpoints take part (not last.ckpt / on_exception.ckpt / model_last.pt). The run must be `completed` in run.json
(`--allow-incomplete` overrides, recorded). All steps must have been scored by one selection ASR identity (weights,
device type, effective precision; from each score folder's config.json). Transcripts never go into selection.json;
only ids, counts and rates.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.common import (REPO_ROOT, EvalError, file_fingerprint, iter_jsonl, log, read_ids, read_json, rel, resolve,
                         sha256_file, sha256_obj, stdout_utf8, utc_now, write_json)

SELECTION_IDS = "data/manifests/selection_val50_ids.txt"
VAL_MANIFEST = "data/manifests/feruza_val.jsonl"
FREEZE_FILE = "data/manifests/freeze_train1.json"
N_SELECTION = 50
VAL_LOSS_TAGS = ("loss/val_epoch", "loss/val")
STEP_CKPT_RE = re.compile(r"^step=(\d+)\.ckpt$")           # Matcha (Lightning ModelCheckpoint)
VITS_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")           # recipes.m3m5_vits.checkpoints.CKPT_RE
F5_CKPT_RE = re.compile(r"^step=(\d+)\.pt$")               # recipes.m6_f5.common.SNAPSHOT_RE
STEP_DIR_RE = re.compile(r"^(?:.*[_-])?step[=_-]?(\d+)$")
ASR = "large_char"
SCORE_DIR = "score_large_char"


# --------------------------------------------------------------------------------------------- layouts

@dataclass(frozen=True)
class Layout:
    name: str
    synth_root: str          # relative to the run
    synth_fmt: str           # folder name of step N
    val_loss: str            # default --val-loss spec
    done_files: tuple[str, ...]   # a synthesised folder has one of these

    def step_dir(self, run: Path, step: int) -> Path:
        return Path(run) / self.synth_root / self.synth_fmt.format(step=int(step))


LAYOUTS = {
    "matcha": Layout("matcha", "selection", "step{step:08d}", "tensorboard:" + ",".join(VAL_LOSS_TAGS),
                     ("done.json",)),
    "vits": Layout("vits", "selection", "step{step:08d}", "tensorboard:loss/val", ("done.json",)),
    "f5": Layout("f5", "synth", "val50_step={step:08d}", "json:val_loss.json", ("synth.json",)),
}


def checkpoints(run: Path, layout: str) -> dict[int, Path]:
    """{step: checkpoint path} of the layout's selectable checkpoints."""
    d = Path(run) / "checkpoints"
    out: dict[int, Path] = {}
    if layout == "vits":
        if d.is_dir():
            from recipes.m3m5_vits import checkpoints as CK          # standard library only

            out = {int(s): p for s, p in CK.synthesizable(d)}
    else:
        rx = STEP_CKPT_RE if layout == "matcha" else F5_CKPT_RE
        if d.is_dir():
            for p in d.iterdir():
                m = rx.match(p.name)
                if m and p.is_file():
                    out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def detect_layout(run: Path) -> str:
    d = Path(run) / "checkpoints"
    names = [p.name for p in d.iterdir()] if d.is_dir() else []
    kinds = sorted(k for k, rx in (("matcha", STEP_CKPT_RE), ("vits", VITS_CKPT_RE), ("f5", F5_CKPT_RE))
                   if any(rx.match(n) for n in names))
    if len(kinds) != 1:
        raise EvalError(f"{run}/checkpoints: cannot tell the recipe layout ({', '.join(kinds) or 'no checkpoint'}); "
                        "pass --layout matcha|vits|f5")
    return kinds[0]


def step_checkpoints(run: Path) -> dict[int, Path]:
    """Matcha `step=*.ckpt` checkpoints (kept for callers of the first version)."""
    return checkpoints(run, "matcha")


def step_dir(run: Path, step: int) -> Path:
    """The Matcha / VITS selection folder of a step."""
    return LAYOUTS["matcha"].step_dir(run, step)


def _step_of(name: str) -> int:
    m = re.search(r"(\d+)(?:\.\w+)?$", Path(str(name)).name)
    if not m:
        raise EvalError(f"--ckpts {name!r}: no step number")
    return int(m.group(1))


def wanted_steps(run: Path, ckpts: Sequence[str], layout: str = "matcha") -> dict[int, Path]:
    have = checkpoints(run, layout)
    if not have:
        raise EvalError(f"{run}/checkpoints has no {layout} checkpoint")
    if not ckpts or list(ckpts) == ["all"]:
        return have
    out: dict[int, Path] = {}
    for c in ckpts:
        step = _step_of(c)
        if step not in have:
            want = {"matcha": f"step={step:08d}.ckpt", "vits": f"checkpoint-{step}",
                    "f5": f"step={step:08d}.pt"}[layout]
            raise EvalError(f"no checkpoint {want} in {run}/checkpoints")
        out[step] = have[step]
    return dict(sorted(out.items()))


class Plan:
    """Where the checkpoints, synthesis folders and validation loss of one run are."""

    def __init__(self, run: Path, layout: str = "auto", step_dirs: str | None = None, val_loss: str | None = None):
        self.run = Path(run)
        self.layout = detect_layout(self.run) if layout in (None, "auto") else layout
        if self.layout not in LAYOUTS:
            raise EvalError(f"unknown layout {layout!r}")
        self.spec = LAYOUTS[self.layout]
        self.step_dirs_root = resolve(step_dirs) if step_dirs else None
        self.val_loss_spec = val_loss or self.spec.val_loss
        self._scanned: dict[int, Path] | None = None

    def dir_of(self, step: int) -> Path:
        if self.step_dirs_root is None:
            return self.spec.step_dir(self.run, step)
        if self._scanned is None:
            found: dict[int, list[Path]] = {}
            if self.step_dirs_root.is_dir():
                for p in self.step_dirs_root.iterdir():
                    m = STEP_DIR_RE.match(p.name)
                    if m and p.is_dir():
                        found.setdefault(int(m.group(1)), []).append(p)
            dup = {s: v for s, v in found.items() if len(v) > 1}
            if dup:
                s = min(dup)
                raise EvalError(f"{self.step_dirs_root}: {len(dup[s])} folders for step {s}")
            self._scanned = {s: v[0] for s, v in found.items()}
        return self._scanned.get(int(step), self.step_dirs_root / f"step{int(step):08d}")

    def synthesised(self, step: int) -> bool:
        d = self.dir_of(step)
        names = ("done.json", "synth.json") if self.step_dirs_root is not None else self.spec.done_files
        for n in names:
            if (d / n).is_file():
                if n == "synth.json":     # F5 writes it with status "running" before the first wav (integration)
                    status = (read_json(d / n, default={}) or {}).get("status")
                    if status not in (None, "completed"):
                        return False
                return True
        return False

    def synth_record(self, step: int) -> tuple[str | None, dict[str, Any]]:
        d = self.dir_of(step)
        for n in ("done.json", "synth.json"):
            if (d / n).is_file():
                return n, read_json(d / n, default={}) or {}
        return None, {}

    def describe(self) -> dict[str, Any]:
        return {"layout": self.layout, "step_dirs": rel(self.step_dirs_root) if self.step_dirs_root else
                f"<run>/{self.spec.synth_root}/{self.spec.synth_fmt}", "val_loss_source": self.val_loss_spec}


def check_run_complete(run: Path, allow_incomplete: bool) -> dict[str, Any]:
    rj = read_json(Path(run) / "run.json", default={}) or {}
    status = rj.get("status")
    if status != "completed" and not allow_incomplete:
        raise EvalError(f"{run}: run.json status is {status!r}, not 'completed'; selection needs the finished run "
                        "(--allow-incomplete to select among the checkpoints so far)")
    return {"status": status, "max_steps": rj.get("max_steps"), "steps": rj.get("steps")}


def check_frozen(ids_file: Path, manifest: Path, allow_unfrozen: bool,
                 freeze: Path | None = None) -> dict[str, Any]:
    """The selection ids file and the val manifest must be the frozen ones (D-025, freeze_train1.json): sha256 of
    the ids file, exactly N_SELECTION ids, sha256 of the manifest. `allow_unfrozen` lets another set through and
    is recorded in done.json / selection.json."""
    freeze = Path(freeze) if freeze is not None else REPO_ROOT / FREEZE_FILE
    frz = read_json(freeze, default={}) or {}
    ids = read_ids(ids_file)
    ids_sha = sha256_file(ids_file)
    man_sha = sha256_file(manifest)
    want_ids = frz.get("selection_val50_ids.txt")
    want_man = (frz.get("manifests") or {}).get(Path(manifest).name)
    problems = []
    if want_ids is None:
        problems.append(f"{freeze.name} has no selection_val50_ids.txt sha256")
    elif ids_sha != want_ids:
        problems.append(f"{Path(ids_file).name} sha256 {ids_sha[:12]} != frozen {want_ids[:12]}")
    if len(ids) != N_SELECTION:
        problems.append(f"{len(ids)} selection ids, PREREG 4 has {N_SELECTION}")
    if want_man is None:
        problems.append(f"{freeze.name} has no sha256 for {Path(manifest).name}")
    elif man_sha != want_man:
        problems.append(f"{Path(manifest).name} sha256 {man_sha[:12]} != frozen {want_man[:12]}")
    if problems and not allow_unfrozen:
        raise EvalError("selection set is not the frozen one: " + "; ".join(problems) + " (--allow-unfrozen to "
                        "select on another set, recorded)")
    return {"ids_file": rel(ids_file), "ids_file_sha256": ids_sha, "n_ids": len(ids),
            "manifest": rel(manifest), "manifest_sha256": man_sha, "freeze_file": rel(freeze),
            "frozen": not problems, "problems": problems, "allow_unfrozen": bool(allow_unfrozen)}


def selection_texts(root: Path, ids_file: Path, manifest: Path) -> list[tuple[str, str]]:
    ids = read_ids(ids_file)
    want = set(ids)
    found = {r["id"]: r["text_norm"] for r in iter_jsonl(manifest) if r.get("id") in want}
    missing = [i for i in ids if i not in found]
    if missing:
        raise EvalError(f"{len(missing)} selection ids are not in {manifest.name} (first: {missing[0]})")
    return [(i, found[i]) for i in ids]


def write_texts(run: Path, items: Sequence[tuple[str, str]]) -> Path:
    """`<run>/selection/texts.jsonl` (cluster only; experiments/*/ is not committed). Refuses a changed set."""
    import json

    path = Path(run) / "selection" / "texts.jsonl"
    text = "".join(json.dumps({"id": i, "text_norm": t}, ensure_ascii=False) + "\n" for i, t in items)
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise EvalError(f"{path} holds another selection text set; the selection ids or the val manifest "
                            "changed (move the old selection/ folder away to start over)")
        return path
    from eval.common import atomic_write_text

    atomic_write_text(path, text)
    return path


def _inputs(args: argparse.Namespace) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    ids_file, manifest = resolve(args.ids), resolve(args.manifest)
    frozen = check_frozen(ids_file, manifest, args.allow_unfrozen,
                          resolve(args.freeze) if getattr(args, "freeze", None) else None)
    return selection_texts(REPO_ROOT, ids_file, manifest), frozen


# --------------------------------------------------------------------------------------------- synth (envs/matcha)

def _done_ok(d: Path, ckpt: Path, voc_sha: str, texts_sha: str, ids: Sequence[str]) -> bool:
    done = read_json(d / "done.json", default=None)
    if not done:
        return False
    if (done.get("ckpt_fingerprint") != file_fingerprint(ckpt) or done.get("vocoder_sha256") != voc_sha
            or done.get("texts_sha256") != texts_sha):
        return False
    failed = set(done.get("failed_ids") or [])          # declared synthesis failures (no wav; CER 1.0 at scoring)
    return all((d / f"{i}.wav").is_file() or i in failed for i in ids)


def cmd_synth(args: argparse.Namespace, synthesize: Any = None) -> int:
    run = resolve(args.run)
    layout = detect_layout(run) if args.layout == "auto" else args.layout
    if layout != "matcha":
        raise EvalError(f"`eval.select synth` synthesises Matcha checkpoints only; a {layout} run is synthesised by "
                        "its recipe (see eval/README.md section 3), then scored with `eval.select score`")
    run_state = check_run_complete(run, args.allow_incomplete)
    items, frozen = _inputs(args)
    ids = [i for i, _ in items]
    texts = write_texts(run, items)
    texts_sha = sha256_file(texts)
    vocoder = resolve(args.vocoder)
    if not vocoder.is_file():
        raise EvalError(f"vocoder {vocoder} not found (the HiFi-GAN run must be finished: queue selection in its "
                        "own job after the training job, eval/README.md section 3)")
    voc_sha = sha256_file(vocoder)
    steps = wanted_steps(run, args.ckpts, "matcha")
    if synthesize is None:
        from recipes.m4_matcha.synth import synthesize
    n_done = n_skip = 0
    for step, ckpt in steps.items():
        d = step_dir(run, step)
        if _done_ok(d, ckpt, voc_sha, texts_sha, ids):
            n_skip += 1
            continue
        log(f"select synth: step {step} ({len(ids)} sentences) -> {rel(d)}")
        summary = synthesize(ckpt=ckpt, vocoder=vocoder, texts=texts, out=d, sr=16000, device=args.device)
        missing = [i for i in ids if not (d / f"{i}.wav").is_file()]
        declared = {f.get("id") for f in ((summary or {}).get("failures") or []) if isinstance(f, dict)}
        undeclared = [i for i in missing if i not in declared]
        if undeclared:
            raise EvalError(f"step {step}: {len(undeclared)} wavs missing after synthesis and not declared failed")
        write_json(d / "done.json", {
            "step": step, "ckpt": rel(ckpt), "ckpt_fingerprint": file_fingerprint(ckpt),
            "ckpt_sha256": (summary or {}).get("ckpt_sha256"), "ckpt_global_step": (summary or {}).get(
                "ckpt_global_step"), "vocoder": rel(vocoder), "vocoder_sha256": voc_sha, "texts_sha256": texts_sha,
            "n_wavs": len(ids) - len(missing), "failed_ids": sorted(missing),
            "params": (summary or {}).get("params"), "run_state": run_state,
            "selection_set": frozen, "finished_at": utc_now()})
        n_done += 1
    log(f"select synth: {n_done} checkpoints synthesised, {n_skip} already done ({rel(run)})")
    return 0


# --------------------------------------------------------------------------------------------- choice

def choose(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The PREREG 4 choice among rows {step, char_errors, ref_chars, val_loss (float | None)}.

    Lowest char_errors (all rows must share ref_chars, i.e. the same references), then lower val_loss (None sorts
    last), then the later step. Returns the chosen row plus `decided_by` (cer | val_loss | step) and the tie set."""
    if not rows:
        raise EvalError("no checkpoint to choose from")
    refs = {int(r["ref_chars"]) for r in rows}
    if len(refs) != 1:
        raise EvalError(f"checkpoints were scored against different references (ref_chars {sorted(refs)})")

    def vl(r: Mapping[str, Any]) -> float:
        v = r.get("val_loss")
        return float(v) if v is not None and math.isfinite(float(v)) else math.inf

    best_err = min(int(r["char_errors"]) for r in rows)
    tied = [r for r in rows if int(r["char_errors"]) == best_err]
    decided = "cer"
    if len(tied) > 1:
        best_vl = min(vl(r) for r in tied)
        tied_vl = [r for r in tied if vl(r) == best_vl]
        decided = "val_loss" if len(tied_vl) == 1 else "step"
        pick = max(tied_vl, key=lambda r: int(r["step"]))
    else:
        pick = tied[0]
    return {"chosen": dict(pick), "decided_by": decided, "cer_tie_steps": sorted(int(r["step"]) for r in tied)}


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def val_losses(run: Path, steps: Sequence[int], spec: str | Sequence[str] = VAL_LOSS_TAGS
               ) -> tuple[str | None, dict[int, tuple[float | None, int | None]]]:
    """(source used, {step: (val loss, step it was logged at)}) per the `--val-loss` spec (see the module doc).
    A sequence of tags (the first version's signature) means `tensorboard:<tags>`."""
    from eval import tbevents

    run = Path(run)
    none = {int(s): (None, None) for s in steps}
    if not isinstance(spec, str):
        spec = "tensorboard:" + ",".join(spec)
    kind, _, rest = spec.partition(":")

    def path_of(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else run / q

    if kind == "none":
        return None, none
    if kind == "tensorboard":
        for tag in [t for t in rest.split(",") if t]:
            series = tbevents.scalar_series(run / "tensorboard", tag)
            if series:
                return f"tensorboard:{tag}", {int(s): tbevents.value_at_or_before(series, int(s)) for s in steps}
        return None, none
    if kind == "json":
        d = read_json(path_of(rest), default=None)
        if d is None:
            return None, none
        table = d.get("steps", d) if isinstance(d, dict) else {}
        out: dict[int, tuple[float | None, int | None]] = {}
        for s in steps:
            v = table.get(str(int(s)))
            v = v.get("val_loss") if isinstance(v, dict) else v
            fv = _finite(v)
            out[int(s)] = (fv, int(s) if fv is not None else None)
        return f"json:{rest}", out
    if kind == "jsonl":
        file, sep, key = rest.rpartition(":")
        if not sep or not file or not key:
            raise EvalError(f"--val-loss {spec!r}: expected jsonl:<file>:<key>")
        p = path_of(file)
        if not p.is_file():
            return None, none
        series: dict[int, tuple[float, float]] = {}
        for n, r in enumerate(iter_jsonl(p)):
            fv = _finite(r.get(key))
            if r.get("step") is not None and fv is not None:
                series[int(r["step"])] = (fv, float(n))          # a later row for the same step wins
        if not series:
            return None, none
        return f"jsonl:{file}:{key}", {int(s): tbevents.value_at_or_before(series, int(s)) for s in steps}
    raise EvalError(f"--val-loss {spec!r}: expected tensorboard:<tags>, json:<file>, jsonl:<file>:<key> or none")


def _score_rows(d: Path, ids: Sequence[str]) -> dict[str, Any] | None:
    from eval.common import JsonlAppender
    from eval.metrics import corpus_rates

    rows = [r for r in JsonlAppender(d / SCORE_DIR / "utterances.jsonl").load() if r.get("judge") == ASR]
    by_id = {r["id"]: r for r in rows}
    if any(i not in by_id for i in ids):
        return None
    sel = [by_id[i] for i in ids]
    rates = corpus_rates(sel)
    rates["audio_failures"] = sum(1 for r in sel if r.get("audio_failure"))
    return rates


def _score_identity(d: Path) -> dict[str, Any] | None:
    cfg = read_json(d / SCORE_DIR / "config.json", default={}) or {}
    return ((cfg.get("judges") or {}).get(ASR) or {}).get("identity")


def decide(run: Path, steps: Sequence[int], ids: Sequence[str], *, run_state: Mapping[str, Any],
           extra: Mapping[str, Any] | None = None, plan: Plan | None = None,
           out_file: Path | None = None) -> dict[str, Any]:
    """Apply the PREREG 4 rule to scored steps and write `out_file` (default `<run>/selection.json`). Another
    `out_file` keeps a restricted secondary selection (e.g. an equal-steps contrast over `--ckpts`) apart from the
    primary one."""
    plan = plan or Plan(run, "matcha")
    source, vls = val_losses(run, steps, plan.val_loss_spec)
    ckpts = checkpoints(run, plan.layout)
    rows = []
    identities: dict[str, dict[str, Any]] = {}
    asr_info: dict[str, Any] = {}
    for s in steps:
        d = plan.dir_of(s)
        rates = _score_rows(d, ids)
        if rates is None:
            raise EvalError(f"step {s}: not scored yet (run `eval.select score`)")
        ident = _score_identity(d)
        if ident is None:
            raise EvalError(f"step {s}: {rel(d / SCORE_DIR)}/config.json has no selection ASR identity (run "
                            "`eval.select score` to rebuild it)")
        identities.setdefault(sha256_obj(ident), ident)
        if not asr_info:
            asr_info = ((read_json(d / SCORE_DIR / "summary.json", default={}) or {}).get("judges_info") or {}).get(
                ASR) or {}
        v, vstep = vls.get(int(s), (None, None))
        rec_name, rec = plan.synth_record(s)
        ck = ckpts.get(int(s))
        if (plan.layout == "matcha" and ck is not None and rec.get("ckpt_fingerprint")
                and rec["ckpt_fingerprint"] != file_fingerprint(ck)):
            raise EvalError(f"step {s}: {rel(ck)} changed after its selection synthesis; run `eval.select synth` "
                            "again (move the old step folder away first)")
        rows.append({"step": int(s), "cer": rates["cer"], "char_errors": rates["char_errors"],
                     "ref_chars": rates["ref_chars"], "wer": rates["wer"], "syler": rates["syler"],
                     "failures": rates["failures"], "audio_failures": rates["audio_failures"],
                     "val_loss": v, "val_loss_step": vstep,
                     "ckpt": rel(ck) if ck is not None else rec.get("ckpt"), "ckpt_sha256": rec.get("ckpt_sha256"),
                     "synth_dir": rel(d), "synth_record": rec_name,
                     "synth_record_sha256": sha256_file(d / rec_name) if rec_name else None})
    if len(identities) != 1:
        raise EvalError(f"the checkpoints of {rel(run)} were scored by {len(identities)} different selection ASR "
                        "identities (weights / device / precision); rescore them in one environment")
    res = choose(rows)
    out = {"run": rel(run), "rule": "PREREG 4: lowest CER (selection ASR large_char, 50 fixed val sentences); "
                                    "ties: lower val loss, then later step",
           **plan.describe(), "selection_asr": ASR, "selection_asr_identity": next(iter(identities.values())),
           "selection_asr_info": asr_info, "n_sentences": len(ids), "ids_sha256": sha256_obj(list(ids)),
           "val_loss_tag": source, "run_state": dict(run_state), "checkpoints": rows, **res,
           "chosen_step": res["chosen"]["step"], "chosen_ckpt": res["chosen"]["ckpt"], "decided_at": utc_now(),
           **dict(extra or {})}
    write_json(Path(out_file) if out_file is not None else Path(run) / "selection.json", out)
    log(f"select: {rel(run)} -> step {out['chosen_step']} (CER {res['chosen']['cer']:.4f}, decided by "
        f"{res['decided_by']}, {len(rows)} checkpoints, val loss {source})")
    return out


class _LazyJudge:
    """Loads the selection ASR on first use, so a run whose steps are all scored loads nothing."""

    def __init__(self, load: Any):
        self._load = load
        self.judge: Any = None

    def _get(self) -> Any:
        if self.judge is None:
            self.judge = self._load()
        return self.judge

    @property
    def max_seconds(self) -> float | None:
        return getattr(self._get(), "max_seconds", None)

    def identity(self) -> dict[str, Any]:
        return self._get().identity()

    def info(self) -> dict[str, Any]:
        return self._get().info()

    def transcribe_waves(self, waves: Any, batch: int | None = None) -> list[str]:
        return self._get().transcribe_waves(waves, batch=batch)

    def close(self) -> None:
        if self.judge is not None:
            self.judge.close()
            self.judge = None


def _plan(args: argparse.Namespace, run: Path) -> Plan:
    return Plan(run, getattr(args, "layout", "auto"), getattr(args, "step_dirs", None),
                getattr(args, "val_loss", None))


def _extra(args: argparse.Namespace, frozen: Mapping[str, Any]) -> dict[str, Any]:
    return {"allow_incomplete": bool(args.allow_incomplete), "selection_set": dict(frozen)}


def cmd_score(args: argparse.Namespace, judge: Any = None) -> int:
    from eval import score as SC

    run = resolve(args.run)
    plan = _plan(args, run)
    run_state = check_run_complete(run, args.allow_incomplete)
    items, frozen = _inputs(args)
    ids = [i for i, _ in items]
    steps = list(wanted_steps(run, args.ckpts, plan.layout))
    not_synth = [s for s in steps if not plan.synthesised(s)]
    if not_synth:
        hint = ("`eval.select synth` in envs/matcha" if plan.layout == "matcha" and plan.step_dirs_root is None
                else f"the {plan.layout} recipe's synthesis of the selection set")
        raise EvalError(f"{len(not_synth)} checkpoints are not synthesised yet (first step {not_synth[0]}, expected "
                        f"{rel(plan.dir_of(not_synth[0]))}); run {hint} first")
    def load() -> Any:
        from eval.judges import load_judge

        return load_judge(ASR, device=args.device, verify=not args.no_verify)

    lazy = judge if judge is not None else _LazyJudge(load)
    try:
        for s in steps:
            d = plan.dir_of(s)
            kw = dict(wavs=d, refs=items, judges=[ASR], out=d / SCORE_DIR, loaded={ASR: lazy},
                      system=f"{run.name}@step{s}", refs_label="selection_val50", missing="error")
            try:
                SC.score(**kw)
            except SC.AudioChanged as err:
                stale = d / f"{SCORE_DIR}.stale-{utc_now().replace(':', '')}"
                log(f"select score: step {s}: {err}; moving the old scores to {rel(stale)} and scoring again")
                (d / SCORE_DIR).rename(stale)
                SC.score(**kw)
    finally:
        if judge is None:
            lazy.close()
    decide(run, steps, ids, run_state=run_state, extra=_extra(args, frozen), plan=plan)
    return 0


def cmd_pick(args: argparse.Namespace) -> int:
    run = resolve(args.run)
    plan = _plan(args, run)
    run_state = check_run_complete(run, args.allow_incomplete)
    items, frozen = _inputs(args)
    decide(run, list(wanted_steps(run, args.ckpts, plan.layout)), [i for i, _ in items], run_state=run_state,
           extra=_extra(args, frozen), plan=plan, out_file=resolve(args.out) if args.out else None)
    return 0


def cmd_chosen(args: argparse.Namespace) -> int:
    """Print the chosen checkpoint path (for `--ckpt "$(... eval.select chosen --run R)"` in a queue line)."""
    run = resolve(args.run)
    sel = read_json(resolve(args.selection) if args.selection else run / "selection.json", default=None)
    if not sel or not sel.get("chosen_ckpt"):
        raise EvalError(f"{run}/selection.json missing or without a choice; run `eval.select score` first")
    ckpt = resolve(sel["chosen_ckpt"])
    if not ckpt.exists():
        raise EvalError(f"chosen checkpoint {ckpt} does not exist")
    print(rel(ckpt))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m eval.select", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("chosen", help="print the chosen checkpoint of a run (from selection.json)")
    p.add_argument("--run", required=True)
    p.add_argument("--selection", default=None, help="selection file (default <run>/selection.json)")
    p.set_defaults(fn=cmd_chosen)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--run", required=True, help="experiments/<run_id>")
        p.add_argument("--layout", choices=("auto", *LAYOUTS), default="auto")
        p.add_argument("--ckpts", nargs="+", default=["all"], help="all (default) or steps / checkpoint names")
        p.add_argument("--ids", default=SELECTION_IDS)
        p.add_argument("--manifest", default=VAL_MANIFEST)
        p.add_argument("--freeze", default=None, help=f"frozen hashes (default {FREEZE_FILE})")
        p.add_argument("--allow-unfrozen", action="store_true", help="accept an ids file / val manifest that is "
                                                                     "not the frozen one (recorded)")
        p.add_argument("--allow-incomplete", action="store_true")
        p.add_argument("--device", default=None)

    def where(p: argparse.ArgumentParser) -> None:
        p.add_argument("--step-dirs", default=None, help="folder holding the per-step synthesis folders "
                                                         "(...step<N>, ...step_<N>, ...step=<N>)")
        p.add_argument("--val-loss", default=None, help="tensorboard:<tag>[,<tag>] | json:<file> | "
                                                        "jsonl:<file>:<key> | none (default: the layout's)")

    p = sub.add_parser("synth", help="(envs/matcha) synthesise the selection sentences for every checkpoint")
    common(p)
    p.add_argument("--vocoder", required=True, help="HiFi-GAN generator file (g_XXXXXXXX)")
    p.set_defaults(fn=cmd_synth)
    p = sub.add_parser("score", help="(envs/eval) CER of every checkpoint with large_char, then selection.json")
    common(p)
    where(p)
    p.add_argument("--no-verify", action="store_true")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("pick", help="re-apply the rule to existing scores (no GPU)")
    common(p)
    where(p)
    p.add_argument("--out", default=None, help="write the choice here instead of <run>/selection.json (a "
                                               "secondary selection over --ckpts, e.g. equal steps)")
    p.set_defaults(fn=cmd_pick)
    return ap


def main(argv: list[str] | None = None) -> int:
    stdout_utf8()
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except EvalError as e:
        print(f"{utc_now()} ERROR: {e}", file=sys.stderr, flush=True)   # stderr: `chosen` output stays clean
        return 1


if __name__ == "__main__":
    sys.exit(main())
