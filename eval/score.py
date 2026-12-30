"""Score a directory of system outputs with the ASR judges (PREREG 3-5): resumable, deterministic, per-utterance.

    python -m eval.score --wavs <dir of <id>.wav> --refs <jsonl with id, text_norm> \
        --judges gigaam navai core_char --out <dir> [--system NAME] [--device cuda] [--batch navai=16] \
        [--batch-policy fixed|duration] [--lufs -23] [--missing error|fail] [--ids <file>] \
        [--synth-json auto|none|PATH] [--ref-field text_norm]

Outputs in <out>:
- `utterances.jsonl`: one row per (id, judge): `hyp_raw` (the judge's text), `hyp` (score_norm form), the counts
  `char_errors ref_chars word_errors ref_words syl_errors ref_syls` (eval.metrics), `cer`, `failure` (CER > 0.5),
  `hyp_chars`, `syl_fallback_words`, `duration_s`, `audio_failure`, `audio_flags`, `judge_flags`, `text_flags`, and
  `strict` (the same counts under `score_norm_strict`, the PREREG 3 list alone: the sensitivity analysis of
  eval/textnorm.py). No reference text is written (FeruzaSpeech licence); references are only hashed.
- `config.json`: what the rows depend on (reference hash and field, scoring-normalization hashes, loudness rule,
  the audio fingerprint, per-judge batch / precision / batch policy, and per judge the `identity` recorded at its
  first load: weights sha256, device type and EFFECTIVE precision). A rerun with other settings, another judge
  identity (e.g. CPU instead of CUDA) or changed audio is refused (use a new --out).
- `summary.json`: per judge corpus CER / WER / SylER / failure rate (sums of counts) and the same under the strict
  form, the macro CER over the PREREG judges, audio failure and flag counts, judge provenance, wall time, RTF and
  peak VRAM per session. It can always be rebuilt from config.json + utterances.jsonl (a rerun does that).

Resume: rows already in utterances.jsonl are kept; a judge with nothing left to do is not even loaded. Batches are
formed over ALL ids of the reference set (sorted by id) and never depend on what is already done, so an
interrupted run gives exactly the rows of an uninterrupted one.

Batching (see eval/judges.py for why): `fixed` (default) cuts the sorted ids into chunks of the judge's batch size
(CTC judges 1, navai 16 with fixed-shape padding); `duration` sorts by duration and fills batches up to
`--batch-seconds` of padded audio (faster for CTC judges at batch > 1, but hypotheses then depend on which clips
share a batch; use it only for exploratory runs).

Failures (PREREG 4: an empty or non-finite output counts as CER 1.0). Such an output is never given to a judge;
its hypothesis is "" for every judge:
- an empty, non-finite or unreadable file, or a PCM file with the NaN trace (eval.audio `nonfinite_pcm`);
- an id the synthesiser declared failed in `<wavs>/synth.json` `failures` and did not write (VITS: a list of
  {"id", "reason"}; F5: {id: reason}; `--synth-json` chooses another file or `none`): `audio_failure`
  `synth_failed`, flag `synth_reason=<label>`. If a wav exists for such an id, the wav is scored (counted in the
  summary as `synth_listed_but_wav_present`);
- a missing wav that synth.json does not declare stops the run by default (`--missing error`: an unfinished
  synthesis is not a TTS failure); `--missing fail` scores it as `missing` (CER 1.0).
A clip longer than a judge can decode (GigaAM: 199 s, its rotary position table) gets hyp "" from that judge with
the judge flag `too_long_for_judge` (CER 1.0), the same rule for every system.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from eval.common import (EvalError, JsonlAppender, log, read_ids, read_json, read_refs, rel, resolve,
                         sha256_file, sha256_obj, stdout_utf8, utc_now, write_json)

ROWS = "utterances.jsonl"
CONFIG = "config.json"
SUMMARY = "summary.json"
SYNTH_JSON = "synth.json"
POLICIES = ("fixed", "duration")
RATE_KEYS = ("cer", "wer", "syler", "failure_rate")
CONFIG_KEYS = ("refs_sha256", "ref_field", "lufs", "min_seconds", "scoring_version", "scoring_files_sha256",
               "missing")


class AudioChanged(EvalError):
    """The audio (or the synthesiser's failure list) differs from what the existing rows were scored on."""


def _judges_mod():
    from eval import judges as J

    return J


def plan_batches(ids: Sequence[str], size: int, policy: str = "fixed", durations: Mapping[str, float] | None = None,
                 budget_s: float = 160.0) -> list[list[str]]:
    """Batches of ids for one judge over the WHOLE id set (independent of what is already done)."""
    order = sorted(ids)
    size = max(1, int(size))
    if policy == "fixed" or size == 1:
        return [order[i:i + size] for i in range(0, len(order), size)]
    if policy != "duration":
        raise EvalError(f"unknown batch policy {policy!r}")
    if durations is None:
        raise EvalError("the duration policy needs durations")
    by_len = sorted(order, key=lambda i: (-float(durations.get(i, 0.0)), i))
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_max = 0.0
    for i in by_len:
        d = float(durations.get(i, 0.0))
        new_max = max(cur_max, d)
        if cur and (new_max * (len(cur) + 1) > budget_s or len(cur) >= size):
            batches.append(cur)
            cur, new_max = [], d
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def _durations(paths: Mapping[str, Path]) -> dict[str, float]:
    import soundfile as sf

    out = {}
    for uid, p in paths.items():
        try:
            info = sf.info(str(p))
            out[uid] = info.frames / float(info.samplerate)
        except Exception:  # noqa: BLE001 - unreadable / missing files are failures later; sort them last
            out[uid] = 0.0
    return out


def synth_failures(path: Path | None) -> dict[str, str]:
    """{id: reason label} from a recipe's synth.json `failures` (list of {"id", "reason"} dicts, list of ids, or
    {id: reason}); {} when the file does not exist or has no `failures`."""
    from eval.audio import safe_reason

    if path is None or not Path(path).is_file():
        return {}
    rec = read_json(Path(path), default={}) or {}
    raw = rec.get("failures") if isinstance(rec, dict) else None
    if raw is None:
        return {}
    out: dict[str, Any] = {}
    if isinstance(raw, dict):
        for uid, reason in raw.items():
            out[str(uid)] = reason.get("reason") if isinstance(reason, dict) else reason
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("id") is not None:
                out[str(item["id"])] = item.get("reason")
            elif isinstance(item, str):
                out[item] = "failed"
            else:
                raise EvalError(f"{path}: unreadable `failures` entry of type {type(item).__name__}")
    else:
        raise EvalError(f"{path}: `failures` must be a list or a dict")
    return {k: safe_reason(v) for k, v in out.items()}


def audio_fingerprint(paths: Mapping[str, Path], failed: Mapping[str, str]) -> str:
    """Identity of the scored audio: (id, size, mtime_ns) of every wav, or (id, None, synth reason) for an absent
    one. Rows are only valid for this audio; eval.score refuses to resume on other audio (AudioChanged)."""
    items: list[list[Any]] = []
    for uid in sorted(paths):
        try:
            st = Path(paths[uid]).stat()
            items.append([uid, int(st.st_size), int(st.st_mtime_ns)])
        except FileNotFoundError:
            items.append([uid, None, failed.get(uid)])
    return sha256_obj(items)


def _judge_settings(name: str, batch: Mapping[str, int], precision: Mapping[str, str], policy: str) -> dict[str, Any]:
    J = _judges_mod()
    return {"batch": int(batch.get(name) or J.DEFAULT_BATCH[name]),
            "precision": precision.get(name) or J.DEFAULT_PRECISION[name], "batch_policy": policy}


def _check_config(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    old = read_json(out / CONFIG, default=None)
    if not old:
        write_json(out / CONFIG, cfg)
        return cfg
    for key in CONFIG_KEYS:
        if old.get(key) != cfg.get(key):
            raise EvalError(f"{out} was scored with another {key}; use a new --out")
    if old.get("audio_fingerprint") != cfg.get("audio_fingerprint"):
        raise AudioChanged(f"{out}: the audio in {cfg.get('wavs')} (or its synth.json failure list) changed since "
                           "these rows were written; use a new --out")
    merged = dict(old)
    merged.setdefault("judges", {})
    for name, settings in cfg["judges"].items():
        prev = merged["judges"].get(name)
        if prev is not None:
            same = {k: prev.get(k) for k in settings}
            if same != settings:
                raise EvalError(f"{out}: judge {name} was run with {same}, now {settings}; use a new --out")
        else:
            merged["judges"][name] = settings
    write_json(out / CONFIG, merged)
    return merged


def _row(uid: str, judge: str, hyp_raw: str, ref: str, ref_strict: str, clip_info: dict[str, Any],
         judge_flags: list[str]) -> dict[str, Any]:
    from eval.metrics import COUNT_FIELDS, utterance_counts
    from eval.textnorm import score_norm_strict, score_norm_with_flags

    hyp, flags = score_norm_with_flags(hyp_raw)
    c = utterance_counts(ref, hyp)
    hyp_s = score_norm_strict(hyp_raw)
    cs = utterance_counts(ref_strict, hyp_s)
    strict = {"hyp": hyp_s, **{k: cs[k] for k in COUNT_FIELDS}, "cer": cs["cer"], "failure": cs["failure"]}
    return {"id": uid, "judge": judge, "hyp_raw": hyp_raw, "hyp": hyp, **c, **clip_info, "judge_flags": judge_flags,
            "text_flags": flags, "strict": strict}


def summarize(rows: Sequence[Mapping[str, Any]], ids: Sequence[str], judges: Sequence[str]) -> dict[str, Any]:
    from eval.judges import PREREG_JUDGES
    from eval.metrics import corpus_rates

    idset = set(ids)
    per: dict[str, Any] = {}
    for j in judges:
        rj = [r for r in rows if r["judge"] == j and r["id"] in idset]
        rates = corpus_rates(rj)
        rates["complete"] = len({r["id"] for r in rj}) == len(idset)
        rates["text_flags"] = dict(Counter(f for r in rj for f in r.get("text_flags") or []))
        rates["judge_flags"] = dict(Counter(f for r in rj for f in r.get("judge_flags") or []))
        rates["empty_hypotheses"] = sum(1 for r in rj if not r["hyp"])
        strict_rows = [r["strict"] for r in rj if r.get("strict")]
        if len(strict_rows) == len(rj):
            rates["strict"] = corpus_rates(strict_rows)
        per[j] = rates
    pj = [j for j in PREREG_JUDGES if j in per and per[j]["complete"]]
    macro: dict[str, Any] = {"judges": pj, "complete": len(pj) == len(PREREG_JUDGES)}
    if pj:
        for k in RATE_KEYS:
            macro[k] = sum(per[j][k] for j in pj) / len(pj)
        if all("strict" in per[j] for j in pj):
            macro["strict"] = {k: sum(per[j]["strict"][k] for j in pj) / len(pj) for k in RATE_KEYS}
    first: dict[str, Mapping[str, Any]] = {}
    for r in rows:
        if r["id"] in idset:
            first.setdefault(r["id"], r)
    audio = {"n": len(first),
             "failures": dict(Counter(r["audio_failure"] for r in first.values() if r.get("audio_failure"))),
             "flags": dict(Counter(f for r in first.values() for f in r.get("audio_flags") or [])),
             "duration_s_total": round(sum(float(r.get("duration_s") or 0.0) for r in first.values()), 3)}
    return {"judges": per, "macro": macro, "audio": audio, "n_ids": len(idset)}


def score(*, wavs: Path, refs: Sequence[tuple[str, str]], judges: Sequence[str], out: Path,
          judge_factory: Callable[[str], Any] | None = None, loaded: Mapping[str, Any] | None = None,
          batch: Mapping[str, int] | None = None, precision: Mapping[str, str] | None = None,
          policy: str = "fixed", batch_seconds: float = 160.0, lufs: float | None = None, missing: str = "error",
          device: str | None = None, model_dirs: Mapping[str, str] | None = None, verify: bool = True,
          system: str | None = None, refs_label: str | None = None, synth_json: Path | str | None = "auto",
          ref_field: str = "text_norm") -> dict[str, Any]:
    """Score `wavs/<id>.wav` for every (id, reference) with every judge; see the module docstring.

    `loaded` maps a judge name to an already loaded judge (or any object with identity / info / transcribe_waves,
    e.g. a lazy loader); it is used only when that judge has pending rows and it is not closed here."""
    from eval.audio import MIN_SECONDS, load_clip, synth_failure_clip
    from eval.textnorm import provenance, score_norm, score_norm_strict

    J = _judges_mod()
    batch, precision, model_dirs = dict(batch or {}), dict(precision or {}), dict(model_dirs or {})
    loaded = dict(loaded or {})
    if policy not in POLICIES:
        raise EvalError(f"--batch-policy must be one of {POLICIES}")
    if missing not in ("error", "fail"):
        raise EvalError("--missing must be 'error' or 'fail'")
    for j in judges:
        if j not in J.NAMES:
            raise EvalError(f"unknown judge {j!r}")
    wavs, out = Path(wavs), Path(out)
    ref_norm = {uid: score_norm(text) for uid, text in refs}
    ref_strict = {uid: score_norm_strict(text) for uid, text in refs}
    empty = [uid for uid in ref_norm if not ref_norm[uid] or not ref_strict[uid]]
    if empty:
        raise EvalError(f"{len(empty)} references are empty after score_norm (first: {empty[0]})")
    ids = sorted(ref_norm)
    paths = {uid: wavs / f"{uid}.wav" for uid in ids}
    if synth_json == "auto":
        sj: Path | None = wavs / SYNTH_JSON
    elif synth_json in (None, "none"):
        sj = None
    else:
        sj = Path(synth_json)
        if not sj.is_file():
            raise EvalError(f"--synth-json {sj} does not exist")
    declared = synth_failures(sj)
    absent = [uid for uid in ids if not paths[uid].is_file()]
    failed = {uid: declared[uid] for uid in absent if uid in declared}
    undeclared = [uid for uid in absent if uid not in failed]
    if undeclared and missing == "error":
        raise EvalError(f"{len(undeclared)} of {len(ids)} wavs are missing in {wavs} (first: {undeclared[0]}.wav) "
                        "and not declared failed in a synth.json; finish the synthesis, or pass --missing fail to "
                        "score them as failures")
    listed_with_wav = sum(1 for uid in ids if uid in declared and uid not in failed)
    prov = provenance()
    cfg = {"created_at": utc_now(), "wavs": rel(wavs), "refs": refs_label, "ref_field": ref_field, "system": system,
           "refs_sha256": sha256_obj(sorted((u, ref_norm[u], ref_strict[u]) for u in ids)), "n_ids": len(ids),
           "lufs": lufs, "min_seconds": MIN_SECONDS, "missing": missing, "scoring_version": prov["scoring_version"],
           "scoring_files_sha256": prov["files_sha256"],
           "synth_json": rel(sj) if sj is not None and sj.is_file() else None,
           "audio_fingerprint": audio_fingerprint(paths, failed),
           "judges": {j: _judge_settings(j, batch, precision, policy) for j in judges}}
    out.mkdir(parents=True, exist_ok=True)
    cfg = _check_config(out, cfg)
    store = JsonlAppender(out / ROWS)
    rows = store.load()
    done = {(r["judge"], r["id"]) for r in rows}
    prev_summary = read_json(out / SUMMARY, default={}) or {}
    judges_info = dict(prev_summary.get("judges_info") or {})
    sessions = list(prev_summary.get("sessions") or [])
    durations = _durations(paths) if policy == "duration" else {}

    def clip_of(uid: str) -> Any:
        if uid in failed:
            return synth_failure_clip(uid, paths[uid], failed[uid])
        return load_clip(paths[uid], uid, lufs=lufs)

    for j in judges:
        pending = [uid for uid in ids if (j, uid) not in done]
        if not pending:
            log(f"score {j}: all {len(ids)} ids done")
            continue
        settings = cfg["judges"][j]
        own = j not in loaded
        import torch

        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t_load = time.time()
        if own:
            if judge_factory is not None:
                judge = judge_factory(j)
            else:
                judge = J.load_judge(j, model_dir=model_dirs.get(j), device=device, precision=settings["precision"],
                                     batch=settings["batch"], verify=verify)
        else:
            judge = loaded[j]
        ident = judge.identity()
        if settings.get("identity") is None:
            settings["identity"] = ident                # recorded before any row of this judge is written
            write_json(out / CONFIG, cfg)
        elif settings["identity"] != ident:
            if own:
                judge.close()
            raise EvalError(f"{out}: judge {j} now runs as {ident}, the earlier rows were written by "
                            f"{settings['identity']}; use a new --out (or the same device / precision / weights)")
        load_s = time.time() - t_load
        max_s = getattr(judge, "max_seconds", None)
        pend = set(pending)
        n_new = 0
        audio_s = wall_s = 0.0
        log(f"score {j}: {len(pending)} of {len(ids)} ids to do (batch {settings['batch']}, {policy})")
        for chunk in plan_batches(ids, settings["batch"], policy, durations, batch_seconds):
            if not pend.intersection(chunk):
                continue
            clips = [clip_of(uid) for uid in chunk]
            too_long = {c.uid for c in clips if c.failure is None and max_s is not None and c.duration_s > max_s}
            ok = [c for c in clips if c.failure is None and c.uid not in too_long]
            t0 = time.time()
            texts = judge.transcribe_waves([c.wave for c in ok], batch=settings["batch"]) if ok else []
            wall_s += time.time() - t0
            audio_s += sum(c.duration_s for c in ok)
            hyp = {c.uid: t for c, t in zip(ok, texts)}
            new = [_row(c.uid, j, hyp.get(c.uid, ""), ref_norm[c.uid], ref_strict[c.uid], c.info(),
                        ["too_long_for_judge"] if c.uid in too_long else [])
                   for c in clips if c.uid in pend]
            store.append(new)
            n_new += len(new)
            pend.difference_update(c.uid for c in clips)
        sess = {"judge": j, "end": utc_now(), "rows_written": n_new, "load_s": round(load_s, 2),
                "decode_wall_s": round(wall_s, 2), "audio_s": round(audio_s, 2),
                "rtf": round(wall_s / audio_s, 5) if audio_s else None, "identity": ident}
        if cuda:
            sess["peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        judges_info[j] = judge.info()
        sessions.append(sess)
        if own:
            judge.close()
            del judge
        log(f"score {j}: {n_new} rows written, RTF {sess['rtf']}")
    for j, settings in cfg["judges"].items():
        info = dict(judges_info.get(j) or {"rebuilt_from": CONFIG})
        info["identity"] = settings.get("identity")
        judges_info[j] = info
    rows = store.load()
    summary = {"updated_at": utc_now(), "system": system, "wavs": rel(wavs), "refs": refs_label,
               **summarize(rows, ids, list(cfg["judges"])), "judges_info": judges_info, "sessions": sessions,
               "config": cfg}
    summary["audio"]["synth_declared_failures"] = len(failed)
    summary["audio"]["synth_listed_but_wav_present"] = listed_with_wav
    write_json(out / SUMMARY, summary)
    return summary


def _kv(items: Sequence[str], cast: Callable[[str], Any], what: str, allow_plain: bool = False) -> dict[str, Any]:
    J = _judges_mod()
    out: dict[str, Any] = {}
    for it in items or []:
        if "=" in it:
            k, v = it.split("=", 1)
            if k not in J.NAMES:
                raise EvalError(f"--{what} {it}: unknown judge {k!r}")
            out[k] = cast(v)
        elif allow_plain:
            for k in J.NAMES:
                out.setdefault(k, cast(it))
        else:
            raise EvalError(f"--{what} expects judge=value, got {it!r}")
    return out


def build_parser() -> argparse.ArgumentParser:
    J = _judges_mod()
    ap = argparse.ArgumentParser(prog="python -m eval.score", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wavs", required=True, help="directory with <id>.wav (16 kHz system output)")
    ap.add_argument("--refs", required=True, help="JSONL with id and text_norm (or TSV id<TAB>text_norm)")
    ap.add_argument("--ref-field", default="text_norm", help="reference field of a JSONL --refs file (PREREG 3: "
                                                             "text_norm); required in every record, recorded")
    ap.add_argument("--judges", nargs="+", choices=J.NAMES, default=list(J.PREREG_JUDGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default=None, help="score only these ids (one per line)")
    ap.add_argument("--system", default=None, help="label recorded in summary.json")
    ap.add_argument("--device", default=None, help="default: cuda when available; a GPU lane without CUDA is an "
                                                   "error, pass cpu explicitly to run on the CPU")
    ap.add_argument("--batch", action="append", default=[], help="judge=N (or N for every judge)")
    ap.add_argument("--precision", action="append", default=[], help="judge=P (gigaam upstream|fp32, navai "
                                                                       "fp32|bf16, *_char auto|bf16|fp32)")
    ap.add_argument("--model-dir", action="append", default=[], help="judge=PATH (default models/eval/<judge>)")
    ap.add_argument("--batch-policy", choices=POLICIES, default="fixed")
    ap.add_argument("--batch-seconds", type=float, default=160.0, help="padded seconds per batch (duration policy)")
    ap.add_argument("--lufs", type=float, default=None, help="loudness-normalize every clip first (off by default)")
    ap.add_argument("--missing", choices=("error", "fail"), default="error")
    ap.add_argument("--synth-json", default="auto", help="failure list of the synthesiser: auto (<wavs>/synth.json "
                                                         "when present), none, or a path")
    ap.add_argument("--no-verify", action="store_true", help="do not re-hash the judge weights at load")
    return ap


def main(argv: list[str] | None = None) -> int:
    stdout_utf8()
    args = build_parser().parse_args(argv)
    try:
        refs_path = resolve(args.refs)
        refs = read_refs(refs_path, field=args.ref_field)
        if args.ids:
            want = read_ids(resolve(args.ids))
            have = dict(refs)
            missing = [i for i in want if i not in have]
            if missing:
                raise EvalError(f"{len(missing)} --ids are not in {refs_path.name} (first: {missing[0]})")
            refs = [(i, have[i]) for i in want]
        synth_json = args.synth_json if args.synth_json in ("auto", "none") else resolve(args.synth_json)
        summary = score(wavs=resolve(args.wavs), refs=refs, judges=args.judges, out=resolve(args.out),
                        batch=_kv(args.batch, int, "batch", allow_plain=True),
                        precision=_kv(args.precision, str, "precision"),
                        model_dirs=_kv(args.model_dir, str, "model-dir"), policy=args.batch_policy,
                        batch_seconds=args.batch_seconds, lufs=args.lufs, missing=args.missing, device=args.device,
                        verify=not args.no_verify, system=args.system,
                        refs_label=f"{rel(refs_path)} sha256 {sha256_file(refs_path)[:16]}",
                        synth_json=synth_json, ref_field=args.ref_field)
    except EvalError as e:
        log(f"ERROR: {e}")
        return 1
    m = summary["macro"]
    log(f"done: macro CER {m.get('cer', float('nan')):.4f} over {', '.join(m['judges']) or 'no complete judge'}; "
        + ", ".join(f"{j} {v['cer']:.4f}" for j, v in summary["judges"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
