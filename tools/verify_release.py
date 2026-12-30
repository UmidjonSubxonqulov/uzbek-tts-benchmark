# SPDX-License-Identifier: Apache-2.0
"""Check a copy of this repository, and model files placed in it, against recorded SHA-256 values.

    python tools/verify_release.py
    python tools/verify_release.py --hash-models
    python tools/verify_release.py --hash-models --checksums DOWNLOADS/checkpoints.sha256
    python tools/verify_release.py --archives DOWNLOADS

Standard library only. Written for Python 3.10 or later; run for the release with Python 3.11, 3.12 and 3.14 on
Windows. The repository root is the parent of the folder of this file. Every check prints one line that starts
with PASS, FAIL or SKIP. A line that starts with NOTE is information and does not change the result. The last
line gives the counts. Exit code 0 when no check failed, 1 otherwise (2 when the command line is not understood).

What is checked:

1. Release file list. `RELEASE_FILES.sha256` in the repository root lists every released file except itself, one
   per line as `<sha256>  <path>`. Every listed file must exist and have the listed SHA-256 of its bytes. Files
   that are not listed are named in a note. Places for local material are left out of that note. These places
   are the ones named in `.gitignore` (among them virtual environments, caches, `experiments/<run_id>/`,
   `data/raw/`, `data/processed/`, `models/`, `logs/`, `state/`, audio files and weight files), `.git`, and
   `zenodo_release_info/` (the description, licence and manifest that every model archive unpacks).
2. Study pins. The syllabifier `frontend/bogin_ajratish.py`, the frozen analysis plan `docs/PREREG.md` and the
   test sentences `data/tts_eval/tts_eval_v1.jsonl` have the SHA-256 recorded in the study (constants below). The
   files of this repository that are listed with each constant as recording its value must contain it.
3. Registry. `experiments/registry.csv` has the expected columns, 57 rows (38 main, 2 pretrain, 15 smoke, 2 probe),
   unique run ids, and checksum fields that are empty or 64 hexadecimal digits. 37 runs of kind main carry a
   selected checkpoint (`chosen_step`, `chosen_ckpt_sha256`). The vocoder run `voc_hifigan_ft` is of kind main and
   has none: its checksum is printed in `model_cards/hifigan_vocoder.md`. The two runs of kind pretrain have none
   either: the checksum of their checkpoint is the `init_sha256` of the runs that were initialised from it.
4. Model files, when present under `experiments/<run_id>/checkpoints/` (they are distributed separately from the
   repository). Without `--hash-models` they are counted only, because hashing reads every byte of them. With it:
   `step=N.ckpt` (Matcha-TTS) and `step=N.pt` (F5-TTS) are compared with `chosen_ckpt_sha256` of the run when N is
   its `chosen_step`; the checkpoint of a run of kind pretrain with the `init_sha256` of the runs whose `init` is
   that file; `checkpoint-N/model.safetensors` (VITS, MMS-VITS) with `chosen_ckpt_sha256` or
   `equal_steps_ckpt_sha256` by step; the vocoder file `g_00200000` with the value printed in its model card
   (the value is also a constant below, and the card is compared with it). A weight file of another step or run
   is reported in a note as not a released checkpoint. `--checksums FILE` takes the file `checkpoints.sha256`
   that is published with the model archives: its values for weight files must equal the ones recorded in this
   repository, and every listed file that exists here is hashed and compared (also without `--hash-models`).
5. Archives, with `--archives DIR`: every file named in `DIR/SHA256SUMS.txt` (published with the model archives)
   that exists in DIR is hashed and compared; the files that are not there are listed in a note as not
   downloaded.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE_LIST = "RELEASE_FILES.sha256"
ARCHIVE_SUMS = "SHA256SUMS.txt"

# 1. Places for local material: the entries of `.gitignore`, `.git`, and the folder with the description, licence
#    and manifest that every model archive unpacks. Unlisted files there are not reported.
LOCAL_DIR_NAMES = {".git", "__pycache__", ".pytest_cache", ".cache", "models", "logs", "state"}  # at any depth
LOCAL_DIR_NAME_PREFIX = ".venv"                                                                   # at any depth
LOCAL_DIRS = {"data/raw", "data/processed", "envs/matcha/src", "envs/f5/src", "zenodo_release_info"}
LOCAL_FILE_NAMES = {".env", ".git"}
LOCAL_FILE_SUFFIXES = (".pt", ".ckpt", ".safetensors", ".wav", ".flac", ".mp3", ".parquet", ".tar", ".tar.gz")
LOCAL_FILE_PATTERNS = ("data/manifests/feruza_*.jsonl", "data/manifests/usc_*.jsonl",
                       "reports/feasibility_raw.json")

# 2. Study pins: (file, SHA-256 recorded in the study, files of this repository that record the value and are
#    checked for it).
PINS = (
    ("frontend/bogin_ajratish.py", "51ec03e9f65ca4277d858944a70bf7094ec637762491291b1e6318b162b1f078",
     ("REPRODUCE.md", "tests/test_bogin.py")),
    ("docs/PREREG.md", "87c1fae8abf1a8e4c4e1438e4e73fe9d5bd0efc1a46e8fdbd4b03038eac7c908",
     ("REPRODUCE.md",)),
    ("data/tts_eval/tts_eval_v1.jsonl", "0ea34e15087aad78a4e3ff8f6fffe92307f1809960dc773584ef250dbff772ca",
     ("REPRODUCE.md", "eval/perf54.py", "data/tts_eval/check_report_v1_freeze.json",
      "results/train2/metrics54_train2.json", "results/trackc/metrics54_trackc.json")),
)

# 3. Registry.
REGISTRY = "experiments/registry.csv"
COLUMNS = (
    "run_id", "kind", "model", "track", "variant", "subset", "init", "init_sha256", "seed", "max_steps", "steps",
    "status", "gpu_hours", "train_items", "train_hours", "train_data_sha256", "config_hash", "chosen_step",
    "chosen_ckpt_sha256", "chosen_val50_cer", "decided_by", "equal_steps_step", "equal_steps_ckpt_sha256",
    "git_commit", "torch", "gpu", "created_at")
ROWS_PER_KIND = {"main": 38, "pretrain": 2, "smoke": 15, "probe": 2}
CHECKSUM_COLUMNS = ("init_sha256", "train_data_sha256", "config_hash", "chosen_ckpt_sha256",
                    "equal_steps_ckpt_sha256")
STEP_COLUMNS = (("chosen_step", "chosen_ckpt_sha256"), ("equal_steps_step", "equal_steps_ckpt_sha256"))
RUNS_PER_PRETRAIN = 6                         # runs of kind main that name one pretrain checkpoint in `init`
EQUAL_STEPS_RUNS = ("m3_vits_scratch_s1",)    # the runs with a second released checkpoint (equal_steps_*)
EMPTY = "(empty)"                             # shown in a message in place of an empty field

# 4. Model files. The vocoder run has no selected checkpoint in the registry; its model card prints the checksum.
VOCODER_RUN = "voc_hifigan_ft"
VOCODER_NAME = "g_00200000"
VOCODER_FILE = f"experiments/{VOCODER_RUN}/checkpoints/{VOCODER_NAME}"
VOCODER_CARD = "model_cards/hifigan_vocoder.md"
VOCODER_SHA256 = "c0e975e65b5974f0a6d480d17c5e6b3c6904c3962c339a3509071303a613dd48"
CHECKPOINT_PATH = re.compile(r"experiments/([^/]+)/checkpoints/(.+)")
STEP = "[0-9]{1,12}"                          # a step number in a file name or in the registry
STEP_FIELD = re.compile(STEP)
WEIGHT_NAMES = {  # form -> (name below experiments/<run_id>/checkpoints/ with the step as group 1, name of a step)
    "ckpt": (re.compile(rf"step=({STEP})\.ckpt"), "step={:08d}.ckpt"),
    "pt": (re.compile(rf"step=({STEP})\.pt"), "step={:08d}.pt"),
    "safetensors": (re.compile(rf"checkpoint-({STEP})/model\.safetensors"), "checkpoint-{}/model.safetensors"),
    "generator": (re.compile(rf"g_({STEP})"), "g_{:08d}"),
}
FORM_OF_MODEL = {"matcha": "ckpt", "f5tts_v1_base": "pt", "vits": "safetensors"}  # registry column `model`

HEX64 = re.compile(r"[0-9a-f]{64}")
SUM_LINE = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)")
WeightKey = tuple[str, str, int]              # (run id, form, step)
_HASHES: dict[Path, str] = {}


class Report:
    """Prints one line per check and counts the lines by their first word."""

    def __init__(self) -> None:
        self.counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "NOTE": 0}

    def _line(self, status: str, text: str) -> None:
        self.counts[status] += 1
        print(f"{status}  {text}", flush=True)

    def check(self, ok: bool, subject: str, good: str, bad: str) -> bool:
        self._line("PASS" if ok else "FAIL", f"{subject}: {good if ok else bad}")
        return ok

    def skip(self, text: str) -> None:
        self._line("SKIP", text)

    def note(self, text: str) -> None:
        self._line("NOTE", text)


def sha256_file(path: Path) -> str:
    """SHA-256 of the bytes of a file; a file is read once per run."""
    key = path.resolve()
    if key not in _HASHES:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        _HASHES[key] = digest.hexdigest()
    return _HASHES[key]


def names(items: list[str], limit: int = 10) -> str:
    more = len(items) - limit
    return ", ".join(items[:limit]) + (f" and {more} more" if more > 0 else "")


def read_checksum_list(path: Path) -> tuple[dict[str, str], list[str]]:
    """Parse lines of the form `<sha256>  <path>` (the format of sha256sum): ({path: sha256}, problems)."""
    entries: dict[str, str] = {}
    problems: list[str] = []
    text = path.read_bytes().decode("utf-8-sig", errors="replace")
    for number, line in enumerate(text.split("\n"), 1):
        line = line.rstrip("\r")
        if not line.strip():
            continue
        m = SUM_LINE.fullmatch(line)
        if not m:
            problems.append(f"line {number} is not '<sha256>  <path>'")
            continue
        if m.group(2) in entries:
            problems.append(f"line {number} repeats a path")
        entries[m.group(2)] = m.group(1).lower()
    if not entries:
        problems.append("no entries")
    return entries, problems


def listed_path(base: Path, name: str) -> Path | None:
    """The file that a list names below `base`; None when the name is not a plain relative POSIX path."""
    parts = name.split("/")
    if "\\" in name or ":" in name or any(part in ("", ".", "..") for part in parts):
        return None
    return base.joinpath(*parts)


# ------------------------------------------------------------------------------------------- 1. release file list


def is_local_dir(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return (name in LOCAL_DIR_NAMES or name.startswith(LOCAL_DIR_NAME_PREFIX) or rel in LOCAL_DIRS
            or (rel.startswith("experiments/") and rel.count("/") == 1))


def is_local_file(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return (name in LOCAL_FILE_NAMES or name.endswith(LOCAL_FILE_SUFFIXES)
            or any(fnmatch.fnmatchcase(rel, pattern) for pattern in LOCAL_FILE_PATTERNS))


def tree_files(root: Path) -> list[str]:
    """POSIX paths of the files below `root`, without the places for local material."""
    found: list[str] = []
    for folder, dirs, files in os.walk(root):
        rel_dir = Path(folder).relative_to(root).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirs[:] = sorted(d for d in dirs if not is_local_dir(prefix + d))
        found.extend(prefix + f for f in sorted(files) if not is_local_file(prefix + f))
    return found


def only_line_endings_differ(path: Path, listed: str) -> bool:
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return listed in (hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest())


def check_file_list(rep: Report) -> None:
    path = ROOT / FILE_LIST
    if not path.is_file():
        rep.check(False, f"release file list {FILE_LIST}", "", "not found in the repository root")
        return
    entries, problems = read_checksum_list(path)
    rep.check(not problems, f"release file list {FILE_LIST}", f"{len(entries)} entries of the form '<sha256>  <path>'",
              names(problems, 5))
    wrong: list[str] = []
    endings = 0
    for name, listed in entries.items():
        file = listed_path(ROOT, name)
        if file is None:
            wrong.append(f"{name} (not a plain relative path)")
        elif not file.is_file():
            wrong.append(f"{name} ({'not a file' if file.exists() else 'missing'})")
        elif sha256_file(file) != listed:
            if only_line_endings_differ(file, listed):
                endings += 1
                wrong.append(f"{name} (differs in line endings only)")
            else:
                wrong.append(f"{name} (differs)")
    if entries:
        rep.check(not wrong, f"release files ({len(entries)} listed)", "all present with the listed SHA-256",
                  f"{len(wrong)} missing or different: {names(wrong, 20)}")
    if endings:
        rep.note(f"{endings} file(s) differ from the list in line endings only: this copy was made with a tool that "
                 "converts line endings (the list records the bytes of each file; some released files have CRLF)")
    extra = sorted(set(tree_files(ROOT)) - set(entries) - {FILE_LIST})
    if extra:
        rep.note(f"{len(extra)} file(s) in the tree are not in {FILE_LIST}: {names(extra)}")


# --------------------------------------------------------------------------------------------------- 2. study pins


def check_pins(rep: Report) -> None:
    for name, pinned, recorded_in in PINS:
        file = ROOT / name
        if not file.is_file():
            rep.check(False, f"study pin {name}", "", "file not found")
        else:
            got = sha256_file(file)
            rep.check(got == pinned, f"study pin {name}", f"SHA-256 {pinned}, the value recorded in the study",
                      f"SHA-256 {got} differs from the value recorded in the study ({pinned})")
        for doc in recorded_in:
            path = ROOT / doc
            text = path.read_bytes().decode("utf-8", errors="replace") if path.is_file() else ""
            rep.check(pinned in text, f"study pin {name}", f"the value is recorded in {doc}",
                      f"the value is not found in {doc}")


# ----------------------------------------------------------------------------------------------------- 3. registry


def filled(row: dict[str, str], *columns: str) -> int:
    return sum(1 for c in columns if row[c] != "")


def check_registry(rep: Report) -> list[dict[str, str]] | None:
    """Check experiments/registry.csv; returns its rows, or None when it cannot be used by the later checks."""
    try:
        with open(ROOT / REGISTRY, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            header = tuple(reader.fieldnames or ())
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        rep.check(False, f"registry {REGISTRY}", "", f"cannot be read ({type(exc).__name__})")
        return None
    ragged = [str(n) for n, r in enumerate(rows, 2) if None in r or None in r.values()]
    if not rep.check(header == COLUMNS and not ragged, f"registry {REGISTRY}",
                     f"parses, {len(COLUMNS)} expected columns",
                     "columns differ from the expected ones" if header != COLUMNS
                     else f"wrong number of fields in row(s) {names(ragged)} (the header is row 1)"):
        return None

    per_kind = {kind: sum(1 for r in rows if r["kind"] == kind) for kind in sorted({r["kind"] for r in rows})}
    want = ", ".join(f"{n} {kind}" for kind, n in ROWS_PER_KIND.items())
    rep.check(per_kind == ROWS_PER_KIND, "registry rows", f"{len(rows)} rows ({want})",
              f"expected {want}; found "
              f"{', '.join(f'{n} {kind or EMPTY}' for kind, n in per_kind.items()) or 'no rows'}")

    ids = [r["run_id"] for r in rows]
    repeated = sorted({i or EMPTY for i in ids if ids.count(i) > 1 or i == ""})
    rep.check(not repeated, "registry run ids", "unique", f"empty or repeated: {names(repeated)}")

    bad = sorted({f"{r['run_id']}.{c}" for r in rows for c in CHECKSUM_COLUMNS
                  if r[c] != "" and not HEX64.fullmatch(r[c])})
    rep.check(not bad, "registry checksum fields", f"each of {', '.join(CHECKSUM_COLUMNS)} is empty or 64 "
              "hexadecimal digits", f"malformed: {names(bad)}")

    # Selected checkpoints: every run of kind main except the vocoder has one; no other row has one.
    bad = []
    selected = 0
    for r in rows:
        if r["kind"] == "main" and r["run_id"] != VOCODER_RUN:
            selected += 1
            if not (STEP_FIELD.fullmatch(r["chosen_step"]) and HEX64.fullmatch(r["chosen_ckpt_sha256"])):
                bad.append(r["run_id"])
        elif filled(r, "chosen_step", "chosen_ckpt_sha256"):
            bad.append(r["run_id"])
    vocoder_rows = [r for r in rows if r["run_id"] == VOCODER_RUN and r["kind"] == "main"]
    rep.check(not bad and len(vocoder_rows) == 1, "registry selected checkpoints",
              f"{selected} runs of kind main have chosen_step and chosen_ckpt_sha256; the vocoder run "
              f"{VOCODER_RUN} and the rows of the other kinds have none",
              f"chosen_step and chosen_ckpt_sha256 are not as expected for {names(bad)}" if bad
              else f"no row of kind main for the vocoder run {VOCODER_RUN}")

    # A pretrain checkpoint is recorded through the runs that start from it.
    bad = []
    for r in rows:
        if r["kind"] == "pretrain":
            users = [u for u in rows if u["init"].startswith(f"experiments/{r['run_id']}/checkpoints/")]
            sums = {(u["init"], u["init_sha256"]) for u in users}
            if (len(users) != RUNS_PER_PRETRAIN or len(sums) != 1 or any(u["kind"] != "main" for u in users)
                    or not HEX64.fullmatch(users[0]["init_sha256"])):
                bad.append(r["run_id"])
    rep.check(not bad, "registry pretrain checkpoints",
              f"each run of kind pretrain is the init of {RUNS_PER_PRETRAIN} runs of kind main with one init_sha256",
              f"not the case for {names(bad)}")

    # One run has a second checkpoint (the equal-steps selection, see model_cards/vits_m3_scratch.md).
    second = sorted(r["run_id"] for r in rows if filled(r, "equal_steps_step", "equal_steps_ckpt_sha256"))
    bad = [r["run_id"] for r in rows if filled(r, "equal_steps_step", "equal_steps_ckpt_sha256") == 1
           or (r["equal_steps_step"] != "" and not STEP_FIELD.fullmatch(r["equal_steps_step"]))]
    incomplete = f"; one of the two fields is missing or malformed for {names(bad)}" if bad else ""
    rep.check(second == sorted(EQUAL_STEPS_RUNS) and not bad, "registry equal-steps checkpoint",
              f"equal_steps_step and equal_steps_ckpt_sha256 are filled for {', '.join(EQUAL_STEPS_RUNS)} only",
              f"expected for {', '.join(EQUAL_STEPS_RUNS)} only; filled for {names(second) or 'no run'}{incomplete}")
    return rows


# -------------------------------------------------------------------------------------------------- 4. model files


def weight_key(rel: str) -> WeightKey | None:
    """(run id, form, step) of a weight file from its repository path; None for any other path."""
    m = CHECKPOINT_PATH.fullmatch(rel)
    if m:
        for form, (pattern, _) in WEIGHT_NAMES.items():
            found = pattern.fullmatch(m.group(2))
            if found:
                return m.group(1), form, int(found.group(1))
    return None


def released_weights(rows: list[dict[str, str]], card_sha: str | None) -> dict[WeightKey, tuple[str, str, str]]:
    """{(run id, form, step): (repository path, SHA-256, where it is recorded)} of the released weight files.

    `card_sha` is the vocoder checksum that the model card prints; without one the constant of this script is used.
    """
    released: dict[WeightKey, tuple[str, str, str]] = {}
    key = weight_key(VOCODER_FILE)
    if key is not None:
        released[key] = ((VOCODER_FILE, card_sha, f"the value printed in {VOCODER_CARD}") if card_sha else
                         (VOCODER_FILE, VOCODER_SHA256, f"the constant of this script ({VOCODER_CARD} prints none)"))
    for r in rows:
        form = FORM_OF_MODEL.get(r["model"])
        for step_column, sha_column in STEP_COLUMNS:
            if form and STEP_FIELD.fullmatch(r[step_column]) and HEX64.fullmatch(r[sha_column]):
                step = int(r[step_column])
                rel = f"experiments/{r['run_id']}/checkpoints/{WEIGHT_NAMES[form][1].format(step)}"
                released[(r["run_id"], form, step)] = (rel, r[sha_column], f"{sha_column} of the run in {REGISTRY}")
        if r["kind"] == "pretrain":
            users = [u for u in rows if u["init"].startswith(f"experiments/{r['run_id']}/checkpoints/")]
            sums = {(u["init"], u["init_sha256"]) for u in users}
            if len(sums) == 1:
                rel, sha = next(iter(sums))
                key = weight_key(rel)
                if key is not None and key[1] == form and HEX64.fullmatch(sha):
                    released[key] = (rel, sha, f"init_sha256 of the {len(users)} runs initialised from it in "
                                     f"{REGISTRY}")
    return released


def vocoder_checksum_in_card(text: str) -> str | None:
    """The checksum on the first line of the model card that names the vocoder file and carries a checksum."""
    for line in text.splitlines():
        m = re.search(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", line)
        if VOCODER_NAME in line and m:
            return m.group(0)
    return None


def check_vocoder_card(rep: Report) -> str | None:
    """Compare the checksum that the model card prints with the constant; returns the value of the card."""
    card = ROOT / VOCODER_CARD
    text = card.read_bytes().decode("utf-8", errors="replace") if card.is_file() else ""
    found = vocoder_checksum_in_card(text)
    rep.check(found == VOCODER_SHA256, f"vocoder checksum in {VOCODER_CARD}",
              f"the card prints {VOCODER_SHA256} for {VOCODER_NAME}",
              f"the card prints {found or 'no checksum'} for {VOCODER_NAME}; this script expects {VOCODER_SHA256}")
    return found


def model_files() -> tuple[list[str], int]:
    """Weight files below experiments/<run_id>/checkpoints/ (repository paths), and the number of other files."""
    weights: list[str] = []
    others = 0
    experiments = ROOT / "experiments"
    for run_dir in sorted(experiments.iterdir()) if experiments.is_dir() else []:
        checkpoints = run_dir / "checkpoints"
        if not checkpoints.is_dir():
            continue
        for path in sorted(checkpoints.rglob("*")):
            if path.is_file():
                rel = path.relative_to(ROOT).as_posix()
                if weight_key(rel):
                    weights.append(rel)
                else:
                    others += 1
    return weights, others


def check_models(rep: Report, rows: list[dict[str, str]] | None, card_sha: str | None, hash_models: bool) -> None:
    where = "under experiments/<run_id>/checkpoints/"
    weights, others = model_files()
    if not weights:
        rep.skip(f"model files: none present {where}")
        return
    if rows is None:
        rep.skip(f"model files: {len(weights)} present {where}, not checked because the registry cannot be used")
        return
    released = released_weights(rows, card_sha)
    known = [rel for rel in weights if weight_key(rel) in released]
    if not hash_models:
        rep.skip(f"model files: {len(weights)} present {where}, {len(known)} of them among the {len(released)} "
                 "weight files with a recorded checksum; not hashed (use --hash-models)")
        return
    for rel in weights:
        record = released.get(weight_key(rel) or ("", "", -1))
        if record is None:
            rep.note(f"not a released checkpoint (no checksum is recorded for this run and step): {rel}")
            continue
        _, sha, source = record
        got = sha256_file(ROOT / rel)
        rep.check(got == sha, f"model file {rel}", f"SHA-256 equals {source}",
                  f"SHA-256 {got} differs from {source} ({sha})")
    if not known:
        rep.skip(f"model files: none of the {len(weights)} present {where} has a recorded checksum")
    absent = len(released) - len({weight_key(rel) for rel in known})
    if absent:
        rep.note(f"{absent} of the {len(released)} weight files with a recorded checksum are not present {where}")
    if others:
        rep.note(f"{others} other file(s) {where} have no checksum in this repository; checkpoints.sha256, published "
                 "with the model archives, lists the configuration, tokenizer and state files of the released "
                 "checkpoints (--checksums)")


def check_checksum_file(rep: Report, file: Path, rows: list[dict[str, str]] | None, card_sha: str | None) -> None:
    subject = f"checksum file {file.name}"
    if not file.is_file():
        rep.check(False, subject, "", "not a file" if file.exists() else "not found")
        return
    entries, problems = read_checksum_list(file)
    problems += [f"not a plain relative path: {name}" for name in entries if listed_path(ROOT, name) is None]
    rep.check(not problems, subject, f"{len(entries)} entries of the form '<sha256>  <path>'", names(problems, 5))
    weights = [name for name in entries if weight_key(name)]
    if rows is not None and weights:
        released = released_weights(rows, card_sha)
        differ = [name for name in weights
                  if released.get(weight_key(name) or ("", "", -1), ("", "", ""))[1] != entries[name]]
        rep.check(not differ, subject,
                  f"its values for {len(weights)} weight file(s) equal the ones recorded in this repository",
                  f"{len(differ)} of {len(weights)} weight file(s) have a value that is not the one recorded in this "
                  f"repository: {names(differ)}")
    present = 0
    for name, listed in entries.items():
        path = listed_path(ROOT, name)
        if path is not None and path.is_file():
            present += 1
            got = sha256_file(path)
            rep.check(got == listed, f"file {name}", f"SHA-256 equals the value in {file.name}",
                      f"SHA-256 {got} differs from the value in {file.name} ({listed})")
    if entries and not present:
        rep.skip(f"{subject}: none of the {len(entries)} listed files is present in this repository")
    elif present < len(entries):
        rep.note(f"{len(entries) - present} of the {len(entries)} files listed in {file.name} are not present in "
                 "this repository (their archives were not unpacked here)")


# ----------------------------------------------------------------------------------------------------- 5. archives


def check_archives(rep: Report, folder: Path) -> None:
    sums = folder / ARCHIVE_SUMS
    if not sums.is_file():
        rep.check(False, f"archives: {ARCHIVE_SUMS}", "", "not found in the folder given with --archives")
        return
    entries, problems = read_checksum_list(sums)
    plain = {name: sha for name, sha in entries.items() if "/" not in name and listed_path(folder, name) is not None}
    problems += [f"not a file name: {name}" for name in entries if name not in plain]
    rep.check(not problems, f"archives: {ARCHIVE_SUMS}", f"{len(entries)} entries of the form '<sha256>  <name>'",
              names(problems, 5))
    missing: list[str] = []
    for name, listed in plain.items():
        path = folder / name
        if not path.is_file():
            missing.append(name)
            continue
        got = sha256_file(path)
        rep.check(got == listed, f"downloaded file {name}", f"SHA-256 equals the value in {ARCHIVE_SUMS}",
                  f"SHA-256 {got} differs from the value in {ARCHIVE_SUMS} ({listed})")
    if plain and len(missing) == len(plain):
        rep.skip(f"archives: no file named in {ARCHIVE_SUMS} is in the folder")
    if missing:
        rep.note(f"not downloaded ({len(missing)} of {len(plain)} named in {ARCHIVE_SUMS}): {names(missing, 40)}")


# ----------------------------------------------------------------------------------------------------- entry point


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Check this repository, and model files placed in it, against recorded SHA-256 values.")
    ap.add_argument("--hash-models", action="store_true",
                    help="hash the model files found under experiments/<run_id>/checkpoints/ (reads every byte)")
    ap.add_argument("--checksums", metavar="FILE", type=Path,
                    help="checkpoints.sha256, published with the model archives: hash every listed file that "
                         "exists here")
    ap.add_argument("--archives", metavar="DIR", type=Path,
                    help="folder with downloaded model archives and the SHA256SUMS.txt published with them")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")  # a file name must not stop the report

    rep = Report()
    check_file_list(rep)
    check_pins(rep)
    rows = check_registry(rep)
    card_sha = check_vocoder_card(rep)
    check_models(rep, rows, card_sha, args.hash_models)
    if args.checksums is not None:
        check_checksum_file(rep, args.checksums, rows, card_sha)
    if args.archives is not None:
        check_archives(rep, args.archives)
    c = rep.counts
    print(f"summary: {c['PASS']} passed, {c['FAIL']} failed, {c['SKIP']} skipped, {c['NOTE']} note(s)")
    return 1 if c["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
