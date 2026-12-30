# Release notes

Public release of 30 December 2026. This file lists the differences between the working tree of the study and the two
public deposits: this code repository (https://github.com/UmidjonSubxonqulov/uzbek-tts-benchmark)
and the model record (https://doi.org/10.5281/zenodo.25778239).
It also says which recorded checksums a reader can recompute.
The release tree has 338 files: 262 are byte-identical copies of files of the study, 67 were changed as listed in Section 3, and 9 were written for the release. 699 files of the working tree are not released (Section 2).

## 1. Decisions behind the release

1. **Licence of the code.** The authors' code, configuration, documents, result files and run records are under the
   Apache License 2.0 (`LICENSE`). Code taken from other projects keeps its own licence; `NOTICE` names each part.
2. **Licence of the models.** The weights are under CC BY-NC 4.0, together with a notice of the third-party terms
   that apply to them (`LICENSE-WEIGHTS.txt` in the model record). Reason: the terms of use of the training corpus
   allow the distribution of model weights, grant no commercial rights and forbid unlawful impersonation, fraud and
   deceptive use (clause 1.1, quoted below). This repository also records the base weights of the MMS-VITS model and
   of the two F5-TTS models as CC-BY-NC-4.0 (`recipes/m3m5_vits/pins.py`, `recipes/m6_f5/common.py`). The record has
   one licence; it also covers the two models that were trained on the Uzbek Speech Corpus only.
3. **Which models.** The weights of the 40 training runs that the article reports (registry kinds `main` and
   `pretrain`) are released: the selected checkpoint of 37 runs, the equal-steps checkpoint of the VITS run, the two
   pre-training checkpoints and the vocoder. They form one record of 17 zip archives (Section 5).
4. **Matcha-TTS checkpoints are byte-identical to the evaluated files.** Their SHA-256 values are in
   `experiments/registry.csv`. Each of these files stores five absolute paths of the training machine (home-folder
   paths that contain account names): two in the saved hyper-parameters of the data module and three in the state
   of the checkpoint callback. Removing them would change the checksums.
5. **No audio.** The release contains no corpus audio and no synthesised audio. Corpus transcripts are never released;
   the list of utterance identifiers is (`data/manifests/feruza_ids.txt`). The sentences of TTS-Eval v1 were written
   for the study and are released.
6. **Internal working documents are not released:** the decision log, the work plan, the list of open questions, the
   task description, four research notes and the stage reports. They were written for the work itself, most of them
   in Uzbek, and several name the cluster, accounts and local folders. Code and documents still cite them (Section 7).
7. **Language.** The new documents are in English. `REPRODUCE.md`, the six files under `model_cards/` and
   `data/tts_eval/tts_eval_v1_review.md` are in Uzbek and were not translated. The frozen analysis plan
   `docs/PREREG.md` is in English with a short summary in Uzbek. The other documents of the tree are in English.
8. **The authors' ASR models are not released.** The pipeline uses two CTC recognisers trained by the authors: CORE
   char (one of the three ASR judges) and LARGE char (alignment, filtering and checkpoint selection). The code that
   loads them is in `third_party/asr_ctc/`; the models are not part of this release (Section 7).
9. **No development history.** The repository starts with this release, because earlier revisions contain the
   strings that Section 3 replaces. The `git_commit` values of the registry refer to that unpublished history.

Clause 1.1 of the terms of use of the corpus, from the archived copy `docs/licenses/feruzaspeech_terms_2026-11-24.md`:

> 1.1 Permitted Research Use and Restrictions
>
> The Content is provided for academic research purposes and permitted internal,  non-commercial use. Authorized Users may access, analyze, preprocess, and use the Content to train and evaluate machine learning models, including automatic speech recognition (ASR), text-to-speech (TTS), and voice synthesis models. Researchers may publish research findings and distribute model weights developed using the Content, including weights for speech synthesis and voice cloning models, provided they do not redistribute the original recordings, transcripts, or other protected dataset materials without prior written permission from K2Speech.
>
> Access to the Content and permission to publish model weights do not grant commercial rights to use the Content or resulting models. Commercial use, including commercial TTS services, synthetic speech generation, voice cloning, and production deployment, requires a separate written commercial license from K2Speech, LLC.
>
> Users must not use the Content or resulting models for unlawful impersonation, fraud, or deceptive activities. All uses remain subject to applicable speaker-consent requirements and other applicable rights.

## 2. Files and folders that are not released

Files of the working tree that git tracks, or would add, and that the release leaves out:

| Path in the working tree | Files | Reason |
|---|---:|---|
| `paper/` | 677 | manuscript and submission files |
| `README.md` | 1 | working README of the project (status notes); the release has its own README.md |
| `docs/DECISIONS.md` | 1 | internal decision log (working document, in Uzbek) |
| `docs/PLAN.md` | 1 | internal work plan |
| `docs/QUESTIONS.md` | 1 | internal list of open questions |
| `docs/TOPSHIRIQ_tts.md` | 1 | task description of the project (working document, in Uzbek) |
| `docs/research/f5_notes.md` | 1 | internal research notes |
| `docs/research/frontend_notes.md` | 1 | internal research notes |
| `docs/research/recipes_notes.md` | 1 | internal research notes |
| `docs/research/vits_notes.md` | 1 | internal research notes |
| `reports/` | 10 | stage reports and the final report of the project (working documents, in Uzbek) |
| `envs/matcha/build_ext.log` | 1 | build log of a compiled extension |
| `envs/vits/build_ext.log` | 1 | build log of a compiled extension |
| `samples/index.html` | 1 | listening page; its audio files are not part of the release |

Material that `.gitignore` kept out of the repository during the study. None of it is released, except the
checkpoints, the small files beside them (configuration, tokenizer and state files) and the F5-TTS vocabulary file
that the model archives hold (Section 5):

| Not released | Reason |
|---|---|
| Corpus audio and text: `data/raw/` (the checksum list `data/raw/feruzaspeech.sha256` is released), `data/processed/`, the manifests `data/manifests/feruza_*.jsonl` and `data/manifests/usc_*.jsonl` | The terms of use forbid the redistribution of the recordings and transcripts of FeruzaSpeech (clause 1.1). The audio under `data/processed/usc/` and the `usc_*.jsonl` manifests are generated files of the Uzbek Speech Corpus: `prep.usc` writes them from the copy of that corpus in the folder of the authors' ASR models (Section 7), and they are large. Identifiers, statistics and checksums are released; they contain no audio and no corpus text |
| Run folders `experiments/<run_id>/`, apart from the released checkpoints: logs, run and synthesis records, the validation transcripts used for checkpoint selection (`selection/texts.jsonl`), recogniser outputs (`utterances.jsonl`), TensorBoard files | Corpus text or text close to it: the selection files hold the transcripts of 50 validation sentences, and the recogniser outputs are transcriptions of synthesised corpus sentences and, for the reference condition, of the recordings. The TensorBoard file of the vocoder run embeds corpus recordings and vocoded copies of them. The run records hold paths and names of the training machine. The per-utterance score files of TTS-Eval v1 are not released either; the statistics computed from them are in `results/` |
| Checkpoints other than those reported: candidates of other steps, last-step files, the resume state of the MMS-VITS run (Section 5), the discriminator of the vocoder | Not reported in the article, or needed only to resume training. The 17 trial runs and speed probes of the registry (kinds `smoke` and `probe`) have no released weights |
| Synthesised audio: the test outputs of all systems and the audio of the listening page (`samples/audio/`) | No audio is released (decision 5) |
| Third-party weights and source checkouts: `models/` (base weights, vocoders, evaluation models), `envs/matcha/src/`, `envs/f5/src/` | They belong to their owners. The download and set-up scripts fetch them at pinned revisions and compare SHA-256 values. The F5-TTS source archive contains upstream example audio |
| The authors' ASR models (kept under `models/` during the study) | Decision 8 |
| Outputs of the voice-cloning condition that takes a corpus recording as reference (`experiments/trackc_omnivoice_fzref/`) | The outputs imitate the voice of the corpus speaker. The audio stayed on the cluster and the text records of the run folder are not released; aggregate figures are in `results/trackc/` |
| Local environments and caches (`.venv*/`, `envs/**/.venv/`, `.cache/`, `__pycache__/`, `.pytest_cache/`), `logs/`, `state/`, the secrets file `.env` | Local files of one machine. `.env.example` (new) names the one variable |

## 3. Files that were changed, and new files

| File | What was changed |
|---|---|
| `.gitignore` | the info folders of unpacked model archives (Zenodo record) are ignored; the comment on the USC manifest no longer calls it reproducible, because its source folder is not part of the release |
| `REPRODUCE.md` | general rules: queue files hold no absolute paths ($ASR_ROOT must be exported before a job is submitted), the download and setup scripts take the repository root from UZTTS_ROOT or from their own location; the folder of the authors' ASR models described without its name and marked as not part of the release; a note on UZTTS_ASR_ROOT at the eval.download command; the one-job rule stated without job names; the hypotheses are called 'prespecified'; a closing line that does not concern reproduction removed; a note that UZTTS_USER and UZTTS_NODE are set before the cluster scripts are used |
| `data/manifests/usc_stats.json` | dataset label without the folder name of the source project (same label as prep/usc.py writes); numbers unchanged |
| `data/tts_eval/drafts/c11_syllables.json` | description field of one draft file: the syllabifier is attributed to the authors (sentences unchanged) |
| `docs/CONTRACTS.md` | section 0 kept: its local paths and the cluster root written as $ROOT / $ASR_ROOT, the heading and three sentences reworded without workflow roles, a remark on a local drive removed (the recorded sha256 and all section numbers are unchanged); a decision-log id of the authors' ASR project dropped; one word quoted from the corpus transcripts removed; folders of the authors' ASR models written as $ASR_ROOT; the Slurm user written as <slurm-user> |
| `docs/RUNBOOK_stage4-6.md` | cluster root written as $ROOT, the folder of the authors' ASR models as $ASR_ROOT, the node name as <gpu-node>; the reader is called the operator; a note that the core_char download step needs UZTTS_ASR_ROOT (the authors' ASR models are not part of the release); queue blocks unchanged |
| `docs/licenses/feruzaspeech_terms_2026-11-24.md` | header note of the archived copy: the access request is attributed to the author and its status is dated (the archived terms text and its recorded sha256 are unchanged) |
| `docs/research/eval_notes.md` | local and cluster paths of the authors' ASR models and CTC ASR code base written as $ASR_ROOT; figures of the authors' ASR models (a share of changed hypotheses, a dev score, data sizes, a table of error rates, speed and memory) removed and marked, a decision-log id and a remark on the design of the authors' ASR project removed; wording of the working environment made neutral; remarks on software that was not used shortened to 'not used'; one caveat on a judge worded as in the article (section 5 and every pinned value unchanged) |
| `envs/data/requirements.in` | comment lines: cluster name removed, the authors' CTC ASR code base named without its folder |
| `envs/eval/requirements.in` | comment line: cluster name removed |
| `envs/f5/check_env.json` | recorded absolute path of the source checkout written relative to <repo-root> |
| `envs/matcha/check_env.json` | recorded absolute path of the source checkout written relative to <repo-root> |
| `envs/matcha/requirements.in` | comment line: cluster name removed |
| `envs/vits/requirements.in` | comment line: cluster name removed |
| `eval/README.md` | cluster path of the project replaced by $ROOT; source of the CORE char judge given as $ASR_ROOT with the way to set it and a note that the model is not part of the release; wording about the internal workflow made neutral; two remarks on the authors' ASR project and a speed and a memory figure of its models removed |
| `eval/common.py` | default folder of the authors' ASR models is read from the environment variable UZTTS_ASR_ROOT (empty when not set) instead of a fixed cluster path |
| `eval/download.py` | the source folder of the CORE char judge defaults to a path under the environment variable UZTTS_ASR_ROOT instead of a fixed cluster path; a clear error when neither --asr-src nor the variable is given; folder name of the source project removed from the docstring |
| `eval/metrics.py` | provenance header without local paths (source file name and source sha256 kept) |
| `eval/stats.py` | provenance header without local paths (source file name and source sha256 kept; every byte below the header marker is unchanged) |
| `frontend/__init__.py` | docstring: the syllabifier is attributed to the authors |
| `model_cards/README.md` | model cards: the weights are public in the Zenodo record (status sentence with address, licence, unpacking path and the information folder of every archive); name of the cluster removed; one sentence says that the cited internal working documents are not part of the release; date line marked as updated; the licence column of the table is named as the licences of upstream code, initial weights and corpus, and its vocoder cell follows the vocoder card; heading of the conclusions reads 'prespecified' |
| `model_cards/f5_tts.md` | model card: the weights are public in the Zenodo record (status sentence, archive names and members, path after unpacking, checksum sentence, licence); note on what synthesis needs and the release does not contain (the reference recording of the corpus speaker and its text, the duration files, the Vocos vocoder); name of the cluster removed; one sentence on the licence of derived files marked as the authors' reading; label of the conclusion reads 'prespecified' |
| `model_cards/hifigan_vocoder.md` | model card: the weights are public in the Zenodo record (status sentence, archive name, path after unpacking, checksum sentence, licence); name of the cluster removed; licence wording of the starting checkpoint made exact (repository licence) |
| `model_cards/matcha.md` | model card: the weights are public in the Zenodo record (status sentence, archive names, path after unpacking, checksum sentence, licence); one sentence says that the checkpoints keep absolute file paths of the training machine and are published byte-identical; name of the cluster removed; label of the conclusions reads 'prespecified'; one sentence on publishing the weights marked as the authors' reading of the corpus terms |
| `model_cards/mms_vits_ft_m5.md` | model card: the weights are public in the Zenodo record (status sentence, archive name, path after unpacking, checksum sentence, licence, note that the training-only resume state is left out); name of the cluster removed; one sentence on the licence of derived files marked as the authors' reading; label of the conclusion reads 'prespecified' |
| `model_cards/vits_m3_scratch.md` | model card: the weights are public in the Zenodo record (status sentence, archive name, path after unpacking, checksum sentence, licence, note that both checkpoints are inference weights only); name of the cluster removed; label of the conclusion reads 'prespecified' |
| `prep/README.md` | cluster paths written as $ROOT and $ASR_ROOT, with a sentence on the two variables ASR_ROOT and UZTTS_ASR_ROOT; provenance wording without the folder name of the source project; one licence remark marked as the authors' reading; a token quoted from a corpus transcript replaced by general words; two remarks reworded neutrally |
| `prep/audio.py` | docstring without the folder name of the source project |
| `prep/common.py` | docstring aside reworded so that it no longer describes a script of another project |
| `prep/feruza.py` | default of --asr-src read from the environment variable UZTTS_ASR_ROOT instead of a cluster path |
| `prep/textunits.py` | a token quoted from a corpus transcript replaced by general words |
| `prep/usc.py` | default of --asr-root read from the environment variable UZTTS_ASR_ROOT instead of a cluster path; dataset label without the folder name of the source project; a token quoted from a corpus transcript replaced by general words; one remark reworded neutrally |
| `queues/perf54_smoke2/gpu0.txt` | program name of another cluster user removed from a comment line (no command line changed) |
| `queues/prep/gpu0.txt` | cluster path of the ASR folder written as $ASR_ROOT |
| `queues/prep/gpu1.txt` | cluster path of the ASR folder written as $ASR_ROOT |
| `queues/prep_redo/gpu1.txt` | cluster path of the ASR folder written as $ASR_ROOT |
| `recipes/m3m5_vits/README.md` | cluster root written as $ROOT; the reader is called the operator; the licence consequence for the outputs marked as the authors' reading of the terms; one judging word on upstream code removed (the technical fact is kept) |
| `recipes/m4_matcha/README.md` | cluster root written as $ROOT |
| `recipes/m6_f5/README.md` | cluster root written as $ROOT; the licence consequence for the outputs marked as the authors' reading of the terms; two judging words on upstream code replaced by the technical fact; one sentence of the working process reworded |
| `recipes/trackc/README.md` | cluster root written as $ROOT; the reader is called the operator; remarks on models, accounts and corpora that the study did not use replaced by 'not used in this study' (names and verdicts kept); licence statements on the systems that were used marked as the authors' reading of the terms; two phrases of the working process reworded; a local temporary path removed from a test command; the tests are called 'prespecified' |
| `tests/test_bogin.py` | docstring: the syllabifier is attributed to the authors |
| `tests/test_cluster_tools.py` | Slurm account and node name follow the neutral script defaults; fixture lines taken from real queue and GPU-monitor output use invented names (job names, accounts, node names, a program name) and invented numbers (process ids, GPU id prefixes, a job id, an elapsed time), the same in fixture and assertion; memory figures are unchanged |
| `tests/test_eval_judges.py` | optional local ASR folder taken from the environment variable UZTTS_ASR_ROOT (a folder that does not exist when it is not set); the skip logic is unchanged and the skip message names the variable |
| `tests/test_eval_stats.py` | optional local ASR folder taken from the environment variable UZTTS_ASR_ROOT (a folder that does not exist when it is not set); the comparison is still skipped when the file is absent |
| `tests/test_overlap_queue.py` | Slurm account follows the neutral script default |
| `tests/test_perf54.py` | program name of another cluster user in the monitor fixtures replaced by an invented name, the same in fixture and assertion |
| `tests/test_prep_asr.py` | folder of the real ASR model for the optional slow test read from UZTTS_ASR_ROOT instead of a local path |
| `tests/test_prep_pipeline.py` | docstring without the folder name of the source project |
| `third_party/asr_ctc/NOTICE.md` | provenance notice without local paths or the name of the source project: origin given as the authors' CTC ASR code base under $ASR_ROOT, licence of the copies stated (the licence of this repository), the two ASR models stated as not part of the release; the table of source files, sha256 values and changes is unchanged |
| `third_party/asr_ctc/__init__.py` | name of the source project replaced by a neutral description |
| `third_party/asr_ctc/features.py` | provenance header and module docstring without local paths or the name of the source project (source file name and source sha256 kept) |
| `third_party/asr_ctc/model.py` | provenance header and module docstring without local paths or the name of the source project (source file names and source sha256 values kept); a stage number of the source project removed from the header |
| `third_party/asr_ctc/normalize.py` | provenance header and module docstring without local paths or the name of the source project (source file name and source sha256 kept) |
| `third_party/asr_ctc/units.py` | provenance header and module docstring without local paths or the name of the source project (source file names and source sha256 values kept); the tokenizer kinds that were not copied are described in general words |
| `tools/cluster/README.md` | cluster name, node name, Slurm account, ssh alias and home path replaced by placeholders; the job tag of another project removed; UZTTS_USER / UZTTS_NODE are now described as settings to make before real use (the script defaults are placeholders) and are no longer listed as test-only; the provenance wording of one heading follows the scripts |
| `tools/cluster/check_free.sh` | default Slurm account and default node name replaced by neutral literals (set UZTTS_USER / UZTTS_NODE); local path in the provenance comment and the job tag of another project removed; a reference to an internal decision record removed from a header comment; the provenance wording of one further comment made uniform |
| `tools/cluster/job.sbatch` | local path in the provenance comment removed; the provenance wording of one further comment made uniform |
| `tools/cluster/overlap_queue.sh` | default Slurm account replaced by a neutral literal (set UZTTS_USER) |
| `tools/cluster/status.sh` | default Slurm account replaced by a neutral literal (set UZTTS_USER); local path in the provenance comment removed |
| `tools/cluster/step_line.sh` | default Slurm account replaced by a neutral literal (set UZTTS_USER) |
| `tools/cluster/stop.sh` | default Slurm account replaced by a neutral literal (set UZTTS_USER); local path in the provenance comment and the job tag of another project removed |
| `tools/cluster/submit.sh` | default Slurm account replaced by a neutral literal (set UZTTS_USER); local path in the provenance comment and the ssh alias in a comment removed; a reference to an internal decision record removed from a header comment; the provenance wording of one further comment made uniform |
| `tools/download_feruza.sh` | absolute project path on the cluster replaced by a portable default: UZTTS_ROOT, else the repository root found from the script location |
| `tools/setup/setup_round1.sh` | absolute project path on the cluster replaced by a portable default: UZTTS_ROOT, else the repository root found from the script location |
| `tools/setup/setup_round2.sh` | absolute project path on the cluster replaced by a portable default: UZTTS_ROOT, else the repository root found from the script location |
| `tools/setup/setup_round3.sh` | absolute project path on the cluster replaced by a portable default: UZTTS_ROOT, else the repository root found from the script location; one comment line added: the core_char part of the eval_download step needs UZTTS_ASR_ROOT (the command is unchanged) |
| `tools/tts_eval_check.py` | default of --asr-manifests read from the environment variable UZTTS_ASR_ROOT instead of a folder next to the repository |

**What the changes are.** They replace strings that are specific to the authors' machines (the name of the cluster and
of its nodes, account names, absolute paths, names of programs of other cluster users in test fixtures) with neutral
words: `$ROOT` or `<repo-root>` for the project root, `$ASR_ROOT` (environment variable `UZTTS_ASR_ROOT`) for the
folder of the authors' ASR models, `clusteruser` and `gpu-node` for the Slurm user name and the GPU node, "the
cluster", and "the authors' CTC ASR code base" for the origin of copied code. They reword sentences about the
working process and its roles: the syllabifier is attributed to the authors, and the person who runs the cluster
jobs is called the operator. They update the sentences of the model cards that said the weights were unpublished.
In the model cards, `REPRODUCE.md` and `recipes/trackc/README.md`, the label of the conclusions, hypotheses and
tests that were fixed in the analysis plan now reads prespecified (in the Uzbek documents, the Uzbek words for it).
Section 7 explains the older word.

**What they do not change.** No result value, count, seed or checksum that the study recorded was altered.
`experiments/registry.csv` and every file under `results/` are byte-identical to the files of the study. Some
content was removed and not replaced; the table above names each case. These are: figures that describe the
authors' ASR models, in `docs/research/eval_notes.md` and `eval/README.md` (several of these places carry the mark
"[figures of the authors' ASR models removed in the public release]"); remarks on third-party models and software
that the study did not use, in `recipes/trackc/README.md` and `docs/research/eval_notes.md` (they now read "Not
used in this study." or similar; the names are kept); words quoted from corpus transcripts as examples, removed in
`docs/CONTRACTS.md` and replaced by general words under `prep/`; a closing line of `REPRODUCE.md` that did not
concern reproduction; and a few references to internal records in comments of the scripts under `tools/cluster/`.
Section 0 of `docs/CONTRACTS.md` (the working rules of the study) is kept, with its paths replaced as described
above. Some remarks on third-party code and licences in the recipe documents and model cards were reworded; the
sentences on licences now say that they give the authors' reading of the terms.

**Code behaviour** changes only in defaults that pointed to the authors' machines. `eval/common.py`,
`eval/download.py`, `prep/feruza.py` and `prep/usc.py` read the folder of the authors' ASR models from
`UZTTS_ASR_ROOT`; when it is not set and no folder is given on the command line, the steps that need the folder stop
with an error message. `tools/tts_eval_check.py` takes the default of `--asr-manifests` from the same variable
(`$UZTTS_ASR_ROOT/data/manifests`); when that directory is missing, the script stops with a Python
`FileNotFoundError` and does not skip the overlap check. The scripts under `tools/cluster/` default to the
placeholders `clusteruser` and `gpu-node` (set `UZTTS_USER` and `UZTTS_NODE`). `tools/download_feruza.sh` and the
three scripts under `tools/setup/` take the project root from `UZTTS_ROOT`, or else from the place of the script.
Three test files read an optional local folder from `UZTTS_ASR_ROOT`, and the fixtures of three others use neutral
account, node and program names.

New files, written for the release:

| File | Content |
|---|---|
| `README.md` | description of the release (this replaces the working README of the project) |
| `RELEASE_NOTES.md` | differences between the working tree of the study and the release |
| `LICENSE` | Apache License 2.0 |
| `NOTICE` | copyright line and third-party notices |
| `CITATION.cff` | citation metadata |
| `recipes/m4_matcha/LICENSE.Matcha-TTS` | licence text of the Matcha-TTS code (MIT), from the pinned upstream checkout |
| `tools/verify_release.py` | checks of the release and of downloaded model archives (standard library only) |
| `.env.example` | template of the local `.env` file (variable names only) |
| `RELEASE_FILES.sha256` | SHA-256 of every other file of the release; read by `tools/verify_release.py` |

All other files are byte-identical to the working tree of the study. `.gitattributes` (`* -text`) switches off
line-ending conversion in git, so that they stay so after a clone.

## 4. Checksum-bound files

The release contains 71 files whose SHA-256 was recorded during the study and that are byte-identical
to the files of the study. The values were recorded in documents, code, tests and result files of this repository,
or only in the internal decision log. They include `experiments/registry.csv`, all 13 files under `results/` and
the three frozen files:

- the syllabifier `frontend/bogin_ajratish.py`: `51ec03e9f65ca4277d858944a70bf7094ec637762491291b1e6318b162b1f078`
- the analysis plan `docs/PREREG.md`: `87c1fae8abf1a8e4c4e1438e4e73fe9d5bd0efc1a46e8fdbd4b03038eac7c908`
- the test set `data/tts_eval/tts_eval_v1.jsonl`: `0ea34e15087aad78a4e3ff8f6fffe92307f1809960dc773584ef250dbff772ca`

A further 5 checksum-bound files contained a path or a folder name of the authors' machines and
had to change:

| File | SHA-256 in the study | SHA-256 in the release | Change |
|---|---|---|---|
| `eval/common.py` | `bcd847c68fdc3aaa9dc7611e20fc4ebbbdcd3c443c70eb473d27d6318165769d` | `ba1384723504e695c1a2a4a67230a7f309ef14278339571077009f335e521c82` | default path of the authors' ASR models replaced by an environment variable |
| `eval/metrics.py` | `ff2002e5baf5f04970849b8046eafc3f5794f42de46990a87f225d56c65899b4` | `eb1c08efada93711258a5b01aa13ba57e9218c10078b52e4a59ea83cdeaffff2` | provenance header without local paths; the syllabifier is attributed to the authors |
| `eval/stats.py` | `908661380febe23f358d6bcad5a523212a79cd6da8372f49489370ae188fe847` | `1a589df79309078536ee967b0ebb58a6dd9a65e977737187153402e03b8be7ec` | provenance header without local paths (the body below the header marker is unchanged) |
| `third_party/asr_ctc/normalize.py` | `d2cb2757149baac69c36ebcffd41cc79b118851167fa03d496f9e984cb084211` | `2530656c975898419d8af53fb0d37e1cb979286e05d1d42de82b2f5d988e80d0` | provenance header and module docstring without local paths or the name of the source project |
| `tools/tts_eval_check.py` | `3375b775d36b4b9452990a093a060ea34322223da88d40cca488618a218ee313` | `dd3520f8ad9a397de141b65af12f8f8ad8497e2e3d11b67daec18738e7680eab` | default path of a manifest folder replaced by an environment variable |

**Where the study's values are recorded, and what a mismatch means.** For `eval/common.py`, `eval/metrics.py`,
`eval/stats.py` and `third_party/asr_ctc/normalize.py`, the first 8 hexadecimal digits of the study's SHA-256 are in
the table `CODE_PINS` of `tools/analysis/postcheck_train2.py`, and the first 16 digits are in
`results/train2/postcheck.json` (`checks`, keys `code|<path>`). Both files are released unchanged and show the
study's values. `postcheck_train2.py` is the consistency check that ran on the cluster after the training job
`train2`; it reads the run folders and cannot be run from the release. Of the 16 code checks in its record, these
four no longer match the released bytes and the other 12 do. The mismatch comes from the lines named in the table and
does not concern the computation. The checksum of `tools/tts_eval_check.py` was recorded only in the internal
decision log; no released file states it.

**What a reader can check.** In `eval/stats.py` every byte below the line `# --- end of provenance header ---` is
unchanged; the SHA-256 of that part is stated in the header, and this command compares the two:

    python -m pytest tests/test_eval_stats.py -q -k unchanged

For the other four files the release offers no such check, because the study's bytes contain the removed paths and
are not published. In `eval/metrics.py` only comment lines of the header were changed: the lines that name the
origin of the code, and one line in which the syllabifier is now attributed to the authors. In
`third_party/asr_ctc/normalize.py` the comment lines that name the origin and the first line of the module
docstring were changed. In `eval/common.py` only the line with the default named in Section 3 was changed; in
`tools/tts_eval_check.py` that default, its help text and one added `import` line. The table gives both checksums
so that this statement can be held against the authors' files.

## 5. The model archives

The model record holds 17 zip archives, stored without compression, and five loose files: `README.md`,
`LICENSE-WEIGHTS.txt`, `SHA256SUMS.txt` (the archives and the other loose files), `checkpoints.sha256` (the files
inside the archives, apart from the information folders, in the format of `sha256sum -c`) and `registry.csv` (a
copy of `experiments/registry.csv`). Paths inside an archive are relative to the repository root: unpacked there,
the files lie where the code looks for them. Each archive also has an information folder
`zenodo_release_info/<archive name>/` with `README.md`, `LICENSE-WEIGHTS.txt` and `MANIFEST.json`.

- **Matcha-TTS** (12 archives, 35 runs): one file `experiments/<run_id>/checkpoints/step=NNNNNNNN.ckpt` per run,
  byte-identical to the evaluated file; for the two pre-training runs, the checkpoint from which the `init-usc` runs
  started. The files are Lightning checkpoints: they also hold the optimiser state, and they hold absolute paths of
  the training machine in the hyper-parameters of the data module and in the state of the checkpoint callback
  (decision 4). The project loads them with `weights_only=False` (`torch.load` in `recipes/m4_matcha/compat.py`,
  `load_from_checkpoint` in `recipes/m4_matcha/synth.py`), which unpickles Python objects; compare the SHA-256 of a
  downloaded file before loading it.
- **Vocoder:** the generator `experiments/voc_hifigan_ft/checkpoints/g_00200000` and its `config.json`. The training
  code writes this configuration twice with the same content, into the run folder and beside the checkpoints
  (`recipes/vocoder_hifigan/train.py`). The archives take the copy of the run folder and place it beside the
  generator, where `recipes/vocoder_hifigan/model_io.py` looks first. The vocoder has its own archive and is
  repeated in every Matcha-TTS archive, so that each of them can be used alone.
- **VITS (M3):** two folders, `checkpoint-125000` (selected) and `checkpoint-20000` (equal steps), each with
  `model.safetensors`, `config.json`, `vocab.json`, `tokenizer_config.json`, `special_tokens_map.json` and
  `state.json`. The folders from which the archive was built held no resume state (their `state.json` says
  `pruned` true), so nothing was left out.
- **MMS-VITS (M5):** one folder, `checkpoint-22500`, with the same six file names. Seven files that serve only to
  resume training are left out (discriminator, two optimiser states, two scheduler states, gradient scaler, random
  state; 852,176,222 bytes). `state.json` is therefore not the file of the study: it is rewritten as the pruning
  step of the project writes it (`recipes/m3m5_vits/checkpoints.py`: the seven entries removed from `files`,
  `resumable` false, `pruned` true). The registry checksum of a VITS or MMS-VITS run is that of `model.safetensors`.
- **F5-TTS** (2 archives): one file `experiments/<run_id>/checkpoints/step=NNNNNNNN.pt` per run and the vocabulary
  `data/processed/f5/vocab.txt`. Not included: the reference recording and its transcript (corpus material), the
  record `data/processed/f5/reference.json` that identifies it, and the duration files under
  `experiments/m6_f5_durations/`. Synthesis as in the study needs the corpus: `recipes/m6_f5/synth.py` takes the
  reference recording and its transcript from the training manifest and, when `reference.json` is present, compares
  the SHA-256 of the audio with the value recorded there. The identifier of the recording and the first eight digits
  of that SHA-256 are the constants `F5_REF_ID` and `F5_REF_SHA_PREFIX` of `recipes/trackc/pins.py`; the synthesis
  command takes an identifier with `--ref-id`. The training code writes the licence string `DERIVED_LICENSE` of
  `recipes/m6_f5/common.py` into every checkpoint. It ends with "Recipe code MIT."; the code of this release is
  under the Apache License 2.0 (decision 1), and the string was left as it is.

All models except the two pre-training models were trained or fine-tuned on recordings of the single speaker of the
FeruzaSpeech corpus. The archive of the two pre-training models also holds the vocoder, which was fine-tuned on
these recordings. `LICENSE-WEIGHTS.txt` reports, archive by archive, the third-party terms that apply, clause 1.1
among them. Whoever uses the weights is responsible for meeting the terms that apply to that use.

## 6. Hashes that can and cannot be recomputed

Recomputable from the release:

- Every released file against `RELEASE_FILES.sha256`, the three frozen files of Section 4 and the structure of the
  registry: `python tools/verify_release.py`.
- The ten result files and the three frozen files listed in `REPRODUCE.md`: save the two blocks of that file and run
  `sha256sum -c` in the repository root.
- Hashes inside result files that refer to released files: `tool.sha256` and `tool.metrics54_table_sha256` (analysis
  scripts), `refs_sha256.tts_eval`, `d048_table_sha256` and `train2_stats_sha256` (other released files), and in
  `results/metrics54/perf_table.json` the keys `ids_sha256`, `warmup_sha256` and `perf54_sha256_expected`.
- The identifier-list hashes of the full test sets in the three `metrics54` result files (`ids_sha256` and
  `common_ids.sha256` with `n` 1000 or 200): the function `ids_sha256` of `eval/metrics54_table.py`, applied to the
  identifiers of `data/tts_eval/tts_eval_v1.jsonl` in file order (1,000) or to those of the split `test` in
  `data/manifests/feruza_ids.txt` (200). For these notes both values were recomputed and found in the result files.
- `config_hash` of the two VITS runs and of the vocoder run. For these notes it was recomputed from the released
  configuration files with the functions of the recipes, and the values equal the registry. For the Matcha-TTS and
  F5-TTS runs the hash covers the resolved configuration of the training environment; this was not tried.

Recomputable with the model archives unpacked in the repository root:

- `chosen_ckpt_sha256` (37 runs) and `equal_steps_ckpt_sha256` (1 run): `python tools/verify_release.py
  --hash-models`, or `sha256sum -c checkpoints.sha256` with the file of the model record. The first command also
  checks the next two items.
- `init_sha256` of the 12 `init-usc` runs: it is the SHA-256 of the pre-training checkpoint of the same variant.
- The checksum of the vocoder generator. Its registry field `chosen_ckpt_sha256` is empty; the value is printed in
  `model_cards/hifigan_vocoder.md`.

Not recomputable from the release:

- `train_data_sha256` (registry) and `refs_sha256.feruza_test` (result files) are hashes of manifests with corpus
  transcripts. `data/manifests/freeze_train1.json` lists the same values for the FeruzaSpeech manifests; the
  registry holds two further values, for the USC manifest and for the F5-TTS trial runs. Rebuilding the manifests
  needs the corpus and the authors' ASR models (Section 7); this was not tried for the release.
- `init_sha256` of the other runs refers to files that are not released: third-party base weights (F5-TTS v1 Base,
  the UNIVERSAL_V1 generator; the same values are pinned in `recipes/m6_f5/common.py` and
  `recipes/vocoder_hifigan/model_io.py`) and the weight files of the initialisation folders of the two VITS runs,
  which the recipe builds locally (`prepare-init`).
- Hashes of input files inside the result files (among them `inputs`, `systems.*.source`, `rows`, `rate_ref` and
  the per-system keys that end in `_sha256`) refer to files under `experiments/` that are not released. The
  identifier lists with 991 entries (`le30`, and `common_ids` and `ids_sha256` with `n` 991) depend on duration and
  score files under `experiments/` and cannot be rebuilt from the release.
- `git_commit` (three values in the registry; the prefix `6a9e1ab` in three model cards) refers to the unpublished
  development history. Checksums that documents cite from the internal decision log cannot be looked up either.
- Checkpoints of a new training run: `REPRODUCE.md` states that training and synthesis are not bit-reproducible on
  another GPU or driver, so the registry checksums hold only for the runs of the study.

Line ends: `data/tts_eval/tts_eval_v1.jsonl` has CRLF line ends, and its recorded SHA-256 is that of these bytes.
`data/tts_eval/check_report_v1_freeze.json` holds two values for it: `inputs.input_jsonl.sha256` (the file) and
`outputs.draft.sha256` (the same 1,000 rows with LF line ends).

## 7. Notes for readers of the code

- Comments, docstrings and documents were written during the work. They cite documents that are not released
  (Section 2): the decision log as `DECISIONS`, `docs/DECISIONS.md` or by entry (`D-002` to `D-056`); the work plan
  as `PLAN` or `docs/PLAN.md` (for example `PLAN stage 6`); the question list as `docs/QUESTIONS.md` or by entry
  (`Q0`, `Q6`); the task description as `docs/TOPSHIRIQ_tts.md`, `TOPSHIRIQ` or "spec" (`spec 7.2`, `spec Appendix
  B`); the reports as `reports/...`; and the research notes as `docs/research/f5_notes.md`, `frontend_notes`,
  `vits_notes`, "research notes #N" or "research notes A.1". `docs/research/eval_notes.md` is released.
- Some files cite documents of the authors' CTC ASR code base, which are not released either. The copied file
  `eval/stats.py` cites `PLAN.md P8.4`, `P8.4a`, `D-036` and `reports/08_eval.md`; the copied file
  `third_party/asr_ctc/normalize.py` cites `ASR CONTRACTS.md 4.1`, `D-029`, `D-032` and a section of the task
  description of that code base; `frontend/syllables.py` cites "D-032 there". These are not the plan, the decision
  log, the task description or the reports of this study.
- In the frozen plan and in the docstring of `frontend/syllables.py` (both checksum-bound), "the user" is the author
  of the study. In comments, documents and the frozen plan, "the ASR project" is the authors' CTC ASR code base
  together with the folder of the authors' ASR models (`$ASR_ROOT`); neither is released.
- `docs/PREREG.md`, whose title begins with "Pre-registration", and the label `PREREG` in comments, identifiers
  (`PREREG_JUDGES`) and test names refer to the analysis plan (version 1.0, dated 2026-11-26) that was frozen
  before the first RQ3 training run. The words "registered" and "not registered" in comments, docstrings and
  result keys (`"registered": false`, `holm_registered`) mark what was fixed in that plan or in a dated entry of the
  decision log, and what was exploratory or descriptive. The plan was not deposited in an external registry, and
  the article calls it prespecified. The plan says that its SHA-256 is recorded in `docs/DECISIONS.md` and that
  deviations are written there; that file is not released, and the checksum is in `REPRODUCE.md` and in Section 4.
- The Uzbek summary at the head of the frozen plan describes the three ASR judges as independent. The article does
  not: it states that the judges are not independent of one another or of the selection model in every respect, and
  it repeats every prespecified contrast with each judge left out in turn (`results/loo/loo_judges_stats.json`, an
  exploratory analysis that was run after all results were known).

Notes from the replacement of machine-specific strings:

- **One folder, two variables.** The queue files in `queues/prep` and `queues/prep_redo` contain the literal `$ASR_ROOT`, which the job shell expands: export `ASR_ROOT` before `tools/cluster/submit.sh` is called. The Python defaults read `UZTTS_ASR_ROOT`. Set both to the same folder.
- **Set-up and cluster scripts.** Run `tools/download_feruza.sh` and the scripts under `tools/setup/` as files, or set `UZTTS_ROOT`: when such a script is piped to `bash` on standard input, the project root is taken from the current directory. The scripts under `tools/cluster/` were not run against a Slurm installation with the placeholder values `clusteruser` and `gpu-node`.
- **Resume and table checks.** `eval.score` stores `scoring_files_sha256` (it includes `third_party/asr_ctc/normalize.py`), and `eval.metrics54` stores `code_files_sha256` (`eval/common.py`, `eval/metrics.py`, `prep/audio.py`). Folders written with the released code carry other values than the folders of the study, so the two cannot be resumed or combined.
- **`data/manifests/usc_stats.json`.** Only the `dataset` label was reworded, to the label that the released `prep/usc.py` writes; every number is unchanged. SHA-256 in the study `d68c222e774230943426650a17c4001ed4505bd66e440d55b3069a9256661537`, in the release `a9900df14071aad1b7a05bb1dc83bd3a129e6a12748c9b8c8fe4cf6823f152bc`.
- **Working documents that are released.** `docs/RUNBOOK_stage4-6.md` and the recipe READMEs were written during the study as instructions for the operator; they describe planned steps as well as completed ones. `recipes/trackc/README.md` is the design document written before the Track C runs; the proposal in its row D2 was not adopted.

What released documents describe and the release does not contain:

- **Evaluation and selection as in the study.** `REPRODUCE.md`, `eval/README.md` and `prep/README.md` take the
  authors' ASR models from a local folder; no command downloads them (decision 8). Without them, the data
  preparation, the checkpoint selection and the scoring with three judges cannot be repeated as in the study.
- **Pre-training data.** `prep.usc` reads the Uzbek Speech Corpus from the same local folder (the manifest
  `data/manifests/usc_train.norm.jsonl` and the audio that it names). The release has no command that downloads
  that corpus, and the manifest is not released.
- **Recomputing the statistics.** The scripts under `tools/analysis/` and the table commands `eval.metrics54_table`,
  `eval.perf54` and `eval.perf54_laptop` read score, metric and timing files under `experiments/`, which are not
  released. The files under `results/` are their outputs.
- **Listening page.** `tools/make_samples_page.py` and step 12 of the table in `REPRODUCE.md` build
  `samples/index.html` from audio under `samples/audio/`. Neither the page nor the audio is released. No listening
  test (MOS, AB) was run in the study.
- **F5-TTS and registry paths.** The two F5-TTS models cannot be used as in the study without access to the corpus
  (Section 5). The registry column `init` names files under `models/` and `experiments/` that exist only after the
  downloads or the unpacking of the model archives.
- **Model cards.** They cite `reports/02_data_card.md`, `reports/04_models.md` and `reports/06_results.md`, which
  are not released. The released sources of figures are `experiments/registry.csv` (runs),
  `data/manifests/feruza_stats.json` (data) and the files under `results/`. It was not checked for the release that
  every figure of the cards can be found in them.
- **Cluster scripts.** `tools/cluster/`, `queues/` and `docs/RUNBOOK_stage4-6.md` describe the Slurm set-up of the
  study. They were not tried on another cluster for the release.
