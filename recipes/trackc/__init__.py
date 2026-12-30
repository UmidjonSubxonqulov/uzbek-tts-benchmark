"""Track C (D-034): the uncontrolled comparison with existing open systems.

Systems (names fixed in `pins.SYSTEMS`; they enter the analysis rng keys):
- `trackc_mms_zeroshot`: facebook/mms-tts-uzb-script_cyrillic zero-shot, synthesised by the existing VITS recipe
  (`recipes.m3m5_vits.run synth --ckpt models/mms_tts_uzb_cyrillic/hf`), unchanged.
- `trackc_omnivoice_design`: k2-fsa/OmniVoice (omnivoice 0.2.1) in voice-design mode, `instruct="female"`, no audio
  of any real person (prompt policy P0). Synthesised by this package (`run synth`).
- `trackc_omnivoice_fzref`: the same model cloning the D-F5-6 FeruzaSpeech train clip (P1, exploratory).
- `trackc_f5uz_fzref`: mrmuminov/f5-tts-uzbek with the P1 prompt, synthesised by the existing F5 recipe
  (`recipes.m6_f5.run synth --weights ema --variant A`), unchanged.

Every model setting comes from `pins.SYSTEMS` (plus `pins.OMNIVOICE_GEN` / `pins.OMNIVOICE_CALL`); the command line
never overrides one. Modules import only the standard library at import time; numpy, soundfile, soxr, torch and
omnivoice are imported inside the functions that need them (CONTRACTS 0), so `check-text`, `card`, `plan-queue`,
`levels` and `download` run in envs/vits, envs/f5 or envs/eval as well. Nothing here writes or logs transcript text:
only ids, characters (OOV reports), counts and hashes.
"""
