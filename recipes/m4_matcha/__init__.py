"""M4 Matcha-TTS recipe (CONTRACTS 4.1; spec 9.1). Entry point: `python -m recipes.m4_matcha.run`.

Module map:
- `common`: paths, hashing, run ids, run.json sessions, checkpoint discovery (stdlib only).
- `tokens`: our tokens -> ids; becomes `matcha.text` inside the Matcha process (stdlib + `frontend`).
- `plan`: Hydra override list and config-hash rules for one run (stdlib only).
- `export`: filelists `<abs wav22k>|<tokens>` and mel statistics.
- `matcha_mel`: verbatim copy of Matcha's mel function (the reference for the vocoder, CONTRACTS 4.2).
- `mas`: exact numpy port of Matcha's Cython monotonic alignment search (fallback when the extension is missing).
- `compat`: locate the Matcha checkout, install the `matcha.text` stub and the MAS implementation.
- `data`, `callbacks`, `train`, `synth`: need torch / Lightning / Hydra / Matcha (cluster env).
"""
