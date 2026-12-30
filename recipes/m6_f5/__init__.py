"""M6 F5-TTS v1 Base fine-tune recipe (Track B, RQ3-F5 / PREREG H3-F5): variant A (characters of text_norm) vs
A+· (`Asyl`: the same characters with U+00B7 between the syllables inside each word), durations fixed at inference.

Modules: common (constants, stdlib), text (F5 strings, vocab, duration rule; stdlib + frontend), prepare (dataset
export), compat / data / train / synth (need envs/f5), download (weights; cluster login node), run (CLI).
"""
