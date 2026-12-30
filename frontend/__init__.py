"""Text frontend of the Uzbek TTS benchmark (CONTRACTS sections 1 and 2; spec sections 7.1-7.5).

Pipeline: `text_raw` (Cyrillic) -> `translit.cyr2lat` -> `text_lat` -> `normalize.normalize` -> `text_norm`
-> `syllables.analyze` -> `g2p` / `tokenize.tokens` (variants A, B, C).

Every module here uses only the Python standard library (3.11-compatible). `bogin_ajratish.py` is the authors'
syllabifier; it is imported, never modified (sha256 51ec03e9...b1f078).
"""

__all__ = ["translit", "normalize", "syllables", "g2p", "tokenize"]
