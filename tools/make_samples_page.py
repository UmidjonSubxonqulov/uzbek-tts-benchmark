"""Write samples/index.html (TOPSHIRIQ section 11 item 2; D-054 section 5, D-055).

One TTS-Eval sentence per category (`tse_<category>_001`, the D-053 CPU set: every system synthesised all of them),
the same sentences for every system, the evaluation's own 16 kHz outputs (no loudness change). The audio is NOT in
git: `samples/audio/<system>/<id>.wav` is copied from the cluster's `experiments/<system>/eval/tts_eval/` (or
re-synthesised). P1 (FeruzaSpeech voice clone) and FeruzaSpeech recordings are never on this page (D-046, D-054).

usage: python tools/make_samples_page.py   (repo root; stdlib only)
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = [
    ("m4_matcha_A_full_s1", "Matcha A", "harflar; to'liq data (36.4 soat)", "FeruzaSpeech: notijorat"),
    ("m4_matcha_B_full_s1", "Matcha B", "fonemalar; to'liq data", "FeruzaSpeech: notijorat"),
    ("m4_matcha_C_full_s1", "Matcha C", "fonemalar + bo'g'in chegarasi; to'liq data", "FeruzaSpeech: notijorat"),
    ("m4_matcha_B_2h_s1", "Matcha B, 2 soat", "fonemalar; 2 soatlik data, noldan", "FeruzaSpeech: notijorat"),
    ("m4_matcha_C_2h_s1", "Matcha C, 2 soat", "bo'g'in chegarasi bilan; 2 soatlik data, noldan", "FeruzaSpeech: notijorat"),
    ("m4_matcha_B_2h_s1_init-usc", "Matcha B, 2 soat, USC", "USC'da oldindan o'qitilib, 2 soatda davom ettirilgan",
     "FeruzaSpeech: notijorat; USC: CC BY 4.0"),
    ("m4_matcha_C_2h_s1_init-usc", "Matcha C, 2 soat, USC", "USC'da oldindan o'qitilib, 2 soatda davom ettirilgan",
     "FeruzaSpeech: notijorat; USC: CC BY 4.0"),
    ("m6_f5_A_s1", "F5-TTS A", "harflar; F5-TTS v1 Base fine-tune", "CC-BY-NC-4.0 + FeruzaSpeech: notijorat"),
    ("m6_f5_Asyl_s1", "F5-TTS A+·", "harflar + bo'g'in chegarasi; F5-TTS v1 Base fine-tune",
     "CC-BY-NC-4.0 + FeruzaSpeech: notijorat"),
    ("m3_vits_scratch_s1", "VITS (M3)", "noldan o'qitilgan, MMS konfiguratsiyasi, kirill kirish", "FeruzaSpeech: notijorat"),
    ("m5_mms_ft_s1", "MMS-VITS (M5)", "MMS uzb-cyrillic fine-tune", "CC-BY-NC-4.0 + FeruzaSpeech: notijorat"),
    ("trackc_mms_zeroshot", "MMS (Track C)", "o'qitilmagan, tayyor model", "CC-BY-NC-4.0"),
    ("trackc_omnivoice_design", "OmniVoice P0 (Track C)", "o'qitilmagan, tayyor model, ovoz tavsif bilan",
     "og'irliklar CC-BY-NC, kod Apache-2.0"),
]
CATEGORY_UZ = {
    "c01_okina": "o'kina (o', g')", "c02_tutuq": "tutuq belgisi", "c03_ng": "ng birikmasi", "c04_homograph": "omograflar",
    "c05_intonation": "intonatsiya", "c06_numbers": "sonlar", "c07_abbrev": "qisqartmalar", "c08_clusters": "undosh to'dalari",
    "c09_long": "uzun gap", "c10_names": "atoqli otlar", "c11_syllables": "bo'g'in tuzilishi",
}

CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#5d5d58;--card:#ffffff;--line:#e3e0d8;--accent:#2f5d8a}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#151514;--fg:#ecebe6;--muted:#a3a29b;--card:#1f1f1d;--line:#34332f;--accent:#8db4dc}}
:root[data-theme=dark]{--bg:#151514;--fg:#ecebe6;--muted:#a3a29b;--card:#1f1f1d;--line:#34332f;--accent:#8db4dc}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1040px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.6rem;margin:0 0 4px}
h2{font-size:1.1rem;margin:0 0 2px}
.muted{color:var(--muted)}
.note{border-left:3px solid var(--accent);padding:8px 12px;background:var(--card);margin:16px 0}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 14px 6px;margin:18px 0}
.text{font-size:1.02rem;margin:6px 0 10px}
table{width:100%;border-collapse:collapse}
td{padding:6px 4px;border-top:1px solid var(--line);vertical-align:middle}
td.sys{width:42%}
.sysname{font-weight:600}
.sysdesc{font-size:.85rem;color:var(--muted)}
audio{width:100%;height:34px}
@media (max-width:640px){td{display:block;width:100%!important;border-top:none}tr{display:block;border-top:1px solid var(--line);padding:4px 0}}
"""


def main() -> int:
    rows = {}
    with open(ROOT / "data" / "tts_eval" / "tts_eval_v1.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = r
    ids = [ln.strip() for ln in (ROOT / "data" / "tts_eval" / "perf54_ids.txt").read_text(encoding="utf-8").splitlines()
           if ln.strip().endswith("_001")]
    missing = [f"{s}/{u}" for s, *_ in SYSTEMS for u in ids if not (ROOT / "samples" / "audio" / s / f"{u}.wav").is_file()]
    parts = ["<!doctype html><html lang=\"uz\"><head><meta charset=\"utf-8\">",
             "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">",
             "<title>O'zbek TTS namunalari</title>", f"<style>{CSS}</style></head><body><main>",
             "<h1>O'zbek TTS benchmarki: namunalar</h1>",
             f"<p class=\"muted\">{len(ids)} ta gap (TTS-Eval v1, har toifadan bittasi), {len(SYSTEMS)} ta tizim, "
             "hammasi seed 1. Audio baholashda yozilgan 16 kHz chiqishlarning o'zi, ovoz balandligi o'zgartirilmagan.</p>",
             "<div class=\"note\"><b>Litsenziya.</b> FeruzaSpeech'da o'qitilgan modellar va ularning chiqishlari faqat "
             "notijorat akademik maqsadda ishlatiladi. MMS va F5-TTS og'irliklari CC-BY-NC-4.0, OmniVoice og'irliklari "
             "CC-BY-NC. Sahifada FeruzaSpeech'ning asl yozuvlari va P1 (FeruzaSpeech ovozini klonlash) chiqishlari yo'q. "
             "Bu sahifa tinglash testi emas: subyektiv baholash o'tkazilmagan (D-054).</div>",
             "<p class=\"muted\">Audio fayllar git'da yo'q: <code>samples/audio/&lt;tizim&gt;/&lt;id&gt;.wav</code> "
             "klasterdagi <code>experiments/&lt;tizim&gt;/eval/tts_eval/</code> dan ko'chiriladi.</p>"]
    for u in ids:
        r = rows[u]
        cat = r["category"]
        parts.append(f"<section><h2>{html.escape(CATEGORY_UZ.get(cat, cat))} <span class=\"muted\">({html.escape(u)})</span></h2>")
        parts.append(f"<p class=\"text\">{html.escape(r['text'])}</p>")
        if r["text_norm"] != r["text"].lower():
            parts.append(f"<p class=\"muted\">O'qilish shakli: {html.escape(r['text_norm'])}</p>")
        parts.append("<table>")
        for s, name, desc, lic in SYSTEMS:
            src = f"audio/{s}/{u}.wav"
            parts.append(f"<tr><td class=\"sys\"><div class=\"sysname\">{html.escape(name)}</div>"
                         f"<div class=\"sysdesc\">{html.escape(desc)}; {html.escape(lic)}</div></td>"
                         f"<td><audio controls preload=\"none\" src=\"{html.escape(src)}\"></audio></td></tr>")
        parts.append("</table></section>")
    parts.append("<p class=\"muted\">Yaratildi: <code>tools/make_samples_page.py</code>. Natijalar: "
                 "<code>reports/06_results.md</code>, <code>reports/FINAL_REPORT.md</code>.</p></main></body></html>")
    out = ROOT / "samples" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}: {len(ids)} sentences x {len(SYSTEMS)} systems; missing audio {len(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
