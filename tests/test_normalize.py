"""Uzbek Latin normalization (CONTRACTS 1, 2.2; spec 6.2; docs/research/frontend_notes.md 3, 5, 6).

N*, A* and P* are the tagged cases of frontend_notes 3.6, 5.5 and 6 (IMLO = 1995 spelling rules, KASR / INFOEDU =
school grammar sources, J = our judgement). All sentences are our own, not FeruzaSpeech transcripts.
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frontend import normalize as N  # noqa: E402
from frontend.normalize import FLAGS, PUNCT, cardinal, normalize, normalize_with_flags, ordinal  # noqa: E402

NUMBERS = [
    ("0", "nol"), ("5", "besh"), ("11 19", "o'n bir o'n to'qqiz"),
    ("21 40 50 99", "yigirma bir qirq ellik to'qson to'qqiz"), ("100, 105", "yuz, yuz besh"),
    ("500", "besh yuz"), ("1000", "bir ming"), ("1995", "bir ming to'qqiz yuz to'qson besh"),
    ("40601", "qirq ming olti yuz bir"), ("100000", "yuz ming"), ("1 000 000", "bir million"),
    ("3000000005", "uch milliard besh"), ("1000000000000", "bir trillion"),
    ("1-, 2-, 6-, 7-, 10-", "birinchi, ikkinchi, oltinchi, yettinchi, o'ninchi"),
    ("20-, 40-, 50-", "yigirmanchi, qirqinchi, elliginchi"), ("7-sinf", "yettinchi sinf"),
    ("3-, 7-, 8-sinf", "uchinchi, yettinchi, sakkizinchi sinf"), ("60-yillar", "oltmishinchi yillar"),
    ("1785-", "bir ming yetti yuz sakson beshinchi"), ("5-chi 2-nchi", "beshinchi ikkinchi"),
    ("1-si", "birinchisi"), ("2026-yil", "ikki ming yigirma oltinchi yil"),
    ("2026-yilda", "ikki ming yigirma oltinchi yilda"),
    ("1991-yilning 1-sentabri", "bir ming to'qqiz yuz to'qson birinchi yilning birinchi sentabri"),
    ("1990-yillarda", "bir ming to'qqiz yuz to'qsoninchi yillarda"), ("2018 yil", "ikki ming o'n sakkizinchi yil"),
    ("10 yil davomida", "o'n yil davomida"), ("30 yillik", "o'ttiz yillik"), ("5-mart", "beshinchi mart"),
    ("5 mart", "beshinchi mart"), ("5-6 yanvar", "beshinchi-oltinchi yanvar"), ("XX asr", "yigirmanchi asr"),
    ("X sinf", "o'ninchi sinf"), ("Yelizaveta II", "yelizaveta ikkinchi"), ("14:30", "o'n to'rt o'ttiz"),
    ("soat 9.00 da", "soat to'qqizda"), ("05:45", "besh qirq besh"), ("9:05", "to'qqiz nol besh"),
    ("10:00", "o'n"), ("2,5 2.5", "ikki butun o'ndan besh ikki butun o'ndan besh"),
    ("0,71", "nol butun yuzdan yetmish bir"), ("3,05", "uch butun yuzdan besh"),
    ("4,000 kvadrat", "to'rt ming kvadrat"),
    ("28,639 million", "yigirma sakkiz butun mingdan olti yuz o'ttiz to'qqiz million"),
    ("800.000 tonna", "sakkiz yuz ming tonna"), ("1/2 2/3 ½", "ikkidan bir uchdan ikki yarim"),
    ("80%", "sakson foiz"), ("7%ga", "yetti foizga"), ("7%i", "yetti foizi"), ("10-15", "o'n-o'n besh"),
    ("10-15 ta", "o'n-o'n beshta"), ("3-4 ta", "uch-to'rtta"), ("1-0 hisobida", "bir-nol hisobida"),
    ("1990-1995 yillar",
     "bir ming to'qqiz yuz to'qsoninchi-bir ming to'qqiz yuz to'qson beshinchi yillar"),
    ("5000 so'm", "besh ming so'm"), ("$300", "uch yuz dollar"), ("$60 ming", "oltmish ming dollar"),
    ("$300 dollardan", "uch yuz dollardan"), ("$23 millionlik", "yigirma uch million dollarlik"),
    ("€20", "yigirma yevro"), ("19ning", "o'n to'qqizning"), ("5ta 5 ta", "beshta beshta"),
    ("100dan", "yuzdan"), ("50ga", "ellikka"), ("40 ga yaqin", "qirqqa yaqin"), ("40gacha", "qirqqacha"),
    ("1000ga", "bir mingga"), ("(15 ga)", "o'n besh gektar"), ("Covid-19", "kovid o'n to'qqiz"),
    ("COVID-19 ga chalindi", "kovid o'n to'qqizga chalindi"),
    ("+44 78-58", "plyus qirq to'rt yetmish sakkiz ellik sakkiz"), ("-5 daraja", "minus besh daraja"),
]

ABBREVIATIONS = [
    ("BMT", "be-em-te"), ("BMTning", "be-em-tening"), ("AQSH AQShda", "aqsh aqshda"), ("MDH", "em-de-ha"),
    ("BBC BBS", "bi-bi-si bi-bi-si"), ("YeI YEI", "ye-i ye-i"), ("NATO", "nato"), ("OAV", "o-a-ve"),
    ("IIV", "i-i-ve"), ("FVV", "ef-ve-ve"), ("SSV", "es-es-ve"), ("YuNESKO YUNESKO", "yunesko yunesko"),
    ("COVID", "kovid"), ("SHHT ShHT", "sha-ha-te sha-ha-te"), ("SSSR", "es-es-es-er"), ("XQZ", "xa-qa-ze"),
    ("BAXT", "baxt"), ("5 kg", "besh kilogramm"), ("10 km", "o'n kilometr"),
    ("25 sm", "yigirma besh santimetr"), ("90 mm", "to'qson millimetr"), ("105 m", "yuz besh metr"),
    ("3 mln", "uch million"), ("32 mlrd. dollar", "o'ttiz ikki milliard dollar"), ("2 t", "ikki tonna"),
    ("2 l", "ikki litr"), ("5 ming", "besh ming"), ("v.b. bor", "va boshqalar bor"),
]

PUNCTUATION = [
    ("Salom, dunyo!", "salom, dunyo!"), ("U keldi... Keyin", "u keldi. keyin"), ("ota - ona", "ota— ona"),
    ("ota-ona", "ota-ona"), ("«Salom», dedi.", "salom, dedi."), ("— Qayerga? — dedi.", "qayerga?— dedi."),
    ("o‘g‘il ma’no maʼno", "o'g'il ma'no ma'no"), ("'salom'", "salom"), ("bog'", "bog'"),
    ("mo''jiza", "mo'jiza"), ("Twitter'ga", "tvitterga"), ("Privé", "prive"), ("Nima?!", "nima?"),
    ("(BMT)", "be-em-te"),
]

OWN_SENTENCES = [
    ("Men 2024-yilning 3-mayida Samarqandga bordim.",
     "men ikki ming yigirma to'rtinchi yilning uchinchi mayida samarqandga bordim."),
    ("Narxi $15 milliard dollarlik loyiha.", "narxi o'n besh milliard dollarlik loyiha."),
    ("Kitob 1900. yil yozilgan.", "kitob bir ming to'qqiz yuzinchi yil yozilgan."),
    ("Bu Sh. Rashidov ko'chasi.", "bu sha rashidov ko'chasi."),
    ("Uchrashuv soat 22:30da boshlandi.", "uchrashuv soat yigirma ikki o'ttizda boshlandi."),
    ("Bozorda 7,5 ming so'm turadi.", "bozorda yetti butun o'ndan besh ming so'm turadi."),
    ("Ular 7-8-asrlarda yashagan.", "ular yettinchi-sakkizinchi asrlarda yashagan."),
    ("Harorat -15 darajaga tushdi.", "harorat minus o'n besh darajaga tushdi."),
    ("Bu yil 15 de-kabr kuni.", "bu yil o'n beshinchi dekabr kuni."),
    ("Biz kun.uz saytini o'qiymiz.", "biz kun nuqta uz saytini o'qiymiz."),
    ("Bu Facebook dagi sahifa.", "bu feysbukdagi sahifa."),
    ("TV dagi ko'rsatuv.", "te-vedagi ko'rsatuv."),
    ("AQSHning BMT'ga OTMlar GESi", "aqshning be-em-tega o-te-emlar gesi"),
    ("O'ZBEKISTON SO'Z", "o'zbekiston so'z"),
    ("$410 ming AQSH dollari topildi.", "to'rt yuz o'n ming aqsh dollari topildi."),
    ("Narx 5,440 mln so'm.", "narx besh butun mingdan to'rt yuz qirq million so'm."),
    ("Maydoni (1820,4 ga) edi.", "maydoni bir ming sakkiz yuz yigirma butun o'ndan to'rt gektar edi."),
    ("Zilzila 2,5-3 ball edi.", "zilzila ikki butun o'ndan besh-uch ball edi."),
    ("Rejaga 2017-18 yilgi dastur kiradi.", "rejaga ikki ming o'n yettinchi-o'n sakkizinchi yilgi dastur kiradi."),
    ("Covid -19 tarqaldi.", "kovid o'n to'qqiz tarqaldi."),
    ("Film 18+ toifada.", "film o'n sakkiz plyus toifada."),
    ("Telefon: +44 78-58-86-00-02.",
     "telefon: plyus qirq to'rt yetmish sakkiz ellik sakkiz sakson olti nol nol nol ikki."),
    ("Sana: 04.10.2018 16:20", "sana: to'rtinchi oktabr ikki ming o'n sakkizinchi yil o'n olti yigirma"),
    ("Yelizaveta II ning hayoti.", "yelizaveta ikkinchining hayoti."),
    ("XXI-asrda yashaymiz.", "yigirma birinchi asrda yashaymiz."),
    ("II", "ikkinchi"),
    ("Su-30SM samolyoti.", "su o'ttiz es-em samolyoti."),
    ("H&M do'koni.", "ha va em do'koni."),
    ("Samolyot 11.37 da qo'ndi.", "samolyot o'n bir o'ttiz yettida qo'ndi."),
    ("Uzunligi 16.18 metrli.", "uzunligi o'n olti butun yuzdan o'n sakkiz metrli."),
    ("Ovoz 51.34 foiz.", "ovoz ellik bir butun yuzdan o'ttiz to'rt foiz."),
    ("Unga 2,000 nafar keldi.", "unga ikki ming nafar keldi."),
    ("Bu 7% i edi.", "bu yetti foizi edi."),
    ("Vaksina C-130 bilan keldi.", "vaksina si yuz o'ttiz bilan keldi."),
    ("Kitobning sentyabr soni.", "kitobning sentabr soni."),
    ("Ular 1:45 larda keldi.", "ular bir qirq beshlarda keldi."),
    ("Qaymaqom*ning qulog'i.", "qaymaqomning qulog'i."),
    ("Soat 23:00 dan 10:00 ga qadar.", "soat yigirma uchdan o'nga qadar."),
    ("TIV va JOD", "te-i-ve va je-o-de"),
    ("Vitamin C.", "vitamin si."),
    ("Narxi 100 USD.", "narxi yuz dollar."),
    ("U da keldi.", "u da keldi."),
    ("Sputnik V ga ruxsat.", "sputnik vega ruxsat."),
    ("Qanday?- dedi u.", "qanday?— dedi u."),
    ("Keldi,-dedi.", "keldi,— dedi."),
    ("BBCUZBEK.COM sayti", "bi-bi-si uzbek nuqta kom sayti"),
    ("UZAUTO zavodi", "uzauto zavodi"),
    ("Yelizaveta IIning taxti", "yelizaveta ikkinchining taxti"),
    ("U so'z.' Keyin", "u so'z. keyin"),
    ("Kitob «12 Ghazals» nomli.", "kitob o'n ikki ghazals nomli."),
    ("Ular 1990 yillarda keldi.", "ular bir ming to'qqiz yuz to'qsoninchi yillarda keldi."),
    ("1980 yil va 1000 yillik tarix", "bir ming to'qqiz yuz saksoninchi yil va bir ming yillik tarix"),
    ("5 martaba keldi.", "besh martaba keldi."),
    ("3 maydonda o'ynadi.", "uch maydonda o'ynadi."),
]

#: Review round 1 (fixer): signs on ranges, dates with `yil`, Roman numerals, typesetting debris, quote marks.
REVIEW_CASES = [
    # ranges with a percent, degree or currency sign (spec 6.2, Appendix D category 6)
    ("20-30%", "yigirma-o'ttiz foiz"), ("20–30%", "yigirma-o'ttiz foiz"), ("5%-10%", "besh-o'n foiz"),
    ("5%–10%", "besh-o'n foiz"), ("2,5-3%", "ikki butun o'ndan besh-uch foiz"),
    ("Narx 5%-10% ga oshdi.", "narx besh-o'n foizga oshdi."), ("10–15% gacha", "o'n-o'n besh foizgacha"),
    ("10-15%gacha", "o'n-o'n besh foizgacha"), ("$100-200", "yuz-ikki yuz dollar"),
    ("$100-$200", "yuz-ikki yuz dollar"), ("100-200$", "yuz-ikki yuz dollar"), ("€5-10", "besh-o'n yevro"),
    ("$5-10 mln", "besh-o'n million dollar"), ("$5-10 million", "besh-o'n million dollar"),
    ("$5-10dan", "besh-o'n dollardan"), ("20-25°C", "yigirma-yigirma besh daraja"),
    ("narxi 100%Cotton", "narxi yuz foiz kotton"), ("100%li", "yuz foizli"),
    # times and their ranges
    ("14:00-16:00", "o'n to'rt-o'n olti"), ("9:30–18:00 gacha", "to'qqiz o'ttiz-o'n sakkizgacha"),
    ("14:00-16:00gacha", "o'n to'rt-o'n oltigacha"),
    # plus sign and temperature
    ("+30°C", "plyus o'ttiz daraja"), ("+30°", "plyus o'ttiz daraja"), ("+5%", "plyus besh foiz"),
    ("Harorat +35°C gacha.", "harorat plyus o'ttiz besh darajagacha."), ("+2,5", "plyus ikki butun o'ndan besh"),
    ("-10°C dan", "minus o'n darajadan"),
    # negative numbers after an ellipsis or a colon
    ("Kechasi havo -3...-8 daraja sovuq.", "kechasi havo minus uch— minus sakkiz daraja sovuq."),
    ("-3…-8 daraja", "minus uch— minus sakkiz daraja"), ("+2...-3 daraja", "plyus ikki— minus uch daraja"),
    ("0...-5 daraja", "nol— minus besh daraja"), ("-10...-15°C", "minus o'n— minus o'n besh daraja"),
    ("harorat:-5 daraja", "harorat: minus besh daraja"), ("Kecha sovuq...-5 daraja", "kecha sovuq. minus besh daraja"),
    ("Qanday...- dedi.", "qanday.— dedi."), ("5…6", "besh— olti"),
    # dates and years with yil / y.
    ("15.03.2025 yil", "o'n beshinchi mart ikki ming yigirma beshinchi yil"),
    ("Qaror 01.09.2026 yilda qabul qilindi.",
     "qaror birinchi sentabr ikki ming yigirma oltinchi yilda qabul qilindi."),
    ("01.01.2020 yildan", "birinchi yanvar ikki ming yigirmanchi yildan"),
    ("15.03.2025 y. keldi", "o'n beshinchi mart ikki ming yigirma beshinchi yil keldi"),
    ("15.03.2025 y.", "o'n beshinchi mart ikki ming yigirma beshinchi yil."),
    ("15.03.2025-yil", "o'n beshinchi mart ikki ming yigirma beshinchi yil"),
    ("15.03.2025-yilda", "o'n beshinchi mart ikki ming yigirma beshinchi yilda"),
    ("15.03.2025da", "o'n beshinchi mart ikki ming yigirma beshinchi yilda"),
    ("2026-y. keldi", "ikki ming yigirma oltinchi yil keldi"), ("2026-y.da", "ikki ming yigirma oltinchi yilda"),
    ("2026 y.da", "ikki ming yigirma oltinchi yilda"),
    ("2025/2026 o'quv yili", "ikki ming yigirma beshinchi-ikki ming yigirma oltinchi o'quv yili"),
    ("2023/24 mavsumi", "ikki ming yigirma uchinchi-yigirma to'rtinchi mavsumi"),
    ("1999/00 mavsumi", "bir ming to'qqiz yuz to'qson to'qqizinchi-ikki minginchi mavsumi"),
    ("2/3 qismi", "uchdan ikki qismi"), ("1500/2000", "ikki mingdan bir ming besh yuz"),
    # the ordinal marker only with a suffix after it
    ("3-chiqish yo'li", "uchinchi chiqish yo'li"), ("5-chiziq", "beshinchi chiziq"), ("2-chipta", "ikkinchi chipta"),
    ("5-chisi", "beshinchisi"), ("5chilar", "beshinchilar"),
    # Roman numerals before a lowercase word and Roman ranges
    ("II jahon urushi", "ikkinchi jahon urushi"), ("III darajali", "uchinchi darajali"),
    ("II bosqich", "ikkinchi bosqich"), ("II va III jahon", "ikkinchi va uchinchi jahon"),
    ("XIX–XX asrlar", "o'n to'qqizinchi-yigirmanchi asrlar"), ("IV-V asrlarda", "to'rtinchi-beshinchi asrlarda"),
    ("XVIII-XIX asrlarda", "o'n sakkizinchi-o'n to'qqizinchi asrlarda"),
    ("VII-VIII-asrlarda", "yettinchi-sakkizinchi asrlarda"), ("CD disk", "si-de disk"), ("MXX raisi", "em-xa-xa raisi"),
    # mln / mlrd / trln wherever they are split off
    ("mlrd.so'm", "milliard so'm"), ("mln.dollar", "million dollar"), ("5 mln'", "besh million"),
    ("3 mlrd' dollar", "uch milliard dollar"),
    # typesetting debris: line-break hyphens, datelines, glued closing quotes
    ("ke- yin", "keyin"), ("Ke- yin keldi.", "keyin keldi."), ("nima- ga", "nimaga"), ("jo- yiga", "joyiga"),
    ("aql- zakovat", "aql zakovat"), ("shahri- afsonaviy", "shahri afsonaviy"), ("Qusha-da-si", "qushadasi"),
    ("qil-mi-sh", "qil-mi-sh"), ("Zay-ni-lar", "zaynilar"),
    ("kelibsan”dedi", "kelibsan dedi"), ("davlat”jangarilari", "davlat jangarilari"), ("keldi\"mi", "keldimi"),
    ("“O'zbekiston”ning", "o'zbekistonning"), ("chux”lash", "chuxlash"),
    # apostrophes: a quote mark between two consonants is dropped, s'h is kept, a closing single quote after o
    ("'Islomiy davlat'ga", "islomiy davlatga"), ("Gallup'ning", "gallupning"), ("kun.uz'ga", "kun uzga"),
    ("Is'hoq mus'haf", "is'hoq mus'haf"), ("san'at jur'at", "san'at jur'at"),
    ("U 'Yangi kino' dedi.", "u yangi kino dedi."), ("'kino'", "kino"),
    ("U 'katta bog'' dedi.", "u katta bog' dedi."), ("'Bu bog' katta' dedi", "bu bog' katta dedi"),
    ("'Yangi kino.' Bog' katta.", "yangi kino. bog' katta."), ("Bog' va tog'", "bog' va tog'"),
]


@pytest.mark.parametrize("text,expected", NUMBERS + ABBREVIATIONS + PUNCTUATION + OWN_SENTENCES + REVIEW_CASES)
def test_cases(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize("text,expected", NUMBERS + ABBREVIATIONS + PUNCTUATION + OWN_SENTENCES + REVIEW_CASES)
def test_idempotent_on_cases(text, expected):
    out = normalize(text)
    assert normalize(out) == out


_REVIEW_FLAGS = {"narxi 100%Cotton": ["latin_foreign_word"], "CD disk": ["unknown_abbrev", "latin_foreign_word"]}


@pytest.mark.parametrize("text", [t for t, _ in REVIEW_CASES])
def test_review_case_flags(text):
    """The readings above are complete (nothing is dropped), so they raise no flag unless listed here."""
    assert normalize_with_flags(text)[1] == _REVIEW_FLAGS.get(text, [])


@pytest.mark.parametrize("text,flag", [
    ("1,234,567,890,123,456,789", "unexpanded_digit"), ("1.000.000.000.000.000.000", "unexpanded_digit"),
    ("10000000000000000-yil", "unexpanded_digit"), ("$5-10%", "unexpanded_digit"), ("5%10", "unexpanded_digit"),
    ("5%c", "latin_foreign_word"),
])
def test_review_flags(text, flag):
    """Digits beyond the cardinal range and unreadable sign mixtures are flagged, never dropped silently."""
    out, flags = normalize_with_flags(text)
    assert flag in flags
    assert not re.search(r"\d", out)


def test_assemble_is_the_inventory_safety_net():
    """If a handler ever leaves digits, symbols, c or w in a word, `_assemble` removes them and flags it."""
    flags: set[str] = set()
    assert N._assemble([("w", "foizc"), ("w", "wa"), ("w", "choy")], flags) == "foizk va choy"
    assert flags == {"latin_foreign_word"}
    flags = set()
    assert N._assemble([("w", "besh5"), ("p", "."), ("w", "a%b")], flags) == "besh. ab"
    assert flags == {"unexpanded_digit", "foreign_char"}


@pytest.mark.parametrize("text", ["$5-10%", "5%10", "1+1", "5°10", "€5/10"])
def test_fallback_reads_signs(text):
    """The digit-run fallback reads % ° + and currency signs instead of dropping them."""
    out = normalize(text)
    assert any(w in out for w in ("foiz", "daraja", "plyus", "dollar", "yevro")), out


# ----------------------------------------------------------------------------------- flags

@pytest.mark.parametrize("text,flag", [
    ("XQZ", "unknown_abbrev"), ("BAXT", "unknown_abbrev"), ("Privé", "foreign_char"),
    ("Privé", "latin_foreign_word"), ("Twitter'ga", "latin_foreign_word"), ("Westgate", "latin_foreign_word"),
    ("kun.uz", "latin_foreign_word"), ("Салом", "foreign_char"), ("Shanxai 中国", "foreign_char"),
    ("1.2.3.4", "unexpanded_digit"), ("12345678901234567890", "unexpanded_digit"),
    ("1/0", "unexpanded_digit"), ("5-6-7-sinf", "unexpanded_digit"),
])
def test_flags(text, flag):
    out, flags = normalize_with_flags(text)
    assert flag in flags
    assert not re.search(r"\d", out)


@pytest.mark.parametrize("text", ["Salom, dunyo!", "BMT va AQSH", "2026-yil 5 kg", "o'g'il ma'no"])
def test_no_flags_for_regular_text(text):
    assert normalize_with_flags(text)[1] == []


def test_flags_are_known_and_ordered():
    _, flags = normalize_with_flags("XQZ Privé 1.2.3.4 Westgate")
    assert flags == [f for f in FLAGS if f in flags]
    assert set(flags) <= set(FLAGS)
    assert len(flags) == len(set(flags))


# ----------------------------------------------------------------------------------- invariants

ODD_INPUTS = [
    "", "   ", "—", "...", "«»", "'", "-", "--", "5", "-5", "+", "%", "$", "1/0", "0/0", "½", "²", "km²",
    "Ўзбекистон 2026", "é", "a​b", "x y", "1 000", "\t\n", "#tag @user", "a & b",
    "so'z,so'z", "dedi:Salom", "keldi.Keyin", "J.Aripov", "(a)(b)", "[1]", "1)", "1.", "1,", "a—b", "a–b",
    "1–2", "1...2", "?!?!", "!!!", "ʻʼ‘’`´", "o''", "g''", "''o", "MiG-29", "F-16", "5G", "COVID-19ning",
    "100%li", "$", "€5", "5€", "5$", "1½", "3¾ litr", "V", "Sh.", "s.", "y.", "2026 y.", "2026 y. keldi",
    "999999999999999", "1000000000000000", "0,000", "0.5", "00", "007", "1-2-3", "12-34-56", "+998 90 123",
    "10:61", "25:00", "24:00", "1:2:3", "°C", "25°C", "5 °", "100m²", "§ 5", "a = b", "№5", "x·y", "a␣b",
    "<pad>", "ﬁle", "Ǆ", "ß", "İstanbul", "Ōsaka", "naïve", "Ελλάδα", "שלום", "مرحبا",
    "5%c", "80%ABC", "IIning 5chiABC", "100%Cotton", "$mlrd", "5%10", "$5-10%", "sh-", "sh-+", "x-°°", "1.000-y",
    "2,5sh-+", "y-", "'", "'o'", "''o''", "kino'", "'bog'", "' '", "s'h", "S'H", "-3...-8", "…-5", ":-5", "+-5",
    "5-%", "%-5", "$-5", "5$-", "14:00-", "-14:00", "2025/", "/2026", "2025/2026/2027", "1.2.2026-y.",
    "XIX-", "-XX", "XIX-XX-XXI", "IV-V-", "ke- ", " - yin", "a- b- c", "cw", "WWW", "w'c", "Caesar's",
]


#: The output alphabet: a-z without c (except in ch) and w, apostrophe, hyphen, space and PUNCT.
_INVENTORY = re.compile(r"[abd-vx-z' ,.?!:;—-]*")


@pytest.mark.parametrize("text", ODD_INPUTS)
def test_output_inventory_and_idempotency(text):
    out, flags = normalize_with_flags(text)
    assert _INVENTORY.fullmatch(out.replace("ch", "")), out
    assert out == out.strip() and "  " not in out
    assert not any(tok.strip(",.?!:;—") == "" for tok in out.split())     # every mark follows a word
    assert normalize(out) == out
    assert set(flags) <= set(FLAGS)


def test_punct_constant():
    assert PUNCT == (",", ".", "?", "!", ":", ";", "—")


def test_output_words_are_syllabifiable():
    from frontend.syllables import analyze

    for text, _ in NUMBERS + ABBREVIATIONS + PUNCTUATION + OWN_SENTENCES + REVIEW_CASES:
        analyze(normalize(text))       # raises on characters outside the inventory


def test_outputs_encode_in_every_variant():
    """Every output tokenizes and encodes in A/B/C (a c or w in text_norm would raise KeyError here)."""
    from frontend import tokenize as T

    texts = [t for t, _ in NUMBERS + ABBREVIATIONS + PUNCTUATION + OWN_SENTENCES + REVIEW_CASES] + ODD_INPUTS
    for v in T.VARIANTS:
        vocab = T.build_vocab(v)
        for text in texts:
            T.encode(T.tokens(normalize(text), v), vocab)


# ----------------------------------------------------------------------------------- number words

_UNITS = {"nol": 0, "bir": 1, "ikki": 2, "uch": 3, "to'rt": 4, "besh": 5, "olti": 6, "yetti": 7, "sakkiz": 8,
          "to'qqiz": 9}
_TENS = {"o'n": 10, "yigirma": 20, "o'ttiz": 30, "qirq": 40, "ellik": 50, "oltmish": 60, "yetmish": 70,
         "sakson": 80, "to'qson": 90}
_SCALE = {"ming": 10 ** 3, "million": 10 ** 6, "milliard": 10 ** 9, "trillion": 10 ** 12}


def _parse(words: str) -> int:
    """Independent reading of cardinal words (test oracle)."""
    total, group = 0, 0
    for w in words.split():
        if w in _UNITS:
            group += _UNITS[w]
        elif w in _TENS:
            group += _TENS[w]
        elif w == "yuz":
            group = (group or 1) * 100
        elif w in _SCALE:
            total += (group or 1) * _SCALE[w]
            group = 0
        else:
            raise ValueError(w)
    return total + group


def test_cardinal_round_trip_random():
    rng = random.Random(20261126)
    values = list(range(0, 1200)) + [rng.randrange(10 ** k) for k in range(2, 16) for _ in range(300)]
    for v in values:
        assert _parse(cardinal(v)) == v, (v, cardinal(v))


def test_cardinal_shape():
    assert cardinal(1100) == "bir ming yuz"
    assert cardinal(2_000_100) == "ikki million yuz"
    assert cardinal(1_000_005) == "bir million besh"
    assert cardinal(10 ** 15) == "bir nol nol nol nol nol nol nol nol nol nol nol nol nol nol nol"
    assert cardinal(-7) == "minus yetti"


@pytest.mark.parametrize("n,expected", [
    (1, "birinchi"), (2, "ikkinchi"), (3, "uchinchi"), (4, "to'rtinchi"), (6, "oltinchi"), (7, "yettinchi"),
    (9, "to'qqizinchi"), (10, "o'ninchi"), (20, "yigirmanchi"), (30, "o'ttizinchi"), (50, "elliginchi"),
    (60, "oltmishinchi"), (80, "saksoninchi"), (100, "yuzinchi"), (1000, "bir minginchi"), (0, "nolinchi"),
    (1785, "bir ming yetti yuz sakson beshinchi"), (10 ** 6, "bir millioninchi"),
])
def test_ordinal(n, expected):
    assert ordinal(n) == expected


def test_hundred_one_constant_is_the_single_switch(monkeypatch):
    monkeypatch.setattr(N, "HUNDRED_ONE", "bir yuz")
    assert cardinal(100) == "bir yuz"
    assert cardinal(1150) == "bir ming bir yuz ellik"


@pytest.mark.parametrize("phrase,suffix,expected", [
    ("ellik", "ga", "ellikka"), ("qirq", "gacha", "qirqqacha"), ("besh", "da", "beshda"),
    ("yigirma", "i", "yigirmasi"), ("foiz", "si", "foizi"), ("bir ming", "ga", "bir mingga"),
    ("o'n", "ta", "o'nta"), ("BMT", "'ga", "BMTga"),
])
def test_attach_suffix(phrase, suffix, expected):
    assert N.attach_suffix(phrase, suffix) == expected


def test_lexicon_values_are_stable():
    """Respelling outputs must not be respelled again (idempotency)."""
    for v in N.RESPELL.values():
        for w in v.split():
            assert w not in N.RESPELL or N.RESPELL[w] == w
            assert normalize(w) == w
    for v in N.ABBREV.values():
        assert normalize(v) == v
