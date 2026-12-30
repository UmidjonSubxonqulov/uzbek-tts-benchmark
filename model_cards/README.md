# Model card'lar: o'zbek TTS benchmarki

Sana: 2026-12-16 (og'irliklar va litsenziyalar haqidagi qismlar ochiq reliz uchun yangilangan). Bu papkada FeruzaSpeech'da o'qitilgan model oilalarining card'lari bor (PLAN "Bosqich 7", D-054 §5). Hamma raqamlar repo fayllaridan olingan; manba har jadval ostida. Card'larda `reports/...`, PLAN, TOPSHIRIQ va DECISIONS (D-0xx) deb ko'rsatilgan manbalar loyihaning ichki ish hujjatlari bo'lib, ochiq relizga kiritilmagan (repo ildizidagi `RELEASE_NOTES.md` ga qarang).

**Umumiy shart.** Bu yerdagi hamma model FeruzaSpeech'da o'qitilgan, shuning uchun faqat akademik tadqiqot va notijorat foydalanish uchun (K2Speech ToU §1.1, `docs/licenses/feruzaspeech_terms_2026-11-24.md`). Asl yozuvlar va transkriptlar tarqatilmaydi. Tijoriy foydalanish, jumladan TTS xizmati va ovoz klonlash, K2Speech'ning alohida yozma litsenziyasini talab qiladi. Og'irliklar notijorat tadqiqot uchun Zenodo'da e'lon qilingan (https://doi.org/10.5281/zenodo.25778239): litsenziya CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga (noqonuniy taqlid, firibgarlik yoki aldov uchun ishlatish taqiqlangan). Arxivlar repo ildizida ochilganda fayllar `experiments/<run_id>/checkpoints/` ostiga tushadi (har arxivda `zenodo_release_info/` papkasi ham bor: README, litsenziya matni va fayllarning sha256 ro'yxati; F5 arxivlarida `data/processed/f5/vocab.txt` ham bor); arxiv nomlari har card'ning "Og'irliklar qayerda" bo'limida.

## 1. O'qitilgan oilalar

| Card | Model | Run'lar | GPU-soat jami | Upstream litsenziyalari: kod, boshlang'ich og'irliklar, USC korpusi (bu e'lon qilingan og'irliklarning litsenziyasi emas) |
|---|---|---|---|---|
| [matcha.md](matcha.md) | Matcha-TTS (M4), A / B / C | 21 RQ3 + 2 USC oldindan o'qitish + 12 `_init-usc` | 210.3956 | kod MIT; USC CC BY 4.0 (atribut) |
| [vits_m3_scratch.md](vits_m3_scratch.md) | VITS noldan (M3) | 1 | 50.9725 | kod MIT / Apache-2.0 |
| [mms_vits_ft_m5.md](mms_vits_ft_m5.md) | MMS-VITS fine-tune (M5) | 1 | 6.7772 | MMS CC-BY-NC-4.0 |
| [f5_tts.md](f5_tts.md) | F5-TTS v1 Base fine-tune (M6), A va A+`·` | 2 | 25.4083 | F5TTS_v1_Base CC-BY-NC-4.0 |
| [hifigan_vocoder.md](hifigan_vocoder.md) | umumiy HiFi-GAN V1 (UNIVERSAL_V1 dan) | 1 | 11.8958 | kod MIT; UNIVERSAL_V1: `jik876/hifi-gan` repo'sining checkpoint'i (repo litsenziyasi MIT) |

*Manba: `experiments/registry.csv` (`kind` = main va pretrain; GPU-soat shu fayldan yig'ildi), `reports/04_models.md` §3.*

## 2. Asosiy natijalar (oldindan belgilangan xulosalar)

| Gipoteza | Xulosa (DECISIONS ifodasi) | Manba |
|---|---|---|
| H3 (Matcha C_full − B_full) | ekvivalent ±0.5 f.p. (mutlaq) chegarasida | D-040 |
| H3a (Matcha B_full − A_full) | ekvivalent, ustunlik yo'q | D-040 |
| H4 | qat'iy qadam byudjetlarida C − B 2h'da full'dagidan katta edi | D-040 §3 |
| H3-F5 (A+`·` − A) | shu ikki run orasida ±0.5 f.p. (mutlaq) chegarasida ekvivalent, ustunlik yo'q | D-042 |
| H2 (M5 − M3) | PLAN byudjetlarida (M5 8, M3 55 A100-soat; haqiqiy devor vaqti 6.78 va 50.97) shu ikki run orasida TTS-Eval'da ±0.5 f.p. (mutlaq) chegarasida ekvivalent | D-051 |
| H4b (`_init-usc` − noldan) | B_2h, C_2h: USC init CER'i past (qat'iy byudjetda, bitta USC run'i bilan, baholovchilar USC audiosini ko'rgan); B_10h: ekvivalent ±0.5 f.p. (mutlaq) chegarasida; C_10h: aniqlanmagan | D-051 §5 |

Hamma CER qiymatlari uchta ASR baholovchisining (GigaAM, navai, CORE char) makro CER'i. Oilalar orasidagi solishtirish nazoratsiz.

## 3. Track C: bu yerda o'qitilmagan

Quyidagi tizimlar o'qitilmagan, faqat sintez va baholash qilingan. Ular uchun model card yozilmaydi; tafsilotlar `reports/04_models.md` §9 va `recipes/trackc/README.md` da.

| Tizim | Model | Og'irliklar litsenziyasi | Izoh |
|---|---|---|---|
| `trackc_mms_zeroshot` | `facebook/mms-tts-uzb-script_cyrillic` @ `a78336f1…` | CC-BY-NC-4.0 | o'z ovozi (FeruzaSpeech diktori emas) |
| `trackc_omnivoice_design` (P0) | `k2-fsa/OmniVoice` @ `3fc979d1…`, `omnivoice==0.2.1` | CC-BY-NC (kod Apache-2.0; audio tokenizer Boson Higgs Audio 2 Community License) | asosiy shart, real inson audiosi yo'q |
| `trackc_omnivoice_fzref` (P1) | o'sha model, FeruzaSpeech train klipi bilan klonlash | o'sha | faqat razvedka; chiqishlar klasterda qoladi |

*Manba: D-046 §1–2, D-049.*

## 4. Umumiy cheklovlar

- MOS va AB tinglash testlari o'tkazilmagan; tabiiylik haqida inson bahosi yo'q. UTMOSv2 faqat yordamchi metrika (D-054 §1).
- RTF va peak VRAM toza A100 da D-053 protokoli bo'yicha o'lchangan (job 4316, D-055; `reports/06_results.md` §10). Parametrlar soni R3 1-smoke'idagi qiymatlar bilan bir xil chiqdi.
- Hamma model bitta ayol diktorda o'qitilgan, 16 kHz baholash domenida (D-004).
- Sintez buyruqlari har card'ning oxirida (`recipes/*/synth.py`).
