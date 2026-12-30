# Model card: F5-TTS v1 Base fine-tune (M6), A va A+`·`

Faqat notijorat tadqiqot uchun (F5 og'irliklari CC-BY-NC-4.0 va FeruzaSpeech shartlari). Og'irliklar Zenodo'da e'lon qilingan (https://doi.org/10.5281/zenodo.25778239): litsenziya CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga.

## 1. Maqsad

H3-F5 (RQ3 ning F5 qismi): kirish satri A (`text_norm` belgilari) va A+`·` (so'z ichidagi bo'g'inlar orasida `·`, `Asyl`). Ikkala variant bir xil oldindan o'qitilgan og'irliklardan, bir xil batch tartibi (seed 666), `seed_everything(1)` va bir xil davomiyliklar bilan; faqat kirish matni farq qiladi (D-041 §3). *Manba: PLAN §1, D-006, D-041.*

## 2. Model

- Kod: `SWivid/F5-TTS` tag 1.2.0, commit `e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac` (MIT).
- Boshlang'ich og'irliklar: `SWivid/F5-TTS` @ `84e5a410…`, `F5TTS_v1_Base/model_1250000.safetensors` (sha256 `670900fd…`). Vokoder: `charactr/vocos-mel-24khz` @ `0feb3fdd…` (MIT), o'qitilmagan.
- Arxitektura: DiT dim 1024, depth 22, heads 16; 24 kHz, 100 mel, hop 256 (`recipes/m6_f5/README.md` §4).
- Parametrlar: CFM 337 096 804 (fp16) + Vocos 13 531 650 (fp32) = 350 628 454 (D-053 §8).
- Lug'at: oldindan o'qitilgan 2545 token, o'zgarmagan; `·` 1431-id'ni qayta ishlatadi, A modeli bu qatorni ko'rmaydi (D-F5-3). Defis saqlanadi, `;` o'z tokeni (D-F5-2).

## 3. O'qitish ma'lumoti

| Subset | Yozuvlar | Soat | `train_data_sha256` boshi |
|---|---|---|---|
| FeruzaSpeech full train (F5 formati) | 10 548 | 36.4183 | `c7e4b2678e32` |

*Manba: `registry.csv`.* Manifest Matcha full va VITS run'lari bilan bir xil; F5 eksportidagi id ro'yxati xeshi `32175499e58c` (`run.json`, `export_info.ids_sha256`; registry'ning birinchi versiyasida xato bilan shu qiymat yozilgan edi, D-055 §3). 24 kHz nusxa (`reports/02_data_card.md` §2). Bitta ayol diktor. Oldindan o'qitish Emilia ZH/EN (~95k soat) da bo'lgan (D-042 §3).

## 4. O'qitish

- AdamW, lr 1e-5, warmup 527 yangilanish, keyin chiziqli pasayish; gradient clip 1.0; bf16 autocast; batch 38 400 kadr (`recipes/m6_f5/README.md` §4, D-F5-7).
- Qadamlar: S_F5 = 50 000 (byudjet 15 A100-soat, prognoz 12.63, 150.15 epoxa). Snapshot har 5000 qadamda (10 ta nomzod), `model_last.pt` har 2000 da. Worker'lar 0 (D-F5-7).
- GPU-soat: A 12.7361, A+`·` 12.6722 (`registry.csv`, D-042 §1).
- Apparat: NVIDIA A100 80GB PCIe, torch 2.14.1+cu132; job 3850, 2026-12-02 10:04–23:29 UTC (D-042 §1).
- Tanlov va baholash online og'irliklar bilan, EMA bilan emas (D-F5-4; upstream'dan chetga chiqish).

## 5. Tanlangan checkpoint'lar

| Run | Qadam | sha256 boshi | val50 CER | Qaror |
|---|---|---|---|---|
| `m6_f5_A_s1` | 25 000 / 50 000 | `d7948ba8308d` | 0.0086 (52/6052) | val_loss: 25k va 30k da xatolar soni bir xil, val_loss 0.56544 < 0.56809 |
| `m6_f5_Asyl_s1` | 35 000 / 50 000 | `07684588af4e` | 0.0083 (50/6052) | cer |

*Manba: `registry.csv`, D-042 §1.* Variantlar turli qadamlarda baholandi; kechki checkpoint'lar orasidagi val50 farqlari 1–2 xato atrofida (D-042 §3).

## 6. Baholash (makro CER, 3 baholovchi, bitta run)

| Tizim | TTS-Eval 1000, % | TTS-Eval le30 (991), % | FeruzaSpeech test (200), % |
|---|---|---|---|
| `m6_f5_A` | 3.691 | 0.855 | 1.002 |
| `m6_f5_Asyl` | 3.635 | 0.796 | 0.968 |
| Qayta ishlangan asl yozuvlar | – | – | 1.046 |

*Manba: `results/f5/f5_stats.json` (`cer_a` / `cer_b`, `le30`, `feruza_test_macro_cer`), D-042 §2.* To'liq TTS-Eval qiymatlariga 9 ta `too_long` gap (CER 1.0) kiradi. Mutlaq qiymatlar va boshqa oilalar bilan solishtirish faqat 991 gaplik qismda (id ro'yxati `c70d637b…`).

**Oldindan belgilangan xulosa (H3-F5, a = A+`·`, b = A):** shu ikki run orasida ±0.5 f.p. (mutlaq) chegarasida ekvivalent, ustunlik yo'q (D-042 §2).
- TTS-Eval: Δ −0.057 f.p., 95% CI [−0.117, +0.005], p 0.075.
- FeruzaSpeech test: Δ −0.033 f.p., 95% CI [−0.167, +0.125], ekvivalent.
- WER va SylER faqat Δ va CI bilan beriladi; "A+`·` so'z tushunarliligini yaxshilaydi" deyilmaydi (D-042 §3).

## 7. Mo'ljallangan foydalanish

- H3-F5 natijasini qayta tekshirish va notijorat tadqiqot.
- Ishlab chiqarish, tijoriy xizmat, ovoz klonlash yoki biror shaxsga taqlid uchun emas.

## 8. Litsenziya

- **F5TTS_v1_Base og'irliklari:** CC-BY-NC-4.0, atribut SWivid/F5-TTS. Bizning tushunishimizcha, har bir fine-tune checkpoint va sintez qilingan wav ham notijorat (`recipes/m6_f5/README.md`; `common.DERIVED_LICENSE` `run.json`, checkpoint va `synth.json` ga yozadi).
- **FeruzaSpeech** (K2Speech ToU §1.1, `docs/licenses/feruzaspeech_terms_2026-11-24.md`): akademik tadqiqot va notijorat foydalanish; asl yozuvlar va transkriptlar tarqatilmaydi; tijoriy foydalanish, jumladan ovoz klonlash, alohida litsenziyani talab qiladi.
- **Kod:** F5-TTS MIT (`recipes/m6_f5/LICENSE.F5-TTS`); Vocos MIT.

## 9. Cheklovlar

- Har variantda bitta run: run'dan run'ga o'zgaruvchanlik o'lchanmagan (D-041 §3).
- Umumiy davomiylik (reference bilan) 30 s dan oshsa gap sintez qilinmaydi: TTS-Eval'da 9 ta gap (c09_long toifasi) (D-F5-5).
- Sintez FeruzaSpeech train'idan olingan bitta qat'iy reference klipga (5.695 s) tayanadi; davomiylik A satrlaridagi bayt qoidasi bilan qotirilgan (D-F5-5, D-F5-6).
- Online og'irliklar upstream EMA inference'idan chetga chiqish (D-F5-4).
- Boshqa oilalar bilan solishtirish nazoratsiz (D-042 §3).
- Tinglash testi yo'q; UTMOSv2 faqat yordamchi (D-054 §1). Inference tezligi toza A100 da o'lchangan (job 4316, D-055; `reports/06_results.md` §10): GPU RTF A 0.0840, A+`·` 0.0851 (CFM fp16, 32 NFE), peak VRAM 0.85 GiB; CPU RTF (fp32, 8 thread) 5.225 / 5.183, ya'ni CPU'da sintez audio davomiyligidan ko'p vaqt oladi.

## 10. Og'irliklar qayerda

Zenodo yozuvi (https://doi.org/10.5281/zenodo.25778239): `uztts_f5_A.zip` va `uztts_f5_Asyl.zip`. Arxivlar repo ildizida ochilganda fayllar shu papkalarga tushadi: `experiments/m6_f5_A_s1/checkpoints/` (25 000-qadam) va `experiments/m6_f5_Asyl_s1/checkpoints/` (35 000-qadam), fayl nomi `step=NNNNNNNN.pt`, har biri ~2.7 GB (D-042 §1, `recipes/m6_f5/README.md`). Har arxivda `data/processed/f5/vocab.txt` ham bor (sintez uni standart holda o'qiydi). Har bir checkpoint'ning sha256 qiymati `experiments/registry.csv` dagi `chosen_ckpt_sha256` ga teng. Litsenziya: CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga (faqat notijorat tadqiqot; noqonuniy taqlid, firibgarlik yoki aldov uchun ishlatish taqiqlangan).

Tadqiqotdagi kabi sintez uchun FeruzaSpeech diktorining train qismidan olingan reference klip va uning matni kerak (§9); ular relizda yo'q, chunki korpus yozuvlari va transkriptlari tarqatilmaydi. Klipning identifikatori va audio sha256 boshi `recipes/trackc/pins.py` da (`F5_REF_ID`, `F5_REF_SHA_PREFIX`). Korpusga ruxsati bor foydalanuvchi ularni korpusdan qayta tuzishi kerak: ma'lumot tayyorlangach, `recipes.m6_f5.run prepare` `data/processed/f5/reference.json` ni yozadi (`recipes/m6_f5/README.md`). `--durations` fayllari (`experiments/m6_f5_durations/`) ham relizda yo'q: ular shundan keyin `recipes.m6_f5.run durations` bilan qayta hisoblanadi. Vocos vokoderi (§2) ham arxivda yo'q: u upstream'dan `recipes.m6_f5.run download --only vocos_mel_24khz` bilan olinadi.

Tadqiqot davomida checkpoint'lar (tanlanganlari chmod 444) klasterda saqlangan.

## 11. Sintez

```bash
envs/f5/.venv/bin/python -m recipes.m6_f5.run synth \
  --ckpt experiments/m6_f5_A_s1/checkpoints/step=<TANLANGAN>.pt --weights online \
  --texts <jsonl: id, text_norm> --durations experiments/m6_f5_durations/<to'plam>.json \
  --out <papka> --sr 16000
```
Sozlamalar: 32 NFE, CFG 2.0, sway −1.0, Euler, speed 1.0, fp16, reference RMS 0.1, `max_total_s` 30, gap seed'i `sha256("1234:<id>")`, chunking yo'q; 24 kHz Vocos → soxr VHQ → 16 kHz (D-F5-9). Variant checkpoint'dan o'qiladi. Kod: `recipes/m6_f5/synth.py`.
