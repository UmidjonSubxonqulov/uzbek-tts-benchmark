# Model card: Matcha-TTS (M4), A / B / C, FeruzaSpeech va USC

Faqat notijorat tadqiqot uchun. Og'irliklar Zenodo'da e'lon qilingan (https://doi.org/10.5281/zenodo.25778239): litsenziya CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga.

## 1. Maqsad

- **RQ3 (H3, H3a):** kirish tokenlarining ta'rifini solishtirish: A harflar, B fonemalar, C fonemalar + so'z ichidagi bo'g'in chegarasi `·`.
- **RQ4 (H4):** ma'lumot hajmi: full / 10h / 2h, B va C da.
- **RQ4b (H4b):** USC'da oldindan o'qitish, keyin FeruzaSpeech 2h / 10h da fine-tune (`_init-usc`), noldan o'qitilgan juftlari bilan.

Jami: 21 RQ3 run (A, B, C × 3 seed full; B, C × 3 seed 10h va 2h), 2 USC oldindan o'qitish run'i (B, C), 12 `_init-usc` fine-tune. *Manba: PLAN §1, D-025, D-045, `registry.csv`.*

## 2. Model

- Kod: `shivammehta25/Matcha-TTS` @ `289ef5157814b567400e26ed43b4d708d06a5cf6` (PyPI 0.0.7.2), rasmiy LJSpeech retsepti. Farqi: bizning tokenlar, bizning statistika, qadam byudjeti (`recipes/m4_matcha/README.md` §4).
- Parametrlar: A 18 177 505, B 18 177 697, C 18 177 889; HiFi-GAN bilan 32 103 522 / 32 103 714 / 32 103 906 (D-053 §8).
- Kirish: A 39, B 40, C 41 token (`frontend/tokenize.py`, D-017). Mel: 22 050 Hz, 80 mel, n_fft 1024, hop 256, fmax 8000 (D-019).
- Vokoder: umumiy HiFi-GAN `g_00200000` (`hifigan_vocoder.md`).

## 3. O'qitish ma'lumoti

| Subset | Yozuvlar | Soat | `train_data_sha256` boshi | Kimda |
|---|---|---|---|---|
| FeruzaSpeech full | 10 548 | 36.4183 | `c7e4b2678e32` | A, B, C full |
| FeruzaSpeech 10h (full ichida) | 2 892 | 10.0047 | `c12084a37623` | B, C 10h (noldan va `_init-usc`) |
| FeruzaSpeech 2h (10h ichida) | 577 | 2.0028 | `ab720486a984` | B, C 2h (noldan va `_init-usc`) |
| USC (filtrlangan, 865 spiker) | 89 070 | 82.846 | `bea9eaded12d` | `m4_matcha_{B,C}_usc_s1` |

*Manba: `registry.csv` (`train_items`, `train_hours`, `train_data_sha256`), `reports/02_data_card.md`.* Bitta ayol diktor (Toshkent). Audio 16 kHz masterdan 22.05 kHz ga soxr VHQ bilan o'tkazilgan (D-019). USC bitta "o'rtacha ovoz" sifatida (`n_spks 1`) o'qitildi (D-045 §1).

## 4. O'qitish

- Adam, lr 1e-4, scheduler yo'q, `16-mixed`, gradient clip 5.0, batch 32, 1 GPU (rasmiy retsept, `recipes/m4_matcha/README.md` §4). `data.num_workers=0` (D-030).
- Qadamlar: full 75 000, 10h 35 000, 2h 13 000 (D-025); USC 65 000 (D-045). Fine-tune'lar noldan run'lar bilan bir xil qadamda, yangi optimizer bilan (D-045 §1).
- Apparat: NVIDIA A100 80GB PCIe, torch 2.14.1+cu132, git `6a9e1ab` (`registry.csv`).
- GPU-soat: full 9.7717–13.1969; 10h 5.0767–6.4569; 2h 2.4031–3.5728; USC B 4.3497, C 4.5522 (`registry.csv`). Ba'zi run'lar GPU'ni bo'lishgan (D-033, D-051 §8).
- **Checkpoint tanlash** (PREREG §4): 50 ta val gapi, LARGE char ASR, eng past CER; CER bir xil chiqsa val loss, keyin kechroq qadam (D-025, D-036). USC run'larida tanlov yo'q: init = yakuniy 65 000-qadam.

## 5. Tanlangan checkpoint'lar va CER

Ustunlar: tanlangan qadam / max; sha256 boshi (`chosen_ckpt_sha256`); val50 CER (tanlov qiymati, optimistik minimum, natija emas, D-051 §2); qaror; GPU-soat; TTS-Eval va FeruzaSpeech test makro CER % (3 baholovchi, shu seed).

| Run | Qadam | sha256 | val50 | Qaror | GPU-soat | TTS-Eval % | Test % |
|---|---|---|---|---|---|---|---|
| `m4_matcha_A_full_s1` | 75000 / 75000 | `802aeaf17bca` | 0.0089 | cer | 10.1981 | 1.194 † | 1.195 † |
| `m4_matcha_A_full_s2` | 50000 / 75000 | `b22e57120c23` | 0.0096 | cer | 10.1058 | 1.359 † | 1.382 † |
| `m4_matcha_A_full_s3` | 70000 / 75000 | `2fa166033e44` | 0.0099 | cer | 10.2356 | 1.448 † | 1.267 † |
| `m4_matcha_B_full_s1` | 70000 / 75000 | `48928e3c8f21` | 0.0088 | cer | 9.935 | 1.191 † | 1.218 † |
| `m4_matcha_B_full_s2` | 75000 / 75000 | `ba9af5e4501c` | 0.0117 | cer | 9.7717 | 1.246 † | 1.204 † |
| `m4_matcha_B_full_s3` | 65000 / 75000 | `85b75fb67073` | 0.0097 | cer | 11.9933 | 1.230 † | 1.193 † |
| `m4_matcha_C_full_s1` | 75000 / 75000 | `55e3168e9809` | 0.0102 | cer | 11.0178 | 1.105 † | 1.140 † |
| `m4_matcha_C_full_s2` | 60000 / 75000 | `f1d828324328` | 0.0097 | cer | 11.0383 | 1.149 † | 1.157 † |
| `m4_matcha_C_full_s3` | 70000 / 75000 | `025bdac2c23e` | 0.0101 | cer | 13.1969 | 1.574 † | 1.368 † |
| `m4_matcha_B_10h_s1` | 32500 / 35000 | `93c9d89f1b1e` | 0.0124 | cer | 5.4642 | 1.399 | 1.265 |
| `m4_matcha_B_10h_s2` | 32500 / 35000 | `9d9d392b2293` | 0.0150 | cer | 5.9208 | 1.617 | 1.454 |
| `m4_matcha_B_10h_s3` | 30000 / 35000 | `1b8c90c55f70` | 0.0147 | val_loss | 5.9722 | 1.495 | 1.565 |
| `m4_matcha_C_10h_s1` | 30000 / 35000 | `9635a2522f55` | 0.0096 | cer | 6.3581 | 1.520 | 1.437 |
| `m4_matcha_C_10h_s2` | 35000 / 35000 | `b384ac1bbf03` | 0.0192 | cer | 6.4569 | 2.548 | 1.971 |
| `m4_matcha_C_10h_s3` | 35000 / 35000 | `edead932bf8e` | 0.0177 | cer | 6.3647 | 3.108 | 2.245 |
| `m4_matcha_B_2h_s1` | 13000 / 13000 | `066a4588217d` | 0.0454 | cer | 2.6492 | 4.176 | 3.417 |
| `m4_matcha_B_2h_s2` | 13000 / 13000 | `a9e24a0be76d` | 0.0449 | cer | 2.6656 | 4.588 | 3.742 |
| `m4_matcha_B_2h_s3` | 13000 / 13000 | `c3e71bebfbc0` | 0.0311 | cer | 2.5514 | 3.456 | 3.034 |
| `m4_matcha_C_2h_s1` | 12000 / 13000 | `818669043f99` | 0.0397 | cer | 2.9064 | 4.310 | 3.198 |
| `m4_matcha_C_2h_s2` | 13000 / 13000 | `988f7ca742b1` | 0.0722 | cer | 2.7975 | 10.053 | 6.912 |
| `m4_matcha_C_2h_s3` | 13000 / 13000 | `1c468ce57b6c` | 0.0620 | cer | 3.5728 | 8.703 | 6.154 |
| `m4_matcha_B_usc_s1` | 65000 (yakuniy) | `66f086aa7337` | – | – | 4.3497 | – | – |
| `m4_matcha_C_usc_s1` | 65000 (yakuniy) | `90b325eab84d` | – | – | 4.5522 | – | – |
| `m4_matcha_B_10h_s1_init-usc` | 35000 / 35000 | `21b4556207db` | 0.0106 | cer | 6.25 | 1.378 | 1.293 |
| `m4_matcha_B_10h_s2_init-usc` | 30000 / 35000 | `d2ca1895effe` | 0.0104 | cer | 5.7994 | 1.415 | 1.279 |
| `m4_matcha_B_10h_s3_init-usc` | 30000 / 35000 | `2ce14ea17af6` | 0.0096 | cer | 5.0767 | 1.422 | 1.312 |
| `m4_matcha_C_10h_s1_init-usc` | 7500 / 35000 | `c24366d45279` | 0.0119 | cer | 5.6758 | 1.918 | 1.539 |
| `m4_matcha_C_10h_s2_init-usc` | 22500 / 35000 | `7eca6ba5c257` | 0.0099 | cer | 5.5461 | 1.494 | 1.349 |
| `m4_matcha_C_10h_s3_init-usc` | 27500 / 35000 | `fe4869b6c545` | 0.0101 | val_loss | 6.0925 | 1.422 | 1.290 |
| `m4_matcha_B_2h_s1_init-usc` | 11000 / 13000 | `3cb5f469de96` | 0.0159 | cer | 2.45 | 1.986 | 1.759 |
| `m4_matcha_B_2h_s2_init-usc` | 13000 / 13000 | `9560f73fb650` | 0.0147 | cer | 2.8522 | 1.797 | 1.608 |
| `m4_matcha_B_2h_s3_init-usc` | 12000 / 13000 | `6f22750cda09` | 0.0178 | cer | 2.9106 | 2.000 | 1.740 |
| `m4_matcha_C_2h_s1_init-usc` | 11000 / 13000 | `340b9e2e80dc` | 0.0154 | cer | 2.4031 | 2.080 | 1.705 |
| `m4_matcha_C_2h_s2_init-usc` | 9000 / 13000 | `8f3c496dba34` | 0.0160 | cer | 2.5681 | 2.163 | 1.718 |
| `m4_matcha_C_2h_s3_init-usc` | 12000 / 13000 | `0edb56efb3da` | 0.0152 | cer | 2.6969 | 2.005 | 1.651 |

*Manba: `registry.csv`; seed bo'yicha CER: 2h / 10h uchun `results/train2/train2_stats.json` (`matcha_macro_cer_per_seed`). † full run'lar uchun bu kalit yo'q: qiymat `results/eval1a/eval1a_stats.json` (`corpus_cer`) dagi uch baholovchi CER'ining o'rtachasi. Bu `matcha_macro_cer_per_seed` bilan bir xil hisob (2h / 10h run'larida eval1a qiymatlaridan qayta hisoblanib, 3 xonagacha bir xil chiqdi); B_full uchun D-049 dagi seed qiymatlari bilan mos. USC sha256 = fine-tune'larning `init_sha256`.*

**Guruh bo'yicha makro CER, % (3 baholovchi × 3 seed):**

| Guruh | TTS-Eval (1000) | FeruzaSpeech test (200) |
|---|---|---|
| A full | 1.334 | 1.281 |
| B full | 1.222 | 1.205 |
| C full | 1.276 | 1.222 |
| B 10h / `_init-usc` | 1.504 / 1.405 | 1.428 / 1.295 |
| C 10h / `_init-usc` | 2.392 / 1.611 | 1.885 / 1.392 |
| B 2h / `_init-usc` | 4.073 / 1.927 | 3.398 / 1.702 |
| C 2h / `_init-usc` | 7.689 / 2.083 | 5.421 / 1.691 |
| Qayta ishlangan asl yozuvlar | – | 1.046 |

*Manba: `results/eval1a/eval1a_stats.json` (`cer_a` / `cer_b`), `results/train2/train2_stats.json` (`matcha_macro_cer`), D-040 §2, D-051 §5.*

**Oldindan belgilangan xulosalar** (aynan DECISIONS ifodasi):
- H3 (C_full − B_full): ekvivalent ±0.5 f.p. (mutlaq) chegarasida (D-040).
- H3a (B_full − A_full): ekvivalent, ustunlik yo'q (D-040).
- H4: qat'iy qadam byudjetlarida C − B 2h'da full'dagidan katta edi (D-040 §3).
- H4b: B_2h va C_2h "USC init CER'i past" (qat'iy qadam byudjetlarida, shu bitta USC oldindan o'qitish run'i bilan; baholovchilar USC audiosini ko'rgan); B_10h ekvivalent ±0.5 f.p. (mutlaq) chegarasida; C_10h aniqlanmagan (D-051 §5).

## 6. Mo'ljallangan foydalanish

- Benchmark natijalarini qayta tekshirish va o'zbek TTS bo'yicha notijorat tadqiqot.
- Ishlab chiqarish, tijoriy xizmat, ovoz klonlash yoki biror shaxsga taqlid qilish uchun emas.

## 7. Litsenziya va cheklovlar

- **FeruzaSpeech** (K2Speech ToU §1.1, `docs/licenses/feruzaspeech_terms_2026-11-24.md`): akademik tadqiqot va notijorat foydalanish. Bizning tushunishimizcha, og'irliklarni notijorat tadqiqot uchun e'lon qilish mumkin, lekin asl yozuvlar va transkriptlar tarqatilmaydi; tijoriy foydalanish uchun K2Speech'ning alohida yozma litsenziyasi kerak.
- **Kod:** Matcha-TTS MIT. **USC** (`_init-usc` va USC run'lari): CC BY 4.0, atribut talab qilinadi.
- Model diktorning ovozini qayta yaratadi: noqonuniy taqlid va aldov uchun ishlatish taqiqlangan (ToU §1.1).

## 8. Cheklovlar

- Bitta diktor, bitta uslub. 8 kHz dan yuqori chastota yo'q (D-004).
- 2h run'lari va C_10h s2/s3 qat'iy byudjetda yaqinlashmagan edi; 21 tanlovdan 10 tasida oxirgi checkpoint tanlandi (D-039 §1, §8).
- `_init-usc` tizimlarida baholovchilar USC audiosini ko'rgan (PREREG §7 cheklovi, D-051 §9).
- Frontend cheklovi: bosh harfli O'/G' dan keyin qo'shimchaga o'xshash dum kelsa so'z qisqartma deb o'qiladi (D-028).
- Tinglash testi (MOS, AB) o'tkazilmagan; UTMOSv2 faqat yordamchi metrika (D-054 §1). Inference tezligi toza A100 da o'lchangan (job 4316, D-055; `reports/06_results.md` §10): GPU RTF A 0.0118, B 0.0110, C 0.0114 (har variant guruhidagi run'lar mediani, HiFi-GAN bilan; guruhlar bo'yicha oralig'i 0.0105–0.0121), peak VRAM 0.45–0.50 GiB, CPU RTF (8 thread) 0.130–0.143.

## 9. Og'irliklar qayerda

Zenodo yozuvi (https://doi.org/10.5281/zenodo.25778239), 12 ta arxiv:

- full: `uztts_matcha_A_full.zip`, `uztts_matcha_B_full.zip`, `uztts_matcha_C_full.zip`;
- 10h va 2h, noldan: `uztts_matcha_B_10h.zip`, `uztts_matcha_C_10h.zip`, `uztts_matcha_B_2h.zip`, `uztts_matcha_C_2h.zip`;
- `_init-usc`: `uztts_matcha_B_10h_init-usc.zip`, `uztts_matcha_C_10h_init-usc.zip`, `uztts_matcha_B_2h_init-usc.zip`, `uztts_matcha_C_2h_init-usc.zip`;
- USC oldindan o'qitish (B va C): `uztts_matcha_usc_pretrain.zip`.

Har arxivda shu guruhdagi run'larning §5 jadvalidagi checkpoint'lari bor. Arxiv repo ildizida ochilganda fayllar `experiments/<run_id>/checkpoints/step=NNNNNNNN.ckpt` ga tushadi. Har bir Matcha arxivida vokoder ham bor: `experiments/voc_hifigan_ft/checkpoints/g_00200000` va yonidagi `config.json`. Har bir checkpoint'ning sha256 qiymati `experiments/registry.csv` dagi qiymatga teng: tanlangan checkpoint'lar uchun `chosen_ckpt_sha256`, USC checkpoint'lari uchun `_init-usc` qatorlaridagi `init_sha256`; vokoderniki `hifigan_vocoder.md` §5 da. Har bir Matcha checkpoint'i saqlangan giperparametrlari va checkpoint callback'ining holati ichida o'qitish mashinasidagi mutlaq fayl yo'llarini saqlaydi; fayllar tadqiqotda ishlatilgan fayllar bilan baytma-bayt bir xil holda e'lon qilingan (SHA-256 qiymatlari `experiments/registry.csv` da). Litsenziya: CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga (faqat notijorat tadqiqot; noqonuniy taqlid, firibgarlik yoki aldov uchun ishlatish taqiqlangan).

Tadqiqot davomida checkpoint'lar (tanlanganlari chmod 444) klasterda saqlangan (D-010).

## 10. Sintez

```bash
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run synth \
  --ckpt experiments/m4_matcha_B_full_s1/checkpoints/step=00070000.ckpt \
  --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000 \
  --texts <jsonl: id, text_norm> --out <papka> --sr 16000
```
Standart sozlamalar baholashdagidek: 10 ODE qadami, harorat 0.667, length scale 1.0, denoiser 0.00025, gap seed'i `sha256("1234:<id>")` (D-036). Kod: `recipes/m4_matcha/synth.py`.
