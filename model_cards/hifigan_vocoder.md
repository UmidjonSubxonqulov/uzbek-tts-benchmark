# Model card: umumiy HiFi-GAN V1 vokoderi (`voc_hifigan_ft`)

Faqat notijorat tadqiqot uchun (FeruzaSpeech shartlari). Og'irliklar Zenodo'da e'lon qilingan (https://doi.org/10.5281/zenodo.25778239): litsenziya CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga.

## 1. Maqsad

Track A dagi Matcha modellarining hammasi uchun yagona vokoder (TOPSHIRIQ §8, §9.2.2). Shunda Matcha variantlari orasidagi farq faqat akustik modeldan keladi. Matcha'ning 33 ta baholangan tizimi (21 RQ3 + 12 `_init-usc`) shu vokoderning yakuniy checkpoint'i bilan sintez qilingan (D-039 §1, D-051 §1). VITS va F5 bu vokoderni ishlatmaydi.

## 2. Model

- Kod: `jik876/hifi-gan` @ `4769534d45265d52a904b850da5a622601885777` (MIT), `third_party/hifigan/`; o'qitish sikli `recipes/vocoder_hifigan/train.py` (upstream'dan moslashtirilgan).
- Boshlang'ich og'irliklar: UNIVERSAL_V1, generator `g_02500000` (sha256 `771eaf4876485a35e25577563d390c262e23c2421e4a8c929eacfde34a5b7a60`; Matcha-TTS checkpoint release'i, uchta HF nusxasi bilan bir xil) va diskriminatorlar `do_02500000` (`9418cde9…b5cd`; jik876'ning rasmiy Google Drive fayli) (D-020).
- Parametrlar: 13 926 017 (generator; denoiser 0) (D-053 §8).
- Mel: 22 050 Hz, 80 mel, n_fft 1024, hop 256, fmax 8000; mel funksiyasi Matcha'niki bilan bit-bit bir xil (D-019, D-025).

## 3. O'qitish ma'lumoti

| Subset | Yozuvlar | Soat | `train_data_sha256` boshi |
|---|---|---|---|
| FeruzaSpeech full train (wav22k, haqiqiy mel'lar) | 10 548 | `registry.csv` da bo'sh; train full 36.42 soat (`reports/02_data_card.md`) | `c7e4b2678e32` |

*Manba: `registry.csv`, `recipes/vocoder_hifigan/README.md`.* Validatsiya `feruza_val`. Audio 16 kHz masterdan 22.05 kHz ga soxr VHQ bilan o'tkazilgan (D-019).

## 4. O'qitish

- `config_v1.json`: batch 16, AdamW lr 2e-4, betas (0.8, 0.99), ExponentialLR 0.999 / epoxa, segment 8192, fp32, gradient clipping yo'q. Universal og'irliklar qat'iy yuklanadi, keyin qadam 0 va yangi optimizer (`recipes/vocoder_hifigan/README.md` §3).
- Qadamlar: 200 000 (byudjet 25 A100-soat, smoke prognozi 21 soat; D-025). Checkpoint har 5000 qadamda.
- DataLoader worker'lari: config_v1 da 4; D-029 da 2, D-030 dan keyin 0. Bu chetga chiqish, config hash'ga kirmaydi.
- Smoke: 5.2 it/s, VRAM cho'qqisi 38 GB, batch 16 (D-025); `smoke_voc_hifigan` 0.0369 GPU-soat (`registry.csv`).
- GPU-soat: 11.8958 (`registry.csv`; D-033 da 11.9). `registry.csv` dagi `gpu` ustuni bu run uchun bo'sh; train1 job'lari A100 80GB tugunida ishlagan (D-025, D-033).
- Tarix: train1 navbatining bitta qatori (D-025); job 3259 da 2026-11-28 14:00:11 UTC da tugadi (`gpu0: line 8 done (exit 0)`, D-031).

## 5. Ishlatilgan checkpoint

| Checkpoint | Qadam | sha256 |
|---|---|---|
| `g_00200000` (yakuniy) | 200 000 | `c0e975e65b5974f0a6d480d17c5e6b3c6904c3962c339a3509071303a613dd48` |

*Manba: D-039 §1, D-051 §1.* Vokoderning o'zi checkpoint tanlamaydi: Matcha tanlovi va baholashi yakuniy `g_00200000` bilan qilinadi (D-025).

## 6. Baholash

- Vokoderning alohida CER yoki MCD bahosi yo'q. Copy-synthesis (asl mel → vokoder) bajarilmadi: u MOS uchun etalon edi, MOS esa o'tkazilmadi (D-054 §3).
- Vokoder sifati faqat Matcha tizimlarining natijalari orqali, ular bilan birga ko'rinadi (`matcha.md` §5).

## 7. Mo'ljallangan foydalanish

- Benchmark Matcha checkpoint'larini qayta sintez qilish va notijorat tadqiqot.
- Tijoriy xizmat, ovoz klonlash yoki taqlid uchun emas.

## 8. Litsenziya

- **Kod:** HiFi-GAN MIT (`third_party/hifigan/PATCHES.md`). **UNIVERSAL_V1 og'irliklari:** `jik876/hifi-gan` repo'sining checkpoint'i (D-020); repo litsenziyasi MIT, upstream README'da og'irliklar uchun alohida litsenziya ko'rsatilmagan.
- **FeruzaSpeech** (K2Speech ToU §1.1, `docs/licenses/feruzaspeech_terms_2026-11-24.md`): fine-tune FeruzaSpeech'da qilingan, shuning uchun natija faqat akademik tadqiqot va notijorat foydalanish uchun; asl yozuvlar tarqatilmaydi; tijoriy foydalanish uchun K2Speech'ning alohida litsenziyasi kerak.

## 9. Cheklovlar

- Bitta diktorda fine-tune qilingan; boshqa ovozlar uchun tekshirilmagan.
- 8 kHz dan yuqori chastota yo'q (D-004); chiqish baholashdan oldin 16 kHz ga keltiriladi.
- Smoke VRAM qiymati o'qitish uchun. Inference'da vokoder Matcha qatorlarining vaqt oralig'i ichida o'lchangan, alohida RTF yo'q (toza A100, job 4316, D-055; `reports/06_results.md` §10).

## 10. Og'irliklar qayerda

Zenodo yozuvi (https://doi.org/10.5281/zenodo.25778239): `uztts_hifigan_vocoder.zip`; vokoder har bir Matcha arxivida (`uztts_matcha_*.zip`) ham bor. Arxiv repo ildizida ochilganda fayllar shu yerga tushadi: `experiments/voc_hifigan_ft/checkpoints/g_00200000` (generator, ~55 MB) va yonidagi `config.json`. `g_00200000` ning sha256 qiymati §5 dagi qiymatga teng (`experiments/registry.csv` da bu run uchun `chosen_ckpt_sha256` bo'sh). Litsenziya: CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga (faqat notijorat tadqiqot; noqonuniy taqlid, firibgarlik yoki aldov uchun ishlatish taqiqlangan).

## 11. Sintez

Vokoder Matcha sintezi ichida ishlatiladi (22.05 kHz → soxr VHQ → 16 kHz, denoiser 0.00025):

```bash
envs/matcha/.venv/bin/python -m recipes.m4_matcha.run synth \
  --ckpt experiments/<matcha_run>/checkpoints/step=NNNNNNNN.ckpt \
  --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000 \
  --texts <jsonl: id, text_norm> --out <papka> --sr 16000
```
Kod: `recipes/m4_matcha/synth.py`, `recipes/vocoder_hifigan/model_io.py`.
