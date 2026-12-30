# Model card: MMS-VITS fine-tune (M5), FeruzaSpeech full

Faqat notijorat tadqiqot uchun (FeruzaSpeech shartlari va MMS CC-BY-NC-4.0). Og'irliklar Zenodo'da e'lon qilingan (https://doi.org/10.5281/zenodo.25778239): litsenziya CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga.

## 1. Maqsad

RQ2 (H2) juftligining "fine-tune" qismi. Jufti: `vits_m3_scratch.md`. Kod va konfiguratsiya M3 bilan bir xil (`config_hash` `b3ccd2f6…`); boshlang'ich og'irliklar, qadamlar soni (22 500 va 162 500) va nomzodlar soni (9 va 65) farq qiladi (D-044 §2, D-051 §9). *Manba: PLAN §1, D-044, `registry.csv`.*

## 2. Model

- Kod: `ylacombe/finetune-hf-vits` @ `6f3f51f4d667f5c3eef89484d151ffd39d2c2b89`, transformers 4.46.3 (`recipes/m3m5_vits/README.md`).
- Boshlang'ich og'irliklar: generator `facebook/mms-tts-uzb-script_cyrillic` @ `a78336f13aa2fccf66a214223917a3d3981ef5fa` (`model.safetensors` sha256 `ef0592f8…fcc7`) va asl MMS diskriminatori `facebook/mms-tts` @ `44cc7fb4…` (`D_100000.pth`, `b32f26d9…4b16`), konvertatsiya qilingan. Init sha256 `3b01dcb4…` (`registry.csv`).
- Parametrlar: yuklangan 36 285 936, inference modullari 28 285 915 (D-053 §8).
- Kirish: `mms_text(text_norm)` (lotin → kirill, defis va `, . ? ! : ;` bo'shliqqa, faqat `—` qoladi), 45 belgili MMS lug'ati. Chiqish 16 kHz.

## 3. O'qitish ma'lumoti

| Subset | Yozuvlar | Soat | `train_data_sha256` boshi |
|---|---|---|---|
| FeruzaSpeech full train | 10 548 | 36.4183 | `c7e4b2678e32` |

*Manba: `registry.csv`.* 16 kHz audio. Validatsiya `feruza_val`. MMS lug'ati `lat2cyr(text_norm)` ni to'liq qoplaydi, rad etilgan yozuv 0 (D-027).

## 4. O'qitish

- Giperparametrlar M3 bilan bir xil: lr 2e-4, AdamW (0.8, 0.99), eps 1e-9, weight decay 0.01, ExponentialLR 0.999875 / epoxa; fp16; mel / kl / disc 45 / 1 / 1; batch 64 (D-044 §2).
- Qadamlar: 22 500 (S_M5; byudjet 8 A100-soat, prognoz 6.45). Checkpoint har 2500 qadamda, 9 ta nomzod. Worker'lar 0.
- 22 500 qadamgacha LR jadvali M3 bilan 450 ta log nuqtasida aynan bir xil (D-051 §1).
- GPU-soat: 6.7772 (`registry.csv`). Vaqtning 51% i overlap step'lari bilan bir vaqtda o'tgan (D-051 §8).
- Apparat: NVIDIA A100 80GB PCIe, torch 2.14.1+cu132, git `6a9e1ab`; train2 job 3880 (D-051 §1).

## 5. Tanlangan checkpoint

| Qadam | sha256 boshi | val50 CER | Qaror | Nomzodlar |
|---|---|---|---|---|
| 22 500 / 22 500 (oxirgi) | `ca13d24f18c0` | 0.0329 (199/6052) | cer | 9 |

*Manba: `registry.csv`, D-051 §2.* Oxirgi ikki checkpoint'da val50 242 → 199, hali tushmoqda edi; byudjet cheklovchi bo'lgan bo'lishi mumkin (tekshirilmagan, D-051 §9). Tanlov qiymati natija sifatida berilmaydi.

## 6. Baholash (makro CER, 3 baholovchi, bitta run)

| Tizim | TTS-Eval (1000), % | FeruzaSpeech test (200), % |
|---|---|---|
| `m5_mms_ft` | 3.035 | 2.940 |
| `m3_vits_scratch` (jufti) | 2.919 | 2.513 |
| `m3_vits_scratch_eqsteps` | 7.916 | 6.655 |
| Qayta ishlangan asl yozuvlar | – | 1.046 |

*Manba: `results/train2/train2_stats.json` (`vits_macro_cer`), D-051 §3–4.*

**Oldindan belgilangan xulosa (H2, a = M5, b = M3):** PLAN byudjetlarida (M5 8, M3 55 A100-soat; haqiqiy devor vaqti 6.78 va 50.97) shu ikki run orasida TTS-Eval'da ±0.5 f.p. (mutlaq) chegarasida ekvivalent (D-051 §3, §9).
- TTS-Eval: Δ +0.116 f.p., 95% CI [−0.054, +0.286]. Makro Δ ning musbat ishorasini faqat CORE beradi.
- FeruzaSpeech test (ikkilamchi to'plam): shu ikki run orasida Δ musbat (M5 ning CER'i yuqoriroq), +0.427 f.p., 95% CI [+0.135, +0.726]. Ikki to'plam xulosasi bir xil emas.
- `h2_eqsteps` kontrasti (bir xil 9 nuqtali grid, tavsifiy, tanlangan qadamlar 20 000 va 22 500): TTS-Eval Δ −4.881 f.p. U PLAN byudjetli H2 savoliga javob bermaydi (D-051 §4).

## 7. Mo'ljallangan foydalanish

- RQ2 natijasini qayta tekshirish va notijorat tadqiqot.
- Ishlab chiqarish, tijoriy xizmat, ovoz klonlash yoki taqlid uchun emas.

## 8. Litsenziya

- **MMS og'irliklari:** CC-BY-NC-4.0. Bizning tushunishimizcha, M5 va undan sintez qilingan hamma narsa notijorat (`recipes/m3m5_vits/README.md`).
- **FeruzaSpeech** (K2Speech ToU §1.1, `docs/licenses/feruzaspeech_terms_2026-11-24.md`): akademik tadqiqot va notijorat foydalanish; asl yozuvlar va transkriptlar tarqatilmaydi; tijoriy foydalanish uchun K2Speech'ning alohida litsenziyasi kerak.
- **Kod:** finetune-hf-vits MIT; `modeling_vits_training.py` Apache-2.0.

## 9. Cheklovlar

- Bitta seed; xulosalar "shu ikki run orasida" (D-044 §2).
- "Fine-tune 7.5 baravar kam hisoblash bilan bir xil sifat beradi" yoki "MMS oldindan o'qitish foyda bermaydi" deb aytilmaydi (D-051 §9). MMS oldindan o'qitish hisobi GPU-soatga kirmaydi.
- Tanlov LARGE char bilan; CORE LARGE bilan bir xil arxitekturada (D-051 §9).
- Kirishda tinish belgilari yo'q, faqat `—` qoladi. Bitta diktor; 16 kHz domen.
- Tinglash testi yo'q; UTMOSv2 faqat yordamchi (D-054 §1). Inference tezligi toza A100 da o'lchangan (job 4316, D-055; `reports/06_results.md` §10): GPU RTF 0.0033, peak VRAM 0.43 GiB, CPU RTF (8 thread) 0.079.
- MMS zero-shot (`trackc_mms_zeroshot`) shu oilaning o'qitilmagan Track C tizimi; u bilan solishtirish nazoratsiz (D-046 §4).

## 10. Og'irliklar qayerda

Zenodo yozuvi (https://doi.org/10.5281/zenodo.25778239): `uztts_mms_vits_ft_m5.zip`. Arxiv repo ildizida ochilganda fayllar shu papkaga tushadi: `experiments/m5_mms_ft_s1/checkpoints/checkpoint-22500/`. Checkpoint faqat o'qitishni davom ettirish uchun kerak bo'lgan holatsiz (diskriminator, optimizer'lar) e'lon qilingan; `state.json` shunga mos, loyihaning `prune` qadami yozadigan ko'rinishda. `model.safetensors` ning sha256 qiymati `experiments/registry.csv` dagi `chosen_ckpt_sha256` ga teng. Litsenziya: CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga (faqat notijorat tadqiqot; noqonuniy taqlid, firibgarlik yoki aldov uchun ishlatish taqiqlangan).

## 11. Sintez

```bash
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth \
  --ckpt experiments/m5_mms_ft_s1/checkpoints/checkpoint-22500 \
  --texts <jsonl: id, text_norm> --out <papka>
```
Sozlamalar: noise_scale 0.667, noise_scale_duration 0.8, speaking_rate 1.0, batch 1, gap seed'i `sha256("1234:<id>")`, 16 kHz, `--oov error` (D-044 §2, 9-band). Kod: `recipes/m3m5_vits/synth.py`.
