# Model card: VITS noldan (M3), FeruzaSpeech full

Faqat notijorat tadqiqot uchun. Og'irliklar Zenodo'da e'lon qilingan (https://doi.org/10.5281/zenodo.25778239): litsenziya CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga.

## 1. Maqsad

RQ2 (H2) juftligining "noldan" qismi. Jufti: `mms_vits_ft_m5.md`. Ikkala run bir xil kod va konfiguratsiyada o'qitildi (`config_hash` `b3ccd2f6…` ikkalasida bir xil); boshlang'ich og'irliklar, qadamlar soni (162 500 va 22 500) va nomzodlar soni (65 va 9) farq qiladi (D-044 §2, D-051 §9). *Manba: PLAN §1, D-044, `registry.csv`.*

## 2. Model

- Kod: `ylacombe/finetune-hf-vits` @ `6f3f51f4d667f5c3eef89484d151ffd39d2c2b89` (`third_party/finetune_hf_vits/`), transformers 4.46.3. O'qitish sikli upstream `run_vits_finetuning.py` dan moslashtirilgan (`recipes/m3m5_vits/README.md`).
- Arxitektura: MMS `uzb-script_cyrillic` konfiguratsiyasi, LayerDrop 0. Boshlang'ich og'irliklar tasodifiy, asl VITS init qoidasi (`vits`), seed 1, diskriminator ham noldan. Init sha256 `782f193d…`.
- Parametrlar: yuklangan 36 285 936, inference modullari 28 285 915 (D-053 §8).
- Kirish: `mms_text(text_norm)` (lotin → kirill, defis va `, . ? ! : ;` bo'shliqqa, faqat `—` qoladi), 45 belgili MMS lug'ati, id'lar orasida blank. Chiqish 16 kHz, resample yo'q.

## 3. O'qitish ma'lumoti

| Subset | Yozuvlar | Soat | `train_data_sha256` boshi |
|---|---|---|---|
| FeruzaSpeech full train | 10 548 | 36.4183 | `c7e4b2678e32` |

*Manba: `registry.csv`.* 16 kHz audio (D-004). Validatsiya `feruza_val` (211 yozuv). `prepare` 0 ta yozuvni rad etdi (D-027, D-044 §1). Bitta ayol diktor (`reports/02_data_card.md`).

## 4. O'qitish

- lr 2e-4, AdamW (0.8, 0.99), eps 1e-9, weight decay 0.01, ExponentialLR 0.999875 / epoxa; fp16, gradient clipping yo'q; mel / kl / disc 45 / 1 / 1; batch 64; filtrlar 0.9 < d < 20.5 s va < 1000 id (D-044 §2, 3-band).
- Qadamlar: 162 500 (S_M3; byudjet 55 A100-soat, prognoz 46.59). Checkpoint har 2500 qadamda, 65 ta nomzod. Train va val worker'lari 0 (D-044 §2).
- GPU-soat: 50.9725 (`registry.csv`). Vaqtning 21% i overlap step'lari bilan bir vaqtda o'tgan (D-051 §8).
- Apparat: NVIDIA A100 80GB PCIe, torch 2.14.1+cu132, git `6a9e1ab`; train2 job 3880, 2026-12-03 – 2026-12-05 (D-051 §1).
- O'qitish loglari: log qilingan qadamlarda chekli bo'lmagan loss yo'q; GradScaler 2 ta chekli bo'lmagan `grad_norm_g` ni o'tkazib yuborgan (D-051 §7).

## 5. Tanlangan checkpoint

| Tizim | Qadam | sha256 boshi | val50 CER | Qaror | Nomzodlar |
|---|---|---|---|---|---|
| `m3_vits_scratch` (asosiy) | 125 000 / 162 500 | `c23460bd624b` | 0.0334 (202/6052) | cer | 65 |
| `m3_vits_scratch_eqsteps` (teng qadamli M3, tavsifiy) | 20 000 | `52c0509d16fb` | 401/6052 | cer | 9 (2500 … 22 500) |

*Manba: `registry.csv` (`chosen_step`, `chosen_ckpt_sha256`, `chosen_val50_cer`, `equal_steps_*`), D-051 §2.* Tanlov qiymatlari optimistik minimum, natija sifatida berilmaydi. 42 500 qadamdan keyin val50 202–384 oralig'ida tebranadi (D-051 §2).

## 6. Baholash (makro CER, 3 baholovchi, bitta run)

| Tizim | TTS-Eval (1000), % | FeruzaSpeech test (200), % |
|---|---|---|
| `m3_vits_scratch` | 2.919 | 2.513 |
| `m3_vits_scratch_eqsteps` | 7.916 | 6.655 |
| `m5_mms_ft` (jufti) | 3.035 | 2.940 |
| Qayta ishlangan asl yozuvlar | – | 1.046 |

*Manba: `results/train2/train2_stats.json` (`vits_macro_cer`), D-051 §3–4.*

**Oldindan belgilangan xulosa (H2, a = M5, b = M3):** PLAN byudjetlarida (M5 8, M3 55 A100-soat; haqiqiy devor vaqti 6.78 va 50.97) shu ikki run orasida TTS-Eval'da ±0.5 f.p. (mutlaq) chegarasida ekvivalent (D-051 §3, §9).
- FeruzaSpeech test'da (ikkilamchi to'plam) shu ikki run orasida Δ musbat, ya'ni M5 ning CER'i yuqoriroq: +0.427 f.p., 95% CI [+0.135, +0.726]. Ikki to'plam xulosasi bir xil emas (D-051 §3).
- `h2_eqsteps` kontrasti (bir xil 9 nuqtali grid, tavsifiy, shu ikki run orasida, tanlangan qadamlar 20 000 va 22 500): TTS-Eval Δ −4.881 f.p., 95% CI [−5.171, −4.594]. U PLAN byudjetli H2 savoliga javob bermaydi (D-051 §4).

## 7. Mo'ljallangan foydalanish

- RQ2 natijasini qayta tekshirish va notijorat tadqiqot.
- Ishlab chiqarish, tijoriy xizmat, ovoz klonlash yoki taqlid uchun emas.

## 8. Litsenziya

- **FeruzaSpeech** (K2Speech ToU §1.1, `docs/licenses/feruzaspeech_terms_2026-11-24.md`): akademik tadqiqot va notijorat foydalanish; asl yozuvlar va transkriptlar tarqatilmaydi; tijoriy foydalanish uchun K2Speech'ning alohida litsenziyasi kerak.
- **Kod:** finetune-hf-vits MIT; `modeling_vits_training.py` Apache-2.0 (`third_party/finetune_hf_vits/PATCHES.md`).
- MMS og'irliklari ishlatilmagan. Model konfiguratsiyasi va tokenizer fayllari MMS repo'sidan olingan (`recipes/m3m5_vits/README.md`); MMS litsenziyasi CC-BY-NC-4.0.

## 9. Cheklovlar

- Bitta seed: run'dan run'ga o'zgaruvchanlik o'lchanmagan, xulosalar "shu ikki run orasida" (D-044 §2, 7-band).
- Tanlov asimmetriyasi: M3 65 nomzoddan, M5 9 nomzoddan tanlangan (D-051 §9).
- Kirishda tinish belgilari yo'q, faqat `—` pauza belgisi qoladi (D-044 §2, 6-band).
- Bitta diktor; 16 kHz domen (D-004).
- Tinglash testi yo'q; UTMOSv2 faqat yordamchi (D-054 §1). Inference tezligi toza A100 da o'lchangan (job 4316, D-055; `reports/06_results.md` §10): GPU RTF 0.0034, peak VRAM 0.40 GiB, CPU RTF (8 thread) 0.085; teng qadamli M3 ham 0.0034 / 0.42 GiB / 0.085.
- Boshqa oilalar bilan solishtirish nazoratsiz (D-051 §9).

## 10. Og'irliklar qayerda

Zenodo yozuvi (https://doi.org/10.5281/zenodo.25778239): `uztts_vits_m3_scratch.zip`. Arxiv repo ildizida ochilganda fayllar shu papkalarga tushadi: `experiments/m3_vits_scratch_s1/checkpoints/checkpoint-125000/` (asosiy) va `checkpoint-20000/` (teng qadamli); ikkalasi ham faqat inference og'irliklari (diskriminator va optimizer holatisiz). Har biridagi `model.safetensors` ning sha256 qiymati `experiments/registry.csv` dagi qiymatga teng: asosiy checkpoint uchun `chosen_ckpt_sha256`, teng qadamli uchun `equal_steps_ckpt_sha256`. Litsenziya: CC BY-NC 4.0, FeruzaSpeech foydalanish shartlari bilan birga (faqat notijorat tadqiqot; noqonuniy taqlid, firibgarlik yoki aldov uchun ishlatish taqiqlangan).

## 11. Sintez

```bash
envs/vits/.venv/bin/python -m recipes.m3m5_vits.run synth \
  --ckpt experiments/m3_vits_scratch_s1/checkpoints/checkpoint-125000 \
  --texts <jsonl: id, text_norm> --out <papka>
```
Sozlamalar qat'iy: noise_scale 0.667, noise_scale_duration 0.8, speaking_rate 1.0, batch 1, gap seed'i `sha256("1234:<id>")`, 16 kHz, `--oov error` (D-044 §2, 9-band). Kod: `recipes/m3m5_vits/synth.py`.
