# REPRODUCE: natijalarni toza mashinada qayta olish

Bu fayl benchmarkning barcha natijalarini (`results/*/*.json`) noldan qayta olish tartibini beradi (TOPSHIRIQ §11, 4-band). Hamma buyruqlar repodagi navbat fayllari (`queues/*/`), README'lar va `docs/DECISIONS.md` dan aynan olingan. Har bir qadam ortidagi sabab DECISIONS'dagi tegishli yozuvda (D-0NN) turibdi.

Umumiy qoidalar:
- Barcha buyruqlar repo ildizidan ishga tushiriladi. Og'ir ishlar (o'qitish, sintez, baholash) faqat Slurm job ichida, navbat qatori sifatida bajariladi. Login tugunida faqat yuklab olish, muhit o'rnatish va JSON bilan ishlash qilinadi (D-018).
- Navbat fayllarida mutlaq yo'l yo'q: buyruqlar repo ildiziga nisbatan yozilgan. Faqat `queues/prep` va `queues/prep_redo` qatorlarida `$ASR_ROOT` o'zgaruvchisi aynan shu ko'rinishda turadi. Uni job ichidagi shell o'z qiymatiga almashtiradi, shuning uchun `submit.sh` dan oldin `export ASR_ROOT=<papka>` qiling. Bu hujjatda `$ROOT` shu repo ildizini, `$ASR_ROOT` esa mualliflarning ASR kodi va modellari (CORE char, LARGE char) turgan papkani bildiradi; bu papka ochiq relizga kirmaydi. Python buyruqlari (`eval.download`, `prep.feruza`, `prep.usc`, `tools/tts_eval_check.py`) uning yo'lini `UZTTS_ASR_ROOT` muhit o'zgaruvchisidan yoki `--asr-src` / `--asr-root` / `--asr-manifests` argumentidan oladi.
- `tools/download_feruza.sh` va `tools/setup/setup_round{1,2,3}.sh` boshida `P=` qatori bor. U repo ildizini `UZTTS_ROOT` muhit o'zgaruvchisidan oladi; o'zgaruvchi berilmagan bo'lsa, skriptning o'z joylashuvidan aniqlaydi.
- `tools/cluster/` skriptlarini ishlatishdan oldin `UZTTS_USER` (Slurm foydalanuvchi nomi: `squeue -u` ga beriladigan qiymat) va `UZTTS_NODE` (GPU tugunining nomi) muhit o'zgaruvchilarini o'rnating. Skriptlardagi standart qiymatlar (`clusteruser`, `gpu-node`) faqat o'rinbosar; tafsiloti `tools/cluster/README.md` da.

## 1. Talablar

**Apparat va OT** (`reports/00_environment.md`):
- Klaster (Slurm, 2× A100): bitta tugun, 2 × NVIDIA A100 80GB PCIe, driver 590.48.01, CUDA 13.1, Intel Xeon Gold 6336Y (96 thread), 250 GB RAM (boshqa foydalanuvchilar bilan umumiy, qat'iy overcommit, §5), AlmaLinux 8.9.
- Job resurslari (`tools/cluster/job.sbatch`): `-p gpu --gres=gpu:2 --cpus-per-task=48 --mem=160G --no-requeue --signal=B:TERM@300`, eng ko'pi `--time 3-23:00:00`. Har bir job ikki lane'ga bo'linadi (`gpu0.txt`, `gpu1.txt`), har biriga bitta GPU.
- Noutbuk (faqat testlar va hujjatlar uchun): Windows 11, `.venv` (CPython 3.12, torch 2.14.1+cpu). Paketlar ro'yxati `docs/CONTRACTS.md` boshidagi muhit bandida. `.venv` ni yaratish buyrug'i repoda yozilmagan.

**GPU-soatlar** (`experiments/registry.csv`, `gpu_hours` ustuni, A100-soat). Ular faqat o'qitish run'larini qamraydi. Tanlash, baholash, PREREG 5.4 va Track C job'lari registry'da yo'q.

| Guruh | Run'lar | A100-soat |
|---|---|---|
| RQ3 Matcha (train1: A/B/C × full/10h/2h × seed 1–3; A faqat full) | 21 | 151.17 |
| Umumiy HiFi-GAN vokoder (`voc_hifigan_ft`) | 1 | 11.90 |
| RQ2 VITS: M3 noldan (50.97) + M5 MMS fine-tune (6.78) | 2 | 57.75 |
| RQ4b: USC oldindan o'qitish B, C | 2 | 8.90 |
| RQ4b: USC'dan fine-tune'lar (B/C × 2h/10h × seed 1–3) | 12 | 50.32 |
| RQ3-F5: A va A+`·` | 2 | 25.41 |
| Smoke va probalar | 17 | 1.89 |
| **Jami** | **57** | **307.33** |

**Python** (har bir muhit o'z venv'iga ega; torch hamma joyda 2.14.1+cu132, torchaudio 2.11.1+cu132):

| Muhit | Python | Vazifasi |
|---|---|---|
| `envs/data` | 3.12 | `prep/` (data pipeline) |
| `envs/matcha` | 3.11 | Matcha-TTS, HiFi-GAN, Matcha sintezi |
| `envs/vits` | 3.11 (uv-managed) | VITS / MMS (RQ2), Track C MMS zero-shot |
| `envs/f5` | 3.11 | F5-TTS v1 Base fine-tune |
| `envs/eval` | 3.12 | baholovchilar, `eval.select`, `eval.score`, tahlil skriptlari |
| `envs/metrics` | 3.12 (uv-managed) | PREREG 5.4 metrikalari (`eval.metrics54*`) |
| `envs/trackc/omnivoice` | 3.12 | Track C OmniVoice adapteri |

**Boshqa vositalar:** `uv` (klasterda 0.13.6), `gcc`/`g++` (MAS, pyworld, pysptk yig'ish uchun), `curl`, `git`. **ffmpeg kerak emas**: audio soundfile, soxr va torchaudio orqali o'qiladi va yoziladi.

**Disk:** jami ~150 GB (`docs/PLAN.md` §6). Taqsimot: FeruzaSpeech 6.8 GB, qayta ishlangan audio ~30 GB, modellar 30–40 GB, venv'lar ~25 GB, checkpoint'lar ~40 GB, sintez 5–10 GB. RUNBOOK §4.1 faqat train2 run'lari uchun ~165 GB ni baholagan, F5 checkpoint'lari 110 GB. Shuning uchun 200 GB dan ko'proq bo'sh joy bilan boshlang.

## 2. Kirish huquqlari, ma'lumotlar va og'irliklar

**FeruzaSpeech (gated).** HF `k2speech/FeruzaSpeech`, revision `9e37b385d9b11c7cfaa042ee16db389c2f74c82c` (PREREG §2).
- Ruxsatni dataset sahifasida so'rang. Qadamlar `docs/QUESTIONS.md` Q0 da. Litsenziya shartlari `docs/licenses/feruzaspeech_terms_2026-11-24.md` da: faqat notijorat tadqiqot uchun.
- Audio va transkriptlar hech qachon tarqatilmaydi. Matnli manifestlar git'ga kirmaydi, faqat `data/manifests/feruza_ids.txt`, statistikalar va checksum'lar kiradi (D-018).
- HF token `.env` faylida `HF_TOKEN=hf_...` ko'rinishida turadi. Klasterda faylga 600 huquq beriladi. `.env` hech qachon commit qilinmaydi va token ekranga chiqarilmaydi.
- Tokenni uni chiqarmasdan tekshirish (to'g'riligi, turi, gated ruxsat):
  ```bash
  python tools/check_hf.py .env
  ```
- Yuklash login tugunida bitta fon jarayoni sifatida bajariladi (D-018, D-020: 13 256 fayl, 6.8 GB):
  ```bash
  nohup bash tools/download_feruza.sh > logs/download_feruza.log 2>&1 &
  ```
  `prep` inventory bosqichi tugagach, fayllar `cd data/raw/feruzaspeech && sha256sum -c ../feruzaspeech.sha256` bilan tekshiriladi. `data/raw/feruzaspeech.sha256` repoda bor.

**USC va ASR modellari `$ASR_ROOT` papkasidan olinadi.** Bu repoda ularni yuklab oladigan buyruq yo'q.
- USC (CC BY 4.0) `prep.usc --asr-root $ASR_ROOT` orqali o'qiladi.
- Tanlash ASR'i `large_char_s1` `prep.feruza --steps copy_asr` bilan `models/asr/large_char_s1/` ga ko'chiriladi.
- CORE char baholovchisi `eval.download --what core_char` bilan `$ASR_ROOT/experiments/core_char_s1` dan ko'chiriladi.
- ASR papkasi faqat o'qiladi, unga hech narsa yozilmaydi.

**Og'irliklar** login tugunida skriptlar bilan yuklanadi. Har biri pin qilingan revision va sha256 ni tekshirib, `download.json` yozadi. Navbat job'lari `HF_HUB_OFFLINE=1` bilan ishlaydi, shuning uchun yuklab olish hech qachon navbat qatori bo'lmaydi:
```bash
# HiFi-GAN UNIVERSAL_V1 -> models/hifigan/universal_v1/ (g_02500000 sha256 771eaf48…7a60, do_02500000 9418cde9…b5cd; D-020).
# Asl yuklash tools/setup/setup_round1.sh da edi (u envs/data va envs/matcha ga torch ham o'rnatadi); recipe buyrug'i:
envs/matcha/.venv/bin/python -m recipes.vocoder_hifigan.run download
nohup env -u HF_HUB_OFFLINE envs/eval/.venv/bin/python -m eval.download --what gigaam navai core_char > logs/eval_download.log 2>&1 &   # baholovchilar, ~6.7 GB; core_char uchun UZTTS_ASR_ROOT kerak (mualliflarning ASR modellari, relizga kirmaydi)
nohup env -u HF_HUB_OFFLINE envs/vits/.venv/bin/python -m recipes.m3m5_vits.run download > logs/vits_download.log 2>&1 &             # MMS (uzb-script_cyrillic), ~706 MB
nohup env -u HF_HUB_OFFLINE envs/f5/.venv/bin/python -m recipes.m6_f5.run download > logs/f5_download.log 2>&1 &                      # F5-TTS v1 Base + Vocos, ~1.4 GB
nohup envs/metrics/.venv/bin/python -m eval.metrics54_download --what utmosv2 backbones ecapa > logs/metrics54_download.log 2>&1 &  # UTMOSv2, ECAPA, ~4.65 GB
nohup envs/eval/.venv/bin/python -m recipes.trackc.run download --model omnivoice > logs/trackc_download_omnivoice.log 2>&1 &       # OmniVoice (Track C)
```
Pinlar `eval/download.py`, `eval/metrics54_download.py`, `recipes/*/download.py` va `recipes/trackc/pins.py` da. Track C'dagi `f5uz` modeli (`--model f5uz`) D-046 §1 bo'yicha chiqarib tashlangan, natijalarga kirmaydi.

## 3. Muhitlar

Har bir skript login tugunida ishlaydi va idempotent. U venv yaratadi, avval torch cu132 ni, keyin `requirements.in` ni o'rnatadi, `check-env` ni ishga tushiradi, lock faylni yozadi va CPU testlarini o'tkazadi. Login tugunida bir vaqtda bitta jarayon ishlaydi (D-018). Bu ketma-ketlik `tools/setup/setup_round{1,2,3}.sh` da yozilgan.

| Muhit | Buyruq | Repodagi pin fayllari |
|---|---|---|
| `envs/data` | `prep/README.md` §1 dagi `uv venv -p 3.12 …` buyruqlari (`setup_env.sh` yo'q) | `requirements.in`, `requirements.lock` |
| `envs/matcha` | `bash recipes/m4_matcha/setup_env.sh` (Matcha `289ef51`, har bir fayl `recipes/m4_matcha/matcha_289ef51.sha256` bilan tekshiriladi) | `requirements.in`, `requirements.lock`, `check_env.json`, `mas_source.txt` |
| `envs/vits` | `bash envs/vits/setup_env.sh` | `requirements.in`, `requirements.lock`, `check_env.json`, `mas_source.txt` |
| `envs/f5` | `bash envs/f5/setup_env.sh` (F5 `e37d184` = 1.2.0, `recipes/m6_f5/f5tts_e37d184.sha256`) | `requirements.in`, `requirements.lock` (constraint), `requirements.freeze.txt`, `f5_source.json` |
| `envs/eval` | `bash envs/eval/setup_env.sh` (transformers 5.21.0) | `requirements.in`, `requirements.lock`, `check_env.json` |
| `envs/metrics` | `bash envs/metrics/setup_env.sh > logs/envs_metrics_setup.log 2>&1` (utmosv2 `cc2700db`, pyworld 0.3.5, pysptk 1.0.1) | `requirements.in`, `build-constraints.txt` |
| `envs/trackc/omnivoice` | `bash envs/trackc/omnivoice/setup_env.sh` (zaxira: `--transformers 5.3.0`) | `requirements.in`, `omnivoice.hashes.txt` |

`envs/metrics` va `envs/trackc/omnivoice` ning `requirements.lock` fayli `setup_env.sh` tomonidan klasterda yoziladi. Noutbukdagi nusxada u yo'q, shuning uchun bu ikki muhit `requirements.in` va hash fayllari bo'yicha qayta quriladi.

## 4. Tartib (pipeline)

Job'lar faqat shunday yuboriladi: `bash tools/cluster/submit.sh <tag> <queue_dir> --time <D-HH:MM:SS>`. Holat `bash tools/cluster/status.sh <tag>` bilan ko'riladi. Bajarilgan qatorlar done-marker orqali o'tkazib yuboriladi. Shuning uchun to'xtagan job xuddi shu buyruq bilan qayta yuborilsa, davom etadi (§5). Quyidagi tartib haqiqiy job'lar tartibi.

### 4.1 Data: FeruzaSpeech va USC (`queues/prep`, keyin `queues/prep_redo`)
```bash
bash tools/cluster/submit.sh prep queues/prep --time 0-06:00:00            # D-021, job 3227
bash tools/cluster/submit.sh prepredo queues/prep_redo --time 0-02:00:00   # D-022: --cut-at quietest --max-clip 0.01
```
- `queues/prep/gpu0.txt` FeruzaSpeech bosqichlarini bajaradi: `copy_asr`, keyin `inventory,text,audio`, `align,asr` va `filter,split,resample`.
- `gpu1.txt` USC bosqichlarini bajaradi: `copy,audio`, `asr` va `filter,resample`. Qatorlardagi `--asr-src` va `--asr-root` `$ASR_ROOT` ni ishlatadi: job yuborishdan oldin uni shell'da `export` qiling.
- Natijalar: `data/manifests/feruza_*.jsonl` (git'da emas), `feruza_ids.txt`, `feruza_stats.json`, `usc_stats.json`. Manifestlarning sha256 qiymatlari `data/manifests/freeze_train1.json` da muzlatilgan (D-025).
- Split seed'i 20261126: test 200 ta (rasmiy test'dan), val `round(0.02 n_train)` ta (rasmiy dev'dan), ichma-ich to'plamlar `train_2h ⊂ train_10h ⊂ train` (`prep/README.md` §3, PREREG §2).

### 4.2 Frontend va TTS-Eval
- Frontend testlari noutbukda:
  ```bash
  .venv/Scripts/python.exe -m pytest tests -q
  python -m doctest frontend/bogin_ajratish.py
  ```
  Frontend'ning o'z testlari: `tests/test_bogin.py`, `test_syllables.py`, `test_normalize.py`, `test_g2p.py`, `test_tokenize.py`. FeruzaSpeech korpusi bo'yicha tekshiruv: `.venv/Scripts/python.exe tools/frontend_corpus_check.py --data <train/dev/test.tsv papkasi> --out <papka>`.
- TTS-Eval qoralamasi `tools/tts_eval_check.py` bilan yig'ilgan va tekshirilgan. Uning buyrug'i: `.venv/Scripts/python.exe tools/tts_eval_check.py --feruza <tsv papkasi> [--drafts data/tts_eval/drafts | --input-jsonl data/tts_eval/tts_eval_v1_draft.jsonl] [--out data/tts_eval] [--asr-manifests <papka>]`.
- Muzlatish qo'lda bajarilgan, uning buyrug'i yozilmagan. Qoralama bayt-bayt `data/tts_eval/tts_eval_v1.jsonl` ga ko'chirilgan va klasterda `chmod 444` qilingan (D-037). Fayl sha256 `0ea34e15…72ca`, 1000 gap, 11 toifa.

### 4.3 Matcha smoke'lari, step byudjetlari va train1
```bash
bash tools/cluster/submit.sh m4smoke queues/m4_smoke --time 02:00:00          # yiqildi (D-023, xotira); tarix uchun saqlangan
bash tools/cluster/submit.sh m4smoke2 queues/m4_smoke2 --time 0-02:30:00      # Matcha A/B/C + HiFi-GAN smoke, USC eksporti
bash tools/cluster/submit.sh m4probe queues/m4_threadprobe --time 0-01:00:00  # D-024: OpenMP thread'lari
bash tools/cluster/submit.sh train1 queues/train1 --time 3-23:00:00           # D-025, D-029, D-030; tugaguncha bir necha marta qayta yuborilgan
```
- Byudjet buyrug'i `envs/matcha/.venv/bin/python -m recipes.m4_matcha.run budget --smoke <smoke.json …> --hours <h> --ckpt-every <n>` (RUNBOOK §4.1). U smoke tezligidan `max_steps` ni hisoblaydi.
- Natijani bir xil qilish uchun byudjetni qayta hisoblamang: navbatlardagi qadam sonlarini o'zgartirmasdan ishlating. Qiymatlar: full 75 000 (ckpt 5000), 10h 35 000 (2500), 2h 13 000 (1000), vokoder 200 000 (`g_00200000`).
- Barcha train1 qatorlari `tools/cluster/retry.sh 6 900` bilan o'ralgan va `--override data.num_workers=0` bilan ishlaydi. Ikkinchi lane `sleep 901` bilan boshlanadi.

### 4.4 Checkpoint tanlash (PREREG 4), smoke'lar va F5 davomiyliklari
```bash
UZTTS_FOREIGN_GPU_OK_MIB=8192 bash tools/cluster/submit.sh stage4a queues/stage4a --time 0-03:00:00   # job 3838: 21 Matcha tanlovi + baholovchilar smoke'i
bash tools/cluster/submit.sh f5smoke queues/f5smoke --time 0-03:00:00                                # job 3849 (qat'iy tekshiruv)
```
- Har bir run uchun ikki qator bor: `eval.select synth --run <run> --vocoder experiments/voc_hifigan_ft/checkpoints/g_00200000` (envs/matcha) va `eval.select score --device cuda --run <run>` (envs/eval). Natija `experiments/<run>/selection.json` ga yoziladi.
- `envs/eval/.venv/bin/python -m eval.select pick --run <run>` tanlovni GPU'siz qayta hisoblaydi. Tanlov qoidasi D-036 da.
- F5 davomiyliklari login tugunida, `envs/f5` bilan hisoblanadi (RUNBOOK §2.2 va §6.1). §6.1 dagi `TTS_EVAL` o'rniga muzlatilgan fayl qo'yiladi (D-037):
  ```bash
  mkdir -p experiments/m6_f5_durations
  envs/f5/.venv/bin/python -m recipes.m6_f5.run durations --texts data/manifests/feruza_val.jsonl --ids data/manifests/selection_val50_ids.txt --out experiments/m6_f5_durations/val50.json
  envs/f5/.venv/bin/python -m recipes.m6_f5.run durations --texts data/manifests/feruza_test.jsonl --out experiments/m6_f5_durations/feruza_test.json
  envs/f5/.venv/bin/python -m recipes.m6_f5.run durations --texts data/tts_eval/tts_eval_v1.jsonl --out experiments/m6_f5_durations/tts_eval.json
  ```
  Fayllarning sha256 qiymatlari D-041 (D-F5-5) da: `2ae67a65…`, `58ef56f6…`, `107b2393…`.

### 4.5 RQ3 baholash: eval1a (Matcha) va F5
```bash
UZTTS_FOREIGN_GPU_OK_MIB=8192 bash tools/cluster/submit.sh eval1a queues/eval1a --time 0-10:00:00   # job 3848: 21 Matcha + ground truth
bash tools/cluster/submit.sh f5train queues/f5train --time 1-06:00:00                               # qat'iy tekshiruv (o'qitish)
```
- Har bir tizimga 4 ta qator to'g'ri keladi: sintez va `eval.score` TTS-Eval'da, keyin xuddi shu ikkalasi FeruzaSpeech test'da. Tanlangan checkpoint `--ckpt "$(… -m eval.select chosen --run experiments/<run>)"` bilan olinadi. Natija `experiments/<run>/eval/{tts_eval,feruza_test}_scores/` ga yoziladi.
- Real yozuvlar ham baholanadi: `eval.score … --wavs data/processed/feruza/wav16k … --system ground_truth`.
- `queues/f5train` har bir variant uchun bitta lane'da quyidagilarni bajaradi: `train` (S_F5 = 50 000, `--last-every 2000`, `--workers 0`), `valloss --weights online`, val50 sintezi, `eval.select score`, keyin baholash sintezi va scoring (D-041).

### 4.6 train2: RQ2 (VITS) va RQ4b (Matcha USC)
```bash
bash tools/cluster/submit.sh stage4smoke queues/stage4_smoke --time 0-04:00:00   # job 3877: VITS smoke'lari, USC eksport tekshiruvi
bash tools/cluster/submit.sh uscprobe queues/uscprobe --time 0-01:00:00          # job 3879: USC tezligi -> S_USC (D-045)
bash tools/cluster/submit.sh train2 queues/train2 --time 3-23:00:00              # job 3880 (qat'iy tekshiruv)
```
- `gpu0` lane'i M3 (`--init scratch`, 162 500 qadam) va M5 (`--init mms`, 22 500 qadam) ni o'qitadi, ikkalasi ham `--ckpt-every 2500 --workers 0 --val-workers 0` bilan. Keyin selection sintezi, `eval.select score` va baholash sintezi bilan scoring keladi (D-044).
- `gpu1` lane'i USC B va C ni o'qitadi (65 000 qadam, H_USC = 6 A100-soat). Har biridan keyin uning 6 ta fine-tune'i keladi: `--init …/checkpoints/step=00065000.ckpt`, D-025 byudjetlari bilan. Keyin tanlash va baholash (D-045).
- Teng qadamlar tanlovi train2 dan keyin login tugunida, GPU'siz bajarilgan (D-044 §2, 2-band):
  ```bash
  envs/eval/.venv/bin/python -m eval.select pick --run experiments/m3_vits_scratch_s1 --ckpts 2500 5000 7500 10000 12500 15000 17500 20000 22500 --out experiments/m3_vits_scratch_s1/selection_equal_steps.json
  ```

### 4.7 PREREG 5.4 metrikalari va Track C (train2 ichida overlap qadamlari)
Bu navbatlar train2 job'i (3880) ichida GPU 1 da `srun --overlap` qadamlari sifatida ishlagan (D-032, D-046, D-047). Yangi job ochilmagan. Ishga tushirish buyruqlari navbat fayllarining sarlavhalaridan olingan. `3880` o'rniga o'zingizning RUNNING train2 job id'ingizni qo'ying:
```bash
UZTTS_OVL_CPUS=16 nohup setsid bash tools/cluster/overlap_queue.sh 3880 train2 metrics54a_ovl queues/metrics54a_ovl/ovl.txt 1 >/dev/null 2>&1 &
nohup setsid bash tools/cluster/overlap_queue.sh 3880 train2 trackc1_ovl queues/trackc1_ovl/ovl.txt 1 >/dev/null 2>&1 &
UZTTS_OVL_CPUS=16 nohup setsid bash tools/cluster/overlap_queue.sh 3880 train2 trackc54_ovl queues/trackc54_ovl/ovl.txt 1 >/dev/null 2>&1 &
```
- **Smoke.** `queues/metrics54_smoke_ovl/ovl.txt` bitta qatordan iborat: `eval.metrics54 smoke --device cuda --n 8 --workers 4`. U qadam 3880.0 bo'lib ishlagan (D-047). Uni ishga tushirgan buyruq faylda yozilmagan, lekin u yuqoridagi `overlap_queue.sh` shakliga mos.
- **metrics54a_ovl** (48 qator, D-046 va D-048). Avval `eval.metrics54 rate-ref --manifest data/manifests/feruza_train.jsonl --out experiments/metrics54/speaking_rate_feruza_train.json` keladi. Keyin ground truth, 21 Matcha va 2 F5 tizimi har bir to'plamda `eval.metrics54 run --device cuda --workers 8 …` bilan o'lchanadi.
- **trackc1_ovl** (31 qator, D-046 va D-049) ikki tizimni sintez qiladi:
  - MMS zero-shot: `recipes.m3m5_vits.run synth --ckpt models/mms_tts_uzb_cyrillic/hf`;
  - OmniVoice P0 va P1: `recipes.trackc.run smoke` va `recipes.trackc.run synth --system …`.

  Keyin `eval.score` keladi, ikki shaklda: `--lufs -23` (asosiy, `<set>_scores_lufs23`) va xom (`<set>_scores`). `queues/trackc1` shu qatorlarning job shakli. U `recipes.trackc.run plan-queue` bilan yaratilgan (`recipes/trackc/README.md` §8–9), lekin alohida job sifatida yuborilmagan.
- **trackc54_ovl** (23 qator, D-049 §5 va D-050): Track C tizimlarining 5.4 metrikalari. Keyin −23 LUFS sezgirlik tahlili: `--scores … --lufs -23` bilan `<set>_metrics54_lufs23` papkalariga yoziladi.

Overlap'dan foydalanish shart emas, u faqat vaqtni tejaydi. Lekin bu uch navbat faqat `ovl.txt` shaklida bor va `overlap_queue.sh` ishlab turgan job'imizni talab qiladi.

### 4.8 eval2: teng qadamli M3 va train2 tizimlarining 5.4 metrikalari
```bash
bash tools/cluster/submit.sh eval2 queues/eval2 --time 0-08:00:00   # job 3995 (D-051, D-052)
```
- `gpu0` lane'i teng qadamli M3 ni sintez qiladi va baholaydi: `--selection experiments/m3_vits_scratch_s1/selection_equal_steps.json` orqali `experiments/m3_vits_scratch_s1/eval_eqsteps/`. Keyin M3, M5 va RQ4b fine-tune'larining 5.4 metrikalari keladi.
- `gpu1` lane'i qolgan fine-tune'larning 5.4 metrikalarini o'lchaydi.

### 4.9 Tahlil skriptlari va natija fayllari
Hammasi klasterning login tugunida, GPU'siz, repo ildizidan ishga tushiriladi. Ular `experiments/` dagi score va metrics papkalarini o'qiydi, bu papkalar esa faqat klasterda bor. Buyruqlar skriptlarning docstring'idan olingan. Ularni shu tartibda ishga tushiring: keyingi skriptlar oldingilarining natijasini o'zgarmaganini tekshiradi.

| # | Buyruq | Natija | Qaror |
|---|---|---|---|
| 1 | `envs/eval/.venv/bin/python -I experiments/analysis/analysis_eval1a.py` (skript `tools/analysis/analysis_eval1a.py`) | `experiments/analysis/eval1a_stats.json` → `results/eval1a/eval1a_stats.json` | D-040 |
| 2 | `OMP_NUM_THREADS=4 nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/analysis_f5.py` | `experiments/analysis/f5_stats.json` → `results/f5/f5_stats.json` | D-042 |
| 3 | `OMP_NUM_THREADS=4 nice -n 10 envs/metrics/.venv/bin/python -m eval.metrics54_table --out results/metrics54/metrics54_table.json --per-category` | `results/metrics54/metrics54_table.json` | D-048 |
| 4 | `nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/postcheck_trackc.py --write results/trackc/postcheck.json` | `results/trackc/postcheck.json` (410/410) | D-049 |
| 5 | `OMP_NUM_THREADS=4 nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/analysis_trackc.py` | `results/trackc/trackc_stats.json` | D-049 |
| 6 | `OMP_NUM_THREADS=4 nice -n 10 envs/metrics/.venv/bin/python -I tools/analysis/metrics54_trackc.py` | `results/trackc/metrics54_trackc.json` | D-050 |
| 7 | `OMP_NUM_THREADS=4 nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/postcheck_train2.py --write results/train2/postcheck.json --eqsteps` | `results/train2/postcheck.json` (940/940) | D-051 |
| 8 | `OMP_NUM_THREADS=4 nice -n 10 envs/eval/.venv/bin/python -I tools/analysis/analysis_train2.py` | `results/train2/train2_stats.json` | D-051 |
| 9 | `OMP_NUM_THREADS=4 nice -n 10 envs/metrics/.venv/bin/python -I tools/analysis/metrics54_train2.py` | `results/train2/metrics54_train2.json` | D-052 |
| 10 | `nice -n 10 envs/eval/.venv/bin/python tools/analysis/category_cer.py --out results/categories/category_cer.json` | `results/categories/category_cer.json` | D-054 §2, D-055 |
| 11 | `envs/eval/.venv/bin/python tools/analysis/mk_registry.py > experiments/registry.csv` | `experiments/registry.csv` (57 qator) | D-055 |
| 12 | `python tools/make_samples_page.py` (faqat standart kutubxona; audio `samples/audio/` da bo'lishi kerak) | `samples/index.html` | D-055 |

- 1 va 2 skriptlar natijani `experiments/analysis/` ga yozadi. Ularni `results/` ga ko'chirish buyrug'i yozilmagan, ko'chirish qo'lda bajarilgan.
- 3-qatordagi parametrlar (`--per-category`, B = 10 000) D-048 dan olingan.
- 6 va 9 skriptlar `results/metrics54/` ga yozishni rad etadi. Ular xom anchor qiymatlarini D-048 jadvali bilan, makro CER ni esa `trackc_stats.json` va `train2_stats.json` bilan 1e-12 aniqlikda solishtiradi.

Repodagi natija fayllarining sha256 qiymatlari (2026-12-16 da hisoblangan). Tekshirish: quyidagi blokni faylga saqlang va `sha256sum -c` bilan ishga tushiring.
```text
beea0b421455a70a57ef3c1b96599e0215e889f66c9f6a8ffa797963a8a8965c  results/eval1a/eval1a_stats.json
f6ea49e6f6eb339b8edc6cd2a1738c71e2185105aea227bc0e06085ef3254cc0  results/f5/f5_stats.json
4e949098a8f096bd151543ac5c58e223de2c9dbe43fb9b11d1cda0eff2c73808  results/metrics54/metrics54_table.json
608deffe74f69f072bf42abcab69ed6275929fecf350e8f7587cd3d0ac39aaba  results/trackc/postcheck.json
5c194d5934e9cd6b19e4d59b869f935e7f53ca0c1d4af123fa3646719613f1b5  results/trackc/trackc_stats.json
05c0d8a5971309fe69f882f876bf811bb93e664b161c0534d524a99001a366ab  results/trackc/metrics54_trackc.json
4799511ce199ce24c642377089e8332a65b04c05709d831697bcfd11f4f280d1  results/train2/postcheck.json
b5c2958aed04ee01b487a403e29eadaff91e6247692d4b79d5f76913c942698f  results/train2/train2_stats.json
3ee6d84efcf9cb11e8aefc784683773aa99915c4bbfd609b6e0330b95552f2c8  results/train2/metrics54_train2.json
920a9716715720a967ec5a168ef9d7b7336bf83348bbe15321c58d9329067cce  results/categories/category_cer.json
```
Bu qiymatlar DECISIONS'dagi yozuvlar bilan bir xil (D-040, D-042, D-048…D-052). Tahlil skriptlarining o'z sha256 qiymatlari ham o'sha yozuvlarda.

## 5. Klaster qoidalari (`tools/cluster/README.md`, PLAN §2)

**Job'lar:**
- **Bir vaqtda bizning bitta job'imiz ishlaydi va u hech qachon PENDING bo'lmaydi.** `uztts` job'lari va shu Slurm foydalanuvchisining boshqa nomdagi job'lari birga hisoblanadi. Job faqat `submit.sh` orqali yuboriladi. U avval `check_free.sh` ni ishga tushiradi va 120 s ichida RUNNING bo'lmagan job'ni bekor qiladi. `sbatch tools/cluster/job.sbatch` ni to'g'ridan-to'g'ri chaqirmang.
- `--dependency`, zanjirlar, watchdog va avtomatik qayta yuborish ishlatilmaydi. Keyingi job oldingisi tugagandan keyin qo'lda yuboriladi.
- **Yumshatilgan GPU tekshiruvi** (`UZTTS_FOREIGN_GPU_OK_MIB=N`, D-038) faqat natijasi tezlikka bog'liq bo'lmagan job'lar uchun: tanlash va baholash. Smoke va o'qitish job'lari doim qat'iy tekshiruv bilan yuboriladi, chunki ularning tezligi byudjetni belgilaydi.

**Qayta urinish va overlap:**
- `tools/cluster/retry.sh <urinishlar> <kutish_s> <buyruq>` muvaffaqiyatsiz qatorni oxirgi checkpoint'dan qayta ishga tushiradi (D-029, D-030). U TERM yoki 143 kodidan keyin qayta urinmaydi.
- `step_line.sh` va `overlap_queue.sh` (D-032) bo'sh GPU'da qatorlarni ishlab turgan job'ning `srun --overlap` qadami sifatida bajaradi. Bunda yangi job ochilmaydi va PENDING holat yuzaga kelmaydi.

**Login tuguni.** Bir vaqtda bitta jarayon ishlaydi va u log yozadi (D-018). Yuklab olishlar faqat shu yerda bajariladi.

**Xotira (D-023, D-024, D-029, D-030).** Tugunda qat'iy overcommit (`vm.overcommit_memory=2`) yoqilgan va CommitLimit boshqa foydalanuvchilar bilan bo'lishiladi.
- Chegara: bir lane'ga ≤ 25 GB, ikki lane'ga birga ≤ 50 GB.
- `job.sbatch` BLAS va OpenMP thread'larini 4 ga cheklaydi (`UZTTS_THREADS`).
- O'qitish DataLoader ishchilarisiz ishlaydi (`num_workers=0`). Ikkinchi lane `sleep 901` bilan kechiktiriladi, shunda ikki lane checkpoint'ni bir vaqtda yozmaydi.
- Har bir yuborishdan oldin va job'ning birinchi soatida tekshiring: `grep -E 'CommitLimit|Committed_AS' /proc/meminfo`.

**Navbat fayllari:**
- Fayllar faqat oxiriga qo'shib boriladi. Done-marker qatorning raqami va matnining sha256 qiymatiga bog'langan.
- Fayllar BOM'siz UTF-8 bo'lishi kerak.
- Muvaffaqiyatsiz qator faqat o'z lane'ini to'xtatadi. Navbat qayta yuborilganda u yana ishga tushadi.

## 6. Determinizm va tekshiruvlar

**Muzlatilgan xeshlar** (hammasi 2026-12-16 da tekshirildi va mos keldi):
```text
51ec03e9f65ca4277d858944a70bf7094ec637762491291b1e6318b162b1f078  frontend/bogin_ajratish.py
87c1fae8abf1a8e4c4e1438e4e73fe9d5bd0efc1a46e8fdbd4b03038eac7c908  docs/PREREG.md
0ea34e15087aad78a4e3ff8f6fffe92307f1809960dc773584ef250dbff772ca  data/tts_eval/tts_eval_v1.jsonl
```
- `frontend/bogin_ajratish.py` hech qachon o'zgartirilmaydi.
- PREREG v1.0 D-025 da muzlatilgan.
- Manifestlarning sha256 qiymatlari `data/manifests/freeze_train1.json` da. Har bir run'ning `train_data_sha256` va `config_hash` qiymatlari `experiments/registry.csv` da. `registry.csv` ni `tools/analysis/mk_registry.py` yozadi (4.9, 11-qator).

**Ishga tushirish paytidagi tekshiruvlar:**
- Yuklangan har bir og'irlik pin qilingan sha256 bilan solishtiriladi.
- `eval.score` biror narsa o'zgargan bo'lsa (reference, kod, judge identity, audio), qayta ishga tushishni rad etadi va yangi `--out` talab qiladi.
- `eval.decision.load_counts` solishtirib bo'lmaydigan papkalarni qabul qilmaydi.
- Bootstrap'lar (B = 10 000) qatorli rng kalitlari bilan ishlaydi. Shuning uchun bir xil score papkalaridan statistika bit-bit bir xil chiqadi.

**Post-check'lar:**
- `tools/analysis/postcheck_train2.py --eqsteps` 940/940 tekshiruvdan o'tgan. U run holatini, qadamlarni, init xeshlarini, tanlov nomzodlarini va kod pinlarini tekshiradi.
- `tools/analysis/postcheck_trackc.py` 410/410 tekshiruvdan o'tgan. U pinlarni, `synth.json` ni, ovoz balandligini va judge identity'ni tekshiradi.
- Ikkalasining chiqishi faqat sonlar va xeshlardan iborat.

**Testlar:**
- Noutbukda: `.venv/Scripts/python.exe -m pytest tests -q` (CONTRACTS). Sekin ASR testi: `UZTTS_SLOW=1 .venv/Scripts/python.exe -m pytest tests/test_prep_asr.py -q -k slow` (`prep/README.md` §8). U ASR papkasidagi (`UZTTS_ASR_ROOT`) haqiqiy `large_char_s1` modelini o'qiydi; o'zgaruvchi berilmagan bo'lsa, test o'tkazib yuboriladi.
- Klasterda har bir `setup_env.sh` o'z muhitining CPU testlarini ishga tushiradi.
- Klaster vositalarining testi: `tests/test_cluster_tools.py`, `tests/test_overlap_queue.py`.

**Maxfiylik.** Commit'dan oldin RUNBOOK §7 dagi tekshiruvni klasterda ishga tushiring. U faqat sonlarni chiqaradi va FeruzaSpeech matnlari repoga tushmaganini tasdiqlaydi.

**Nimalar farq qiladi:**
- GPU nodeterminizmi (cuDNN, atomik amallar) va boshqa GPU yoki driver tufayli checkpoint'lar va sintez bit-bit takrorlanmaydi. Shuning uchun CER, tanlangan qadam va 5.4 metrikalari biroz boshqacha chiqishi mumkin. Registry'dagi `chosen_ckpt_sha256` qiymatlari faqat shu klasterdagi run'lar uchun to'g'ri.
- Tezlik: GPU-soat, RTF va devor vaqti apparatga va tugunning bandligiga bog'liq. Train1 run'lari bir necha marta to'xtab, qayta davom ettirilgan (D-029…D-031).
- Qadamlar soni va seed'lar navbat fayllarida qat'iy yozilgan. Boshqa apparatda ham shu qiymatlarni ishlating, byudjetni qayta hisoblamang.
- Statistik tahlil (4.9) bir xil score papkalaridan doim bir xil natija beradi.

## 7. Bajarilmagan qismlar (D-054)

- **MOS va AB tinglash testlari o'tkazilmagan.** K2Speech'ga ruxsat xati yuborilmagan. Tizimlarning tabiiyligi haqida inson bahosi yo'q, UTMOSv2 faqat yordamchi metrika. Oldindan belgilangan barcha gipotezalar (H3, H3a, H4, H4b, H3-F5, H2) ASR CER bilan javob olgan.
- **TOPSHIRIQ §10.4 qisqartirilgan.** Har toifadan 5 ta misolni tinglab izoh yozish o'rniga toifalar bo'yicha CER va SylER jadvali berilgan (`results/categories/category_cer.json`). Bo'g'in turi bo'yicha xato tahlili va vokoder copy-synthesis bajarilmagan.
- **R3 (RTF, peak VRAM) keyinroq bajarildi.** D-054 da qoldirilgan edi; 2026-12-16 da GPU'lar bo'shagach, o'zgarishsiz `queues/perf54` qat'iy tekshiruv bilan yuborildi: `bash tools/cluster/submit.sh perf54 queues/perf54 --time 0-06:00:00` (job 4316, 82/82). Jadval: `envs/eval/.venv/bin/python -m eval.perf54 table --perf-sha256 2904a5f7877930bce3e28c0b9c15c947f90ed7c360df4d0f61e6394f2f2707ab` → `results/metrics54/perf_table.json` (D-055).
- **Noutbukdagi RTF va VRAM o'lchovi** (RTX 4050 6 GB, Windows 11; D-055) qo'shimcha va nazoratsiz. Buyruqlar: `CUDA_VISIBLE_DEVICES= python -m eval.perf54_laptop run --system <tizim> --device cpu` (yoki `--device cuda`), keyin `python -m eval.perf54_laptop table` → `results/perf_laptop/perf_laptop_table.json`. U A100 qiymati sifatida berilmaydi. P1 (`trackc_omnivoice_fzref`) noutbukda o'lchanmagan.
- **Track C'dagi `trackc_f5uz_fzref`** chiqarib tashlangan (D-046 §1).
