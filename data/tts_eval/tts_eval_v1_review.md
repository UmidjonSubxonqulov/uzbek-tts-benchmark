# Uzbek TTS-Eval v1: ko'rib chiqish varag'i

To'plam: `data/tts_eval/tts_eval_v1_draft.jsonl`, 1000 ta gap, 11 toifa. Gaplar loyiha uchun yozilgan (LLM qoralamasi); ikki tahrirchi izohlari kiritilgan. To'plam siz tasdiqlaganingizdan keyin muzlatiladi (sha256 DECISIONS ga yoziladi).

## Nimani tekshirish kerak

1. **Gap**: to'g'ri va tabiiy o'zbek tilida, 1995-yilgi lotin imlosida (`o'`, `g'`, tutuq oddiy `'` bilan); so'z tartibi va qo'shimchalar to'g'ri, ruscha yoki inglizcha kalka yo'q; faktlar to'g'ri; mazmuni neytral.
2. **text_norm (o'qilishi)**: TTS shu matnni o'qiydi va ASR bahosi ham shu matn bilan solishtiriladi. Ko'pincha u gapning kichik harfli shakli; raqam, sana, qisqartma va o'lchov birliklari so'z bilan yoziladi. Siz gapni ovoz chiqarib o'qiganingizda aynan shunday aytasizmi, shuni tekshiring (ayniqsa 6 va 7-toifalar).
3. **Toifa talabi**: har bo'lim boshida yozilgan talab bajarilganmi (4 va 5-toifalarda juftlik ham).
4. `*` belgisi tahrirchilar izohi bo'yicha tuzatilgan, almashtirilgan yoki qo'shilgan gapni bildiradi; eski va yangi matn pastdagi "Tahrirlar" bo'limida.

Xato topsangiz, gap id'sini va to'g'ri variantni yozing (masalan: `tse_c02_tutuq_094: ...`). Gapni tuzatish yetarli; text_norm frontend tomonidan qayta hisoblanadi.

Avtomatik tekshiruvlar (`tools/tts_eval_check.py --input-jsonl`): barcha gaplar o'tdi; FeruzaSpeech, Common Voice, USC va FLEURS gaplari bilan aniq yoki yaqin takror yo'q (char 4-gram Jaccard < 0.8; eng yuqorisi 0.5128); to'plam ichida ham yo'q (eng yuqorisi 0.7101, 5-toifadagi juft gaplar).

| Toifa | Gaplar | Reja | Tahrir qilingan |
|---|---:|---:|---:|
| 1. O' va g' harflari | 100 | 100 | 4 |
| 2. Tutuq belgisi | 100 | 100 | 7 |
| 3. ng birikmasi | 100 | 100 | 2 |
| 4. Urg'u bilan farqlanadigan omograflar | 50 | 50 | 1 |
| 5. Savol va darak gaplar (intonatsiya) | 80 | 80 | 1 |
| 6. Raqamlar, sanalar, vaqt, foiz, pul | 100 | 100 | 5 |
| 7. Qisqartmalar va o'lchov birliklari | 60 | 60 | 11 |
| 8. Undoshlar yonma-yon keladigan o'zlashmalar | 100 | 100 | 3 |
| 9. Uzun gaplar | 60 | 60 | 1 |
| 10. Atoqli otlar | 100 | 100 | 1 |
| 11. Bo'g'in turlari | 150 | 150 | 4 |
| **Jami** | **1000** | **1000** | **40** |

Tahrirlar: 28 ta gap tuzatildi, 6 ta gap yangi gap bilan almashtirildi, 6 ta yangi gap qo'shildi (7-toifa, avval rad etilgan 6 ta gap o'rniga).

### Ona tilida so'zlashuvchi tasdiqlashi kerak bo'lgan savollar

- `yomg'ir yoqqan` (yog' + -gan, imlo qoidasi bo'yicha) yoki `yog'gan`? To'plamda `yoqqan` olindi (tse_c09_long_001, tse_c11_syllables_136). Boshqa shaklni tanlasangiz, ikkalasi ham o'zgartiriladi.
- tse_c02_tutuq_094: `musiqa to'garagiga qatnash qarorimni` sizga tabiiy eshitiladimi?
- 6 va 7-toifa: birliklar to'liq nomi bilan o'qiladi (`kg` = kilogramm, `km` = kilometr). Kundalik nutqda "kilo" ham deyiladi; o'qib beruvchi to'liq nomni aytishi kerak.
- 2-toifa: `mo''jiza`, `mo''tadil` kabi so'zlar `mo'jiza` bo'lib o'qiladi (frontend qoidasi). Bu sizga ma'qulmi?

## 1. O' va g' harflari (c01_okina, 100 ta gap)

Har gapda `o'` yoki `g'` harfi bor kamida 3 ta so'z.

| № | id | Gap | text_norm (o'qilishi) |
|---:|---|---|---|
| 1 | tse_c01_okina_001 | O'g'lim bugun maktabdan ko'tarinki kayfiyatda qaytib, o'qituvchisi uni maqtaganini aytdi. | o'g'lim bugun maktabdan ko'tarinki kayfiyatda qaytib, o'qituvchisi uni maqtaganini aytdi. |
| 2 | tse_c01_okina_002 | Tog' yo'li juda tor bo'lgani uchun haydovchi mashinani ehtiyotkorlik bilan boshqardi. | tog' yo'li juda tor bo'lgani uchun haydovchi mashinani ehtiyotkorlik bilan boshqardi. |
| 3 | tse_c01_okina_003 | Bog'imizdagi o'rik va olma daraxtlari bu yil ko'klamda erta gulladi. | bog'imizdagi o'rik va olma daraxtlari bu yil ko'klamda erta gulladi. |
| 4 | tse_c01_okina_004 | To'g'ri javobni topgan o'quvchiga o'qituvchi kitob sovg'a qildi. | to'g'ri javobni topgan o'quvchiga o'qituvchi kitob sovg'a qildi. |
| 5 | tse_c01_okina_005 | Qishloqdagi o'rmon yonida katta ko'l bor, unda o'rdaklar suzib yuradi. | qishloqdagi o'rmon yonida katta ko'l bor, unda o'rdaklar suzib yuradi. |
| 6 | tse_c01_okina_006 | Bobom yoshligida tog'da qo'y boqqanini ko'p gapirib beradi. | bobom yoshligida tog'da qo'y boqqanini ko'p gapirib beradi. |
| 7 | tse_c01_okina_007 | Futbol jamoamiz final o'yinida g'alaba qozonib, kubokni qo'lga kiritdi. | futbol jamoamiz final o'yinida g'alaba qozonib, kubokni qo'lga kiritdi. |
| 8 | tse_c01_okina_008 | Bu so'zning ma'nosini lug'atdan qidirib ko'ring. | bu so'zning ma'nosini lug'atdan qidirib ko'ring. |
| 9 | tse_c01_okina_009 | Onam bozordan go'sht, sabzi va bir bog' ko'kat olib keldi. | onam bozordan go'sht, sabzi va bir bog' ko'kat olib keldi. |
| 10 | tse_c01_okina_010 | Qishda tog' cho'qqilarini qalin qor qoplaydi va ba'zi yo'llar yopilib qoladi. | qishda tog' cho'qqilarini qalin qor qoplaydi va ba'zi yo'llar yopilib qoladi. |
| 11 | tse_c01_okina_011 | O'zbekistonda o'stiriladigan qovun va uzum o'zining shirinligi bilan chet elliklarni ham hayratda qoldiradi. | o'zbekistonda o'stiriladigan qovun va uzum o'zining shirinligi bilan chet elliklarni ham hayratda qoldiradi. |
| 12 | tse_c01_okina_012 | Do'stim menga o'zi to'qigan jun qo'lqop sovg'a qildi. | do'stim menga o'zi to'qigan jun qo'lqop sovg'a qildi. |
| 13 | tse_c01_okina_013 | Ertalab qo'ng'iroq chalinishi bilan o'quvchilar sinfga kirib, o'z joylariga o'tirishdi. | ertalab qo'ng'iroq chalinishi bilan o'quvchilar sinfga kirib, o'z joylariga o'tirishdi. |
| 14 | tse_c01_okina_014 | Yomg'ir to'xtagach, osmonda kamalak ko'rindi. | yomg'ir to'xtagach, osmonda kamalak ko'rindi. |
| 15 | tse_c01_okina_015 | Bog'bon ko'chatlarni o'tqazishdan oldin tuproqni yumshatib oldi. | bog'bon ko'chatlarni o'tqazishdan oldin tuproqni yumshatib oldi. |
| 16 | tse_c01_okina_016 | Samarqand Registonidagi madrasalarning go'zal koshinlarini ko'rish uchun har yili ko'plab sayyohlar keladi. | samarqand registonidagi madrasalarning go'zal koshinlarini ko'rish uchun har yili ko'plab sayyohlar keladi. |
| 17 | tse_c01_okina_017 | Yozgi ta'tilda oilamiz bilan tog'li qishloqqa borib, har kuni kechqurun buloq bo'yida o'tirib suhbatlashdik. | yozgi ta'tilda oilamiz bilan tog'li qishloqqa borib, har kuni kechqurun buloq bo'yida o'tirib suhbatlashdik. |
| 18 | tse_c01_okina_018 | Mahalladagi o'g'il bolalar hovlida to'p o'ynab, quvnoq kulishardi. | mahalladagi o'g'il bolalar hovlida to'p o'ynab, quvnoq kulishardi. |
| 19 | tse_c01_okina_019 | G'arbdan esgan kuchli shamol ko'ldagi to'lqinlarni baland ko'tardi. | g'arbdan esgan kuchli shamol ko'ldagi to'lqinlarni baland ko'tardi. |
| 20 | tse_c01_okina_020 | Qo'g'irchoq teatrida bolalar uchun tulki va bo'ri haqidagi ertak ko'rsatildi. | qo'g'irchoq teatrida bolalar uchun tulki va bo'ri haqidagi ertak ko'rsatildi. |
| 21 | tse_c01_okina_021 | Dadam yog'ochdan qushlar uchun kichik uycha yasab, uni bog'dagi baland daraxtga osib qo'ydi. | dadam yog'ochdan qushlar uchun kichik uycha yasab, uni bog'dagi baland daraxtga osib qo'ydi. |
| 22 | tse_c01_okina_022 | Tong otishi bilan qo'shnining xo'rozi baland ovozda qichqirib, hammani uyg'otdi. | tong otishi bilan qo'shnining xo'rozi baland ovozda qichqirib, hammani uyg'otdi. |
| 23 | tse_c01_okina_023 | Sog'lom bo'lish uchun to'g'ri ovqatlanish va ko'p harakat qilish kerak. | sog'lom bo'lish uchun to'g'ri ovqatlanish va ko'p harakat qilish kerak. |
| 24 | tse_c01_okina_024 | Shifokor tomog'i og'riyotgan bemorga ko'proq iliq suv ichishni tavsiya qildi. | shifokor tomog'i og'riyotgan bemorga ko'proq iliq suv ichishni tavsiya qildi. |
| 25 | tse_c01_okina_025 | Mashhur qo'shiqchi sahnaga chiqishi bilan zal gulduros olqishlarga to'ldi, hamma o'rnidan turdi. | mashhur qo'shiqchi sahnaga chiqishi bilan zal gulduros olqishlarga to'ldi, hamma o'rnidan turdi. |
| 26 | tse_c01_okina_026 | Bahorda dehqonlar yerni haydab, g'o'za va makkajo'xori ekishga tayyorgarlik ko'rishadi. | bahorda dehqonlar yerni haydab, g'o'za va makkajo'xori ekishga tayyorgarlik ko'rishadi. |
| 27 | tse_c01_okina_027 | Buvim nevarasining to'yi uchun o'z qo'li bilan o'nlab xil shirinlik pishirdi. | buvim nevarasining to'yi uchun o'z qo'li bilan o'nlab xil shirinlik pishirdi. |
| 28 | tse_c01_okina_028 | Toshkentdan Buxoroga tezyurar poyezdda borganimizda, yo'l bo'yi derazadan cho'l manzaralarini tomosha qildik. | toshkentdan buxoroga tezyurar poyezdda borganimizda, yo'l bo'yi derazadan cho'l manzaralarini tomosha qildik. |
| 29 | tse_c01_okina_029 | O'tgan hafta biz muzeyga bordik va qadimiy qo'lyozmalarni ko'rdik. | o'tgan hafta biz muzeyga bordik va qadimiy qo'lyozmalarni ko'rdik. |
| 30 | tse_c01_okina_030 | Kichkina qizim bog'chada chizgan rasmini menga ko'rsatib, uni devorga osib qo'yishimni so'radi. | kichkina qizim bog'chada chizgan rasmini menga ko'rsatib, uni devorga osib qo'yishimni so'radi. |
| 31 | tse_c01_okina_031 | O'zbek tilidagi ko'plab so'zlar qadimgi turkiy tildan meros bo'lib qolgan. | o'zbek tilidagi ko'plab so'zlar qadimgi turkiy tildan meros bo'lib qolgan. |
| 32 | tse_c01_okina_032 | Qishki o'rmonda sayr qilganimizda qor ustida bo'rining izlarini ko'rib qoldik. | qishki o'rmonda sayr qilganimizda qor ustida bo'rining izlarini ko'rib qoldik. |
| 33 | tse_c01_okina_033 \* | Kuzda yovvoyi g'ozlar gala bo'lib janubdagi iliq o'lkalarga uchib ketadi. | kuzda yovvoyi g'ozlar gala bo'lib janubdagi iliq o'lkalarga uchib ketadi. |
| 34 | tse_c01_okina_034 | Nonvoy tandirdan uzgan issiq nonlarning xushbo'y hidi butun ko'chaga taralib, o'tkinchilarni to'xtatib qo'ydi. | nonvoy tandirdan uzgan issiq nonlarning xushbo'y hidi butun ko'chaga taralib, o'tkinchilarni to'xtatib qo'ydi. |
| 35 | tse_c01_okina_035 | To'rt yoshli o'g'lim alifboni yod olib, endi so'zlarni bo'g'inlab o'qishga harakat qilmoqda. | to'rt yoshli o'g'lim alifboni yod olib, endi so'zlarni bo'g'inlab o'qishga harakat qilmoqda. |
| 36 | tse_c01_okina_036 | Bu kitobni o'zingiz o'qib bo'lgach, menga ham bir haftaga berib tura olasizmi? | bu kitobni o'zingiz o'qib bo'lgach, menga ham bir haftaga berib tura olasizmi? |
| 37 | tse_c01_okina_037 | Orol dengizining qurishi atrofdagi ko'plab qishloqlar hayotiga og'ir ta'sir ko'rsatdi. | orol dengizining qurishi atrofdagi ko'plab qishloqlar hayotiga og'ir ta'sir ko'rsatdi. |
| 38 | tse_c01_okina_038 | Mehmonlar kelishidan oldin uyni yig'ishtirib, dasturxonga o'rik qoqi, mayiz va yong'oq qo'ydik. | mehmonlar kelishidan oldin uyni yig'ishtirib, dasturxonga o'rik qoqi, mayiz va yong'oq qo'ydik. |
| 39 | tse_c01_okina_039 | Qo'qon shahrining qadimiy ko'chalari va go'zal saroyi sayyohlarni o'ziga jalb qiladi. | qo'qon shahrining qadimiy ko'chalari va go'zal saroyi sayyohlarni o'ziga jalb qiladi. |
| 40 | tse_c01_okina_040 | Farg'ona vodiysi uch tomondan tog'lar bilan o'ralgan unumdor o'lka hisoblanadi. | farg'ona vodiysi uch tomondan tog'lar bilan o'ralgan unumdor o'lka hisoblanadi. |
| 41 | tse_c01_okina_041 | Yozning issiq kunida bog'dagi tut soyasida o'tirib, ko'k choy ichish naqadar yoqimli! | yozning issiq kunida bog'dagi tut soyasida o'tirib, ko'k choy ichish naqadar yoqimli! |
| 42 | tse_c01_okina_042 | Hujumchi to'pni o'ng oyog'i bilan kuchli tepib, darvozaning yuqori burchagiga yo'lladi. | hujumchi to'pni o'ng oyog'i bilan kuchli tepib, darvozaning yuqori burchagiga yo'lladi. |
| 43 | tse_c01_okina_043 | Oyimning qo'lida pishgan palovning ta'mini hech narsaga o'xshatib bo'lmaydi. | oyimning qo'lida pishgan palovning ta'mini hech narsaga o'xshatib bo'lmaydi. |
| 44 | tse_c01_okina_044 \* | Qishga tayyorgarlik ko'rayotgan bobom hovlida o'tin yorib, devor yoniga taxlab qo'ydi. | qishga tayyorgarlik ko'rayotgan bobom hovlida o'tin yorib, devor yoniga taxlab qo'ydi. |
| 45 | tse_c01_okina_045 | Xalqaro kosmik stansiyadagi olimlar vaznsizlik sharoitida o'simliklar qanday o'sishini o'rganishmoqda. | xalqaro kosmik stansiyadagi olimlar vaznsizlik sharoitida o'simliklar qanday o'sishini o'rganishmoqda. |
| 46 | tse_c01_okina_046 | Mirzo Ulug'bek o'z rasadxonasida mingdan ortiq yulduzning o'rnini katta aniqlik bilan belgilab chiqqan. | mirzo ulug'bek o'z rasadxonasida mingdan ortiq yulduzning o'rnini katta aniqlik bilan belgilab chiqqan. |
| 47 | tse_c01_okina_047 | Alisher Navoiy o'zbek mumtoz adabiyotining asoschisi bo'lib, uning g'azallari hozir ham sevib o'qiladi. | alisher navoiy o'zbek mumtoz adabiyotining asoschisi bo'lib, uning g'azallari hozir ham sevib o'qiladi. |
| 48 | tse_c01_okina_048 | Kecha kechqurun qo'ng'iroq qilganingizda telefonim o'chiq edi, uzr so'rayman. | kecha kechqurun qo'ng'iroq qilganingizda telefonim o'chiq edi, uzr so'rayman. |
| 49 | tse_c01_okina_049 | Bug'doy unidan tayyorlangan non o'zbek dasturxonining ko'rki hisoblanadi. | bug'doy unidan tayyorlangan non o'zbek dasturxonining ko'rki hisoblanadi. |
| 50 | tse_c01_okina_050 | Daryoning o'ng qirg'og'ida baland qoyalar qad ko'tarib turibdi. | daryoning o'ng qirg'og'ida baland qoyalar qad ko'tarib turibdi. |
| 51 | tse_c01_okina_051 | Qo'shni qishloqqa boradigan yo'l loy bo'lib, mashinalar zo'rg'a yurdi. | qo'shni qishloqqa boradigan yo'l loy bo'lib, mashinalar zo'rg'a yurdi. |
| 52 | tse_c01_okina_052 | Talabalar biologiya darsida piyoz po'stining hujayralarini mikroskop ostida ko'zdan kechirib, ularning tuzilishini o'rganishdi. | talabalar biologiya darsida piyoz po'stining hujayralarini mikroskop ostida ko'zdan kechirib, ularning tuzilishini o'rganishdi. |
| 53 | tse_c01_okina_053 | Bugungi kunda ko'pchilik yoshlar chet tillarini o'rganib, xorijdagi oliygohlarda o'qishni orzu qiladi. | bugungi kunda ko'pchilik yoshlar chet tillarini o'rganib, xorijdagi oliygohlarda o'qishni orzu qiladi. |
| 54 | tse_c01_okina_054 | Uzoq yo'ldan charchab kelgan mehmonga avval issiq sho'rva, so'ng ko'k choy tortildi. | uzoq yo'ldan charchab kelgan mehmonga avval issiq sho'rva, so'ng ko'k choy tortildi. |
| 55 | tse_c01_okina_055 | Kuz kirishi bilan bog'dagi daraxtlarning barglari sarg'ayib, birin-ketin to'kila boshladi. | kuz kirishi bilan bog'dagi daraxtlarning barglari sarg'ayib, birin-ketin to'kila boshladi. |
| 56 | tse_c01_okina_056 | Sinfdoshlarim bilan planetariyga borib, osmondagi yulduz turkumlarini ko'rdik va ular haqida ko'p narsa o'rgandik. | sinfdoshlarim bilan planetariyga borib, osmondagi yulduz turkumlarini ko'rdik va ular haqida ko'p narsa o'rgandik. |
| 57 | tse_c01_okina_057 | G'ijduvon kulollari yasagan sopol tovoqlar o'zining jigarrang naqshlari bilan ko'zni quvontiradi. | g'ijduvon kulollari yasagan sopol tovoqlar o'zining jigarrang naqshlari bilan ko'zni quvontiradi. |
| 58 | tse_c01_okina_058 | To'qqizinchi sinf o'quvchilari matematika olimpiadasida g'olib bo'lishdi. | to'qqizinchi sinf o'quvchilari matematika olimpiadasida g'olib bo'lishdi. |
| 59 | tse_c01_okina_059 \* | Qirg'iziston va Tojikiston O'zbekistonning qo'shni davlatlaridandir. | qirg'iziston va tojikiston o'zbekistonning qo'shni davlatlaridandir. |
| 60 | tse_c01_okina_060 | Bulbulning yoqimli sayrashi tun bo'yi bog'dan eshitilib, hammaning ko'nglini ko'tardi. | bulbulning yoqimli sayrashi tun bo'yi bog'dan eshitilib, hammaning ko'nglini ko'tardi. |
| 61 | tse_c01_okina_061 | Dadam menga velosiped haydashni o'rgatganida, avvaliga ko'p yiqildim, lekin tez orada o'zim hayday oladigan bo'ldim. | dadam menga velosiped haydashni o'rgatganida, avvaliga ko'p yiqildim, lekin tez orada o'zim hayday oladigan bo'ldim. |
| 62 | tse_c01_okina_062 | Oshpaz qo'y go'shtini mayda to'g'rab, qozondagi qizigan yog'ga soldi. | oshpaz qo'y go'shtini mayda to'g'rab, qozondagi qizigan yog'ga soldi. |
| 63 | tse_c01_okina_063 | Shaharga tushgan kunlari u albatta kitob do'koniga kirib, yangi chiqqan she'riy to'plamlarni varaqlab ko'radi. | shaharga tushgan kunlari u albatta kitob do'koniga kirib, yangi chiqqan she'riy to'plamlarni varaqlab ko'radi. |
| 64 | tse_c01_okina_064 | Kurash qadimdan o'zbek to'ylarida o'tkaziladigan musobaqa bo'lib, hozir u xalqaro sport turiga aylangan. | kurash qadimdan o'zbek to'ylarida o'tkaziladigan musobaqa bo'lib, hozir u xalqaro sport turiga aylangan. |
| 65 | tse_c01_okina_065 | Jazirama yoz kunlarida ko'chalarda muzqaymoq va sovuq sharbat sotadigan do'konchalar ko'payadi. | jazirama yoz kunlarida ko'chalarda muzqaymoq va sovuq sharbat sotadigan do'konchalar ko'payadi. |
| 66 | tse_c01_okina_066 | Yo'llarda tirbandlik bo'lishiga qaramay, taksi haydovchisi bizni aeroportga o'z vaqtida yetkazdi. | yo'llarda tirbandlik bo'lishiga qaramay, taksi haydovchisi bizni aeroportga o'z vaqtida yetkazdi. |
| 67 | tse_c01_okina_067 | Uch kundan beri yo'qolgan mushugimiz qo'shnilarning tomida yurgan ekan, bugun o'z-o'zidan uyga qaytib keldi. | uch kundan beri yo'qolgan mushugimiz qo'shnilarning tomida yurgan ekan, bugun o'z-o'zidan uyga qaytib keldi. |
| 68 | tse_c01_okina_068 | Ertaga erta tongda yo'lga chiqamiz, shuning uchun bugun barcha narsalarni yig'ib qo'yinglar. | ertaga erta tongda yo'lga chiqamiz, shuning uchun bugun barcha narsalarni yig'ib qo'yinglar. |
| 69 | tse_c01_okina_069 | O'rmondagi yo'lak bo'ylab yurganimizda daraxtlardagi qushlarning chug'urlashi eshitildi. | o'rmondagi yo'lak bo'ylab yurganimizda daraxtlardagi qushlarning chug'urlashi eshitildi. |
| 70 | tse_c01_okina_070 | Boshqa shaharda o'qiy boshlaganimga bir yil bo'ldi, ota-onamni juda sog'inyapman. | boshqa shaharda o'qiy boshlaganimga bir yil bo'ldi, ota-onamni juda sog'inyapman. |
| 71 | tse_c01_okina_071 | Kechirasiz, temir yo'l vokzaliga qaysi ko'cha orqali borsam yaqinroq bo'ladi? | kechirasiz, temir yo'l vokzaliga qaysi ko'cha orqali borsam yaqinroq bo'ladi? |
| 72 | tse_c01_okina_072 \* | Bugun o'g'lingiz maktabga kelmadi, sog'lig'i yaxshimi yoki biror joyi og'riyaptimi? | bugun o'g'lingiz maktabga kelmadi, sog'lig'i yaxshimi yoki biror joyi og'riyaptimi? |
| 73 | tse_c01_okina_073 | Qo'lingizdagi go'zal guldastani kimga sovg'a qilmoqchisiz? | qo'lingizdagi go'zal guldastani kimga sovg'a qilmoqchisiz? |
| 74 | tse_c01_okina_074 | Siz hech qachon tog' cho'qqisiga chiqib, quyosh chiqishini ko'rganmisiz? | siz hech qachon tog' cho'qqisiga chiqib, quyosh chiqishini ko'rganmisiz? |
| 75 | tse_c01_okina_075 | Qanday qilib bu og'ir yukni yolg'iz o'zingiz ko'tardingiz? | qanday qilib bu og'ir yukni yolg'iz o'zingiz ko'tardingiz? |
| 76 | tse_c01_okina_076 | Ko'chani kesib o'tishdan oldin chap va o'ng tomonga qarang. | ko'chani kesib o'tishdan oldin chap va o'ng tomonga qarang. |
| 77 | tse_c01_okina_077 | Ovqatdan oldin qo'lingizni sovunlab yuving, so'ng dasturxon atrofiga o'tiring. | ovqatdan oldin qo'lingizni sovunlab yuving, so'ng dasturxon atrofiga o'tiring. |
| 78 | tse_c01_okina_078 | Qanday go'zal manzara, tog'lar bulutlarga tegib turganga o'xshaydi! | qanday go'zal manzara, tog'lar bulutlarga tegib turganga o'xshaydi! |
| 79 | tse_c01_okina_079 | Bu yilgi hosil zo'r bo'ldi, bog'dagi olma shoxlari mevaning og'irligidan egilib qolibdi! | bu yilgi hosil zo'r bo'ldi, bog'dagi olma shoxlari mevaning og'irligidan egilib qolibdi! |
| 80 | tse_c01_okina_080 | Dasturchi ilovadagi xatoni to'g'rilab, uni yana bir bor sinovdan o'tkazdi va natijani rahbariga ko'rsatdi. | dasturchi ilovadagi xatoni to'g'rilab, uni yana bir bor sinovdan o'tkazdi va natijani rahbariga ko'rsatdi. |
| 81 | tse_c01_okina_081 | Sun'iy yo'ldoshlar yordamida olimlar bo'ronlar qaysi tomonga yo'nalishini oldindan aniqlaydi. | sun'iy yo'ldoshlar yordamida olimlar bo'ronlar qaysi tomonga yo'nalishini oldindan aniqlaydi. |
| 82 | tse_c01_okina_082 | Asalarilar gulma-gul qo'nib, to'plagan nektarini uyasida bolga aylantiradi, bu jarayon ko'p mehnat talab qiladi. | asalarilar gulma-gul qo'nib, to'plagan nektarini uyasida bolga aylantiradi, bu jarayon ko'p mehnat talab qiladi. |
| 83 | tse_c01_okina_083 | Ba'zi toshbaqalar yuz yildan ko'proq umr ko'radi, shuning uchun ular uzoq yashovchi jonzotlar qatoriga qo'shiladi. | ba'zi toshbaqalar yuz yildan ko'proq umr ko'radi, shuning uchun ular uzoq yashovchi jonzotlar qatoriga qo'shiladi. |
| 84 | tse_c01_okina_084 | Tuyalar issiq cho'lda suvsiz ko'p kun yura oladi, chunki ular o'rkachida yog' to'playdi. | tuyalar issiq cho'lda suvsiz ko'p kun yura oladi, chunki ular o'rkachida yog' to'playdi. |
| 85 | tse_c01_okina_085 | Katta o'g'lim chet eldagi o'qishini tugatib qaytgach, butun oila bir dasturxon atrofida to'plandi. | katta o'g'lim chet eldagi o'qishini tugatib qaytgach, butun oila bir dasturxon atrofida to'plandi. |
| 86 | tse_c01_okina_086 | Bobom bilan buvimning oltin to'yiga uzoq-yaqindagi barcha qarindoshlar yig'ilib, ularni chin ko'ngildan qutlashdi. | bobom bilan buvimning oltin to'yiga uzoq-yaqindagi barcha qarindoshlar yig'ilib, ularni chin ko'ngildan qutlashdi. |
| 87 | tse_c01_okina_087 | Ona tili darsida biz qo'shma so'zlarning to'g'ri yozilishini o'rgandik. | ona tili darsida biz qo'shma so'zlarning to'g'ri yozilishini o'rgandik. |
| 88 | tse_c01_okina_088 | Kechasi qattiq bo'ron turib, hovlidagi qari yong'oqning shoxi sinib, yo'lak ustiga tushdi. | kechasi qattiq bo'ron turib, hovlidagi qari yong'oqning shoxi sinib, yo'lak ustiga tushdi. |
| 89 | tse_c01_okina_089 | Bahorda tog'larda qor eriy boshlagach, soylardagi suv ko'payib, loyqa bo'lib oqadi. | bahorda tog'larda qor eriy boshlagach, soylardagi suv ko'payib, loyqa bo'lib oqadi. |
| 90 | tse_c01_okina_090 | Erta tongda vodiyni quyuq tuman qoplab, yo'lda o'n qadam narini ham ko'rib bo'lmasdi. | erta tongda vodiyni quyuq tuman qoplab, yo'lda o'n qadam narini ham ko'rib bo'lmasdi. |
| 91 | tse_c01_okina_091 | Navro'z bayramida ayollar tun bo'yi sumalak pishirib, uni qo'shnilarga ulashadi. | navro'z bayramida ayollar tun bo'yi sumalak pishirib, uni qo'shnilarga ulashadi. |
| 92 | tse_c01_okina_092 | Chust do'ppisi o'zining oq-qora naqshi bilan butun O'zbekistonda tanilgan. | chust do'ppisi o'zining oq-qora naqshi bilan butun o'zbekistonda tanilgan. |
| 93 | tse_c01_okina_093 | Xiva shahridagi Ichan qal'a devorlari ichida yurganingizda go'yo o'tmishga qaytgandek bo'lasiz. | xiva shahridagi ichan qal'a devorlari ichida yurganingizda go'yo o'tmishga qaytgandek bo'lasiz. |
| 94 | tse_c01_okina_094 | Buxoroga borganimizda Labi hovuz atrofidagi go'zal qadimiy binolarni ko'rib, hunarmandlarning do'konlarini aylanib chiqdik. | buxoroga borganimizda labi hovuz atrofidagi go'zal qadimiy binolarni ko'rib, hunarmandlarning do'konlarini aylanib chiqdik. |
| 95 | tse_c01_okina_095 | Ish kuni tugagach, hamkasblarim bilan yangi loyiha bo'yicha qisqa yig'ilish o'tkazdik. | ish kuni tugagach, hamkasblarim bilan yangi loyiha bo'yicha qisqa yig'ilish o'tkazdik. |
| 96 | tse_c01_okina_096 | Haydovchi yuk mashinasini ko'prik oldida to'xtatib, g'ildiraklarini tekshirib chiqdi. | haydovchi yuk mashinasini ko'prik oldida to'xtatib, g'ildiraklarini tekshirib chiqdi. |
| 97 | tse_c01_okina_097 | Shaxmat bo'yicha musobaqada yosh o'yinchi tajribali raqibini yengib, g'olib bo'ldi. | shaxmat bo'yicha musobaqada yosh o'yinchi tajribali raqibini yengib, g'olib bo'ldi. |
| 98 | tse_c01_okina_098 | Bahor kelganda adirlar qip-qizil lolaqizg'aldoqqa burkanib, uzoqdan go'yo gilamdek ko'rinadi. | bahor kelganda adirlar qip-qizil lolaqizg'aldoqqa burkanib, uzoqdan go'yo gilamdek ko'rinadi. |
| 99 | tse_c01_okina_099 | Ko'k osmonda oppoq bulutlar asta suzib o'tardi, quyosh nuri ularning orasidan mo'ralab turardi. | ko'k osmonda oppoq bulutlar asta suzib o'tardi, quyosh nuri ularning orasidan mo'ralab turardi. |
| 100 | tse_c01_okina_100 | Ertalab uyg'onib, derazani ochdim va bog'dan kelayotgan toza havodan to'yib nafas oldim. | ertalab uyg'onib, derazani ochdim va bog'dan kelayotgan toza havodan to'yib nafas oldim. |

## 2. Tutuq belgisi (c02_tutuq, 100 ta gap)

Har gapda tutuq belgili kamida 2 ta so'z. `mo''` frontendda `mo'` bo'lib o'qiladi (IMLO 32), shuning uchun bunday so'z hisobga olinmaydi.

| № | id | Gap | text_norm (o'qilishi) |
|---:|---|---|---|
| 1 | tse_c02_tutuq_001 | Notanish so'zlarning ma'nosini bilish uchun men ba'zan izohli lug'atdan foydalanaman. | notanish so'zlarning ma'nosini bilish uchun men ba'zan izohli lug'atdan foydalanaman. |
| 2 | tse_c02_tutuq_002 | Maktab ma'muriyati yangi o'quv yili qachon boshlanishi haqida e'lon osib qo'ydi. | maktab ma'muriyati yangi o'quv yili qachon boshlanishi haqida e'lon osib qo'ydi. |
| 3 | tse_c02_tutuq_003 | Qishki ta'til kunlari bolalar san'at maktabida rasm chizishni o'rganishdi. | qishki ta'til kunlari bolalar san'at maktabida rasm chizishni o'rganishdi. |
| 4 | tse_c02_tutuq_004 | Ta'mirdan so'ng Xiva me'morlari qurgan qadimiy minoralar yana ko'zni quvontirmoqda. | ta'mirdan so'ng xiva me'morlari qurgan qadimiy minoralar yana ko'zni quvontirmoqda. |
| 5 | tse_c02_tutuq_005 | Murabbiy o'yinchilardan har bir mashg'ulotga mas'uliyat bilan yondashishni qat'iy talab qildi. | murabbiy o'yinchilardan har bir mashg'ulotga mas'uliyat bilan yondashishni qat'iy talab qildi. |
| 6 | tse_c02_tutuq_006 | Shoirning yangi she'rlar to'plami kitob do'konlarida sotuvga chiqqani e'lon qilindi. | shoirning yangi she'rlar to'plami kitob do'konlarida sotuvga chiqqani e'lon qilindi. |
| 7 | tse_c02_tutuq_007 | Bu da'voni isbotlash uchun sizga aniqroq ma'lumotlar kerak bo'ladi. | bu da'voni isbotlash uchun sizga aniqroq ma'lumotlar kerak bo'ladi. |
| 8 | tse_c02_tutuq_008 | Qal'a devori ustidan qaraganda vohaning ta'riflab bo'lmaydigan manzarasi ochiladi. | qal'a devori ustidan qaraganda vohaning ta'riflab bo'lmaydigan manzarasi ochiladi. |
| 9 | tse_c02_tutuq_009 | Olimpiada g'olibi bo'lgan a'lochi o'quvchini maktab direktori shaxsan tabriklab, unga kitob in'om etdi. | olimpiada g'olibi bo'lgan a'lochi o'quvchini maktab direktori shaxsan tabriklab, unga kitob in'om etdi. |
| 10 | tse_c02_tutuq_010 | Uning jur'ati va qat'iyati butun jamoaga ilhom bag'ishladi. | uning jur'ati va qat'iyati butun jamoaga ilhom bag'ishladi. |
| 11 | tse_c02_tutuq_011 | Muzeyda saqlanayotgan qadimiy Qur'on qo'lyozmasi olimlar tomonidan noyob tarixiy yodgorlik sifatida e'tirof etilgan. | muzeyda saqlanayotgan qadimiy qur'on qo'lyozmasi olimlar tomonidan noyob tarixiy yodgorlik sifatida e'tirof etilgan. |
| 12 | tse_c02_tutuq_012 | Ba'zi o'simliklar sovuqqa chidamli, ba'zilari esa iliq iqlimni yoqtiradi. | ba'zi o'simliklar sovuqqa chidamli, ba'zilari esa iliq iqlimni yoqtiradi. |
| 13 | tse_c02_tutuq_013 | Kimyo darsida o'qituvchi sun'iy tolalarning teriga ta'sirini misollar bilan tushuntirdi. | kimyo darsida o'qituvchi sun'iy tolalarning teriga ta'sirini misollar bilan tushuntirdi. |
| 14 | tse_c02_tutuq_014 | Kutubxonada she'riyat kechasi bo'lib, yosh shoirlar o'z she'rlarini o'qishdi. | kutubxonada she'riyat kechasi bo'lib, yosh shoirlar o'z she'rlarini o'qishdi. |
| 15 | tse_c02_tutuq_015 | Me'mor taqdim etgan yangi kutubxona loyihasi shahar kengashida bir ovozdan ma'qullandi. | me'mor taqdim etgan yangi kutubxona loyihasi shahar kengashida bir ovozdan ma'qullandi. |
| 16 | tse_c02_tutuq_016 | Onam pishirgan sho'rvaning ta'mi bolaligimni eslatadi, shuning uchun bu taomni oilamizda alohida e'zozlaymiz. | onam pishirgan sho'rvaning ta'mi bolaligimni eslatadi, shuning uchun bu taomni oilamizda alohida e'zozlaymiz. |
| 17 | tse_c02_tutuq_017 | Yozgi ta'tilda biz Samarqanddagi Registon maydonining me'moriy obidalarini tomosha qildik. | yozgi ta'tilda biz samarqanddagi registon maydonining me'moriy obidalarini tomosha qildik. |
| 18 | tse_c02_tutuq_018 | Sun'iy intellekt endi matnni so'zma-so'z emas, uning ma'nosini tushunib tarjima qilishga harakat qiladi. | sun'iy intellekt endi matnni so'zma-so'z emas, uning ma'nosini tushunib tarjima qilishga harakat qiladi. |
| 19 | tse_c02_tutuq_019 | Hakam ikkala jamoaning da'volarini tinglab, qat'iy qaror chiqardi. | hakam ikkala jamoaning da'volarini tinglab, qat'iy qaror chiqardi. |
| 20 | tse_c02_tutuq_020 | Bobom yoshligida qadimiy qal'a xarobalarida olib borilgan qazishmalarda qatnashib, ko'p ma'lumot to'plagan. | bobom yoshligida qadimiy qal'a xarobalarida olib borilgan qazishmalarda qatnashib, ko'p ma'lumot to'plagan. |
| 21 | tse_c02_tutuq_021 | Singlim har hafta yangi she'r yodlab, uni oilamiz a'zolariga yoddan aytib beradi. | singlim har hafta yangi she'r yodlab, uni oilamiz a'zolariga yoddan aytib beradi. |
| 22 | tse_c02_tutuq_022 | Yomg'ir boshlanishidan oldin dehqonlar paxta terish sur'atini oshirishga qat'iy qaror qilishdi. | yomg'ir boshlanishidan oldin dehqonlar paxta terish sur'atini oshirishga qat'iy qaror qilishdi. |
| 23 | tse_c02_tutuq_023 \* | O'yinlar rasman ochilgani e'lon qilingach, Olimpiya mash'ali yoqildi. | o'yinlar rasman ochilgani e'lon qilingach, olimpiya mash'ali yoqildi. |
| 24 | tse_c02_tutuq_024 | Bu ma'rifiy kitobda qadimgi yunon faylasuflarining ta'limoti oddiy tilda bayon qilingan. | bu ma'rifiy kitobda qadimgi yunon faylasuflarining ta'limoti oddiy tilda bayon qilingan. |
| 25 | tse_c02_tutuq_025 | Usta eski velosipedimni ta'mirlab, uni a'lo holatga keltirdi. | usta eski velosipedimni ta'mirlab, uni a'lo holatga keltirdi. |
| 26 | tse_c02_tutuq_026 | Ma'ruza oxirida talabalar professorga bir qancha savollar berishdi va o'z e'tirozlarini bildirishdi. | ma'ruza oxirida talabalar professorga bir qancha savollar berishdi va o'z e'tirozlarini bildirishdi. |
| 27 | tse_c02_tutuq_027 | Imtihon natijalari e'lon qilinganda, do'stim a'lo baho olganini bildi. | imtihon natijalari e'lon qilinganda, do'stim a'lo baho olganini bildi. |
| 28 | tse_c02_tutuq_028 | Shahar markazidagi eski teatr binosi ta'mirlanib, san'at ixlosmandlari uchun qayta ochildi. | shahar markazidagi eski teatr binosi ta'mirlanib, san'at ixlosmandlari uchun qayta ochildi. |
| 29 | tse_c02_tutuq_029 | Olimlarning ko'p yillik sa'y-harakatlari natijasida yaratilgan yangi bug'doy navi qurg'oqchilikka chidamli ekani ma'lum bo'ldi. | olimlarning ko'p yillik sa'y-harakatlari natijasida yaratilgan yangi bug'doy navi qurg'oqchilikka chidamli ekani ma'lum bo'ldi. |
| 30 | tse_c02_tutuq_030 \* | Ma'lumotlarga ko'ra, Chimyonda yoz mo''tadil kelgani uchun ko'pchilik ta'tilini o'sha yerda o'tkazmoqda. | ma'lumotlarga ko'ra, chimyonda yoz mo'tadil kelgani uchun ko'pchilik ta'tilini o'sha yerda o'tkazmoqda. |
| 31 | tse_c02_tutuq_031 | Sirkdagi fokuschining san'ati bolalarga mo''jizadek tuyulib, ularning butun e'tiborini tortdi. | sirkdagi fokuschining san'ati bolalarga mo'jizadek tuyulib, ularning butun e'tiborini tortdi. |
| 32 | tse_c02_tutuq_032 | Qishloq chetidagi qadimiy chinor tabiat mo''jizasi sifatida e'zozlanadi, uning yoshi haqida turli ma'lumotlar bor. | qishloq chetidagi qadimiy chinor tabiat mo'jizasi sifatida e'zozlanadi, uning yoshi haqida turli ma'lumotlar bor. |
| 33 | tse_c02_tutuq_033 | Tarixdan ma'lumki, Xorazmdagi Ma'mun akademiyasida Beruniy kabi buyuk olimlar faoliyat yuritgan. | tarixdan ma'lumki, xorazmdagi ma'mun akademiyasida beruniy kabi buyuk olimlar faoliyat yuritgan. |
| 34 | tse_c02_tutuq_034 | Iste'dodli yosh pianinochi xalqaro tanlovda birinchi o'rinni egallab, hakamlarning e'tirofiga sazovor bo'ldi. | iste'dodli yosh pianinochi xalqaro tanlovda birinchi o'rinni egallab, hakamlarning e'tirofiga sazovor bo'ldi. |
| 35 | tse_c02_tutuq_035 | Suvni tejab iste'mol qilish har bir oilaning mas'uliyati ekanini unutmaslik kerak. | suvni tejab iste'mol qilish har bir oilaning mas'uliyati ekanini unutmaslik kerak. |
| 36 | tse_c02_tutuq_036 | Zamonaviy samolyotlar tufayli qit'alar orasidagi sayohat sur'ati bir necha barobar oshdi. | zamonaviy samolyotlar tufayli qit'alar orasidagi sayohat sur'ati bir necha barobar oshdi. |
| 37 | tse_c02_tutuq_037 | Mahallamizdagi to'yda san'atkorlar qo'shiq aytib, mehmonlarga a'lo kayfiyat ulashdi. | mahallamizdagi to'yda san'atkorlar qo'shiq aytib, mehmonlarga a'lo kayfiyat ulashdi. |
| 38 | tse_c02_tutuq_038 | Bu ta'birni birinchi marta eshitishim, uning ma'nosini tushuntirib bera olasizmi? | bu ta'birni birinchi marta eshitishim, uning ma'nosini tushuntirib bera olasizmi? |
| 39 | tse_c02_tutuq_039 | Iqtisodchilar narxlar o'sishining iste'molchilarga ta'sirini o'rganishmoqda. | iqtisodchilar narxlar o'sishining iste'molchilarga ta'sirini o'rganishmoqda. |
| 40 | tse_c02_tutuq_040 | Toshkent metrosining bekatlari me'morchilik san'atining namunasi sifatida tanilgan. | toshkent metrosining bekatlari me'morchilik san'atining namunasi sifatida tanilgan. |
| 41 | tse_c02_tutuq_041 | Qadimgi Misr ehromlari dunyo mo''jizalaridan biri sifatida e'tirof etilgan va ularni qurgan me'morlar mahorati hamon hayratlanarli. | qadimgi misr ehromlari dunyo mo'jizalaridan biri sifatida e'tirof etilgan va ularni qurgan me'morlar mahorati hamon hayratlanarli. |
| 42 | tse_c02_tutuq_042 | Ma'rifatparvar bobolarimiz yangi usuldagi maktablar ochib, xalq ta'limiga katta hissa qo'shgan. | ma'rifatparvar bobolarimiz yangi usuldagi maktablar ochib, xalq ta'limiga katta hissa qo'shgan. |
| 43 | tse_c02_tutuq_043 | Shifokorlar fikricha, ma'danli suv ba'zi me'da kasalliklarida foydali bo'lishi mumkin. | shifokorlar fikricha, ma'danli suv ba'zi me'da kasalliklarida foydali bo'lishi mumkin. |
| 44 | tse_c02_tutuq_044 | Sahnaga chiqib she'r o'qishga jur'at qilganimda, qo'llarim titrab ketdi. | sahnaga chiqib she'r o'qishga jur'at qilganimda, qo'llarim titrab ketdi. |
| 45 | tse_c02_tutuq_045 | Dugonasi va'dasida turmagani uchun singlim kun bo'yi ma'yus yurdi. | dugonasi va'dasida turmagani uchun singlim kun bo'yi ma'yus yurdi. |
| 46 | tse_c02_tutuq_046 | Rassom kechki quyosh shu'lalarini asarida shunday aks ettirganki, uni ta'riflashga so'z topish qiyin. | rassom kechki quyosh shu'lalarini asarida shunday aks ettirganki, uni ta'riflashga so'z topish qiyin. |
| 47 | tse_c02_tutuq_047 | Vokzalda poyezd kechikishi e'lon qilingach, yo'lovchilar ma'lumot oynasi oldiga to'planishdi. | vokzalda poyezd kechikishi e'lon qilingach, yo'lovchilar ma'lumot oynasi oldiga to'planishdi. |
| 48 | tse_c02_tutuq_048 | Oshpaz palovning ta'mini yaxshilash uchun ba'zan ziravorlar miqdorini o'zgartirib ko'radi. | oshpaz palovning ta'mini yaxshilash uchun ba'zan ziravorlar miqdorini o'zgartirib ko'radi. |
| 49 | tse_c02_tutuq_049 \* | Cho'qqiga chiqish uchun qilgan sa'y-harakatlarimiz kuchli shamol ta'sirida natija bermadi. | cho'qqiga chiqish uchun qilgan sa'y-harakatlarimiz kuchli shamol ta'sirida natija bermadi. |
| 50 | tse_c02_tutuq_050 | Iste'dodli yoshlar tanlovi g'oliblariga esdalik in'omlari topshirildi. | iste'dodli yoshlar tanlovi g'oliblariga esdalik in'omlari topshirildi. |
| 51 | tse_c02_tutuq_051 | Agar sizga ma'qul bo'lsa, ertaga a'zolar yig'ilishini soat to'qqizga belgilaymiz. | agar sizga ma'qul bo'lsa, ertaga a'zolar yig'ilishini soat to'qqizga belgilaymiz. |
| 52 | tse_c02_tutuq_052 | Yangi uyga olib kelingan mushukcha avvaliga jur'atsiz yurib, har bir burchakni e'tibor bilan hidladi. | yangi uyga olib kelingan mushukcha avvaliga jur'atsiz yurib, har bir burchakni e'tibor bilan hidladi. |
| 53 | tse_c02_tutuq_053 | Buvijonim yoshligida maktabda a'lochi bo'lganini va she'r yozganini faxr bilan aytib beradi. | buvijonim yoshligida maktabda a'lochi bo'lganini va she'r yozganini faxr bilan aytib beradi. |
| 54 | tse_c02_tutuq_054 | Kichkina qishloqdan chiqqan iste'dodli kurashchi jahon chempionatidagi g'alabasi bilan xalqning e'zoziga sazovor bo'ldi. | kichkina qishloqdan chiqqan iste'dodli kurashchi jahon chempionatidagi g'alabasi bilan xalqning e'zoziga sazovor bo'ldi. |
| 55 | tse_c02_tutuq_055 | Yaponiyada ta'zim qilib salomlashish hurmat belgisi ekani hammaga ma'lum. | yaponiyada ta'zim qilib salomlashish hurmat belgisi ekani hammaga ma'lum. |
| 56 | tse_c02_tutuq_056 | Kuchli sel ko'prikni shikastlagach, yo'l xizmati xodimlari uni bir hafta ichida ta'mirlashga va'da berishdi. | kuchli sel ko'prikni shikastlagach, yo'l xizmati xodimlari uni bir hafta ichida ta'mirlashga va'da berishdi. |
| 57 | tse_c02_tutuq_057 | Bu shoirning she'riyatida ona tabiat go'zalligi va inson ma'naviyati ulug'lanadi. | bu shoirning she'riyatida ona tabiat go'zalligi va inson ma'naviyati ulug'lanadi. |
| 58 | tse_c02_tutuq_058 | Navro'z bayramida sumalak pishirish an'anasi avloddan avlodga o'tib, katta ma'naviy qadriyatga aylangan. | navro'z bayramida sumalak pishirish an'anasi avloddan avlodga o'tib, katta ma'naviy qadriyatga aylangan. |
| 59 | tse_c02_tutuq_059 | Uning ma'yus chehrasini ko'rib, nima bo'lganini so'rashga jur'at etmadim. | uning ma'yus chehrasini ko'rib, nima bo'lganini so'rashga jur'at etmadim. |
| 60 | tse_c02_tutuq_060 | Arxeologlar Termiz yaqinidagi qadimiy ma'bad qoldiqlarini o'rganib, o'sha davr hayoti haqida yangi ma'lumotlar olishdi. | arxeologlar termiz yaqinidagi qadimiy ma'bad qoldiqlarini o'rganib, o'sha davr hayoti haqida yangi ma'lumotlar olishdi. |
| 61 | tse_c02_tutuq_061 | Haqiqiy oshpaz ziravorlar taomga qanday ta'm berishini his qilish san'atini yillar davomida o'rganadi. | haqiqiy oshpaz ziravorlar taomga qanday ta'm berishini his qilish san'atini yillar davomida o'rganadi. |
| 62 | tse_c02_tutuq_062 | Stomatologlar shirinliklarni ko'p iste'mol qilish tish sog'lig'iga salbiy ta'sir ko'rsatishini ta'kidlaydi. | stomatologlar shirinliklarni ko'p iste'mol qilish tish sog'lig'iga salbiy ta'sir ko'rsatishini ta'kidlaydi. |
| 63 | tse_c02_tutuq_063 | Ukam o'zi yozgan birinchi she'rni o'qib berganda, undagi kuz tasviri menga juda ta'sirli tuyuldi. | ukam o'zi yozgan birinchi she'rni o'qib berganda, undagi kuz tasviri menga juda ta'sirli tuyuldi. |
| 64 | tse_c02_tutuq_064 | Jamoa sardori final o'yinida katta jur'at ko'rsatib, o'z sa'y-harakati bilan butun guruhni ruhlantirdi. | jamoa sardori final o'yinida katta jur'at ko'rsatib, o'z sa'y-harakati bilan butun guruhni ruhlantirdi. |
| 65 | tse_c02_tutuq_065 | O'quvchilar fan olimpiadasida maktab sha'nini munosib himoya qilib, a'lo natijalarga erishdi. | o'quvchilar fan olimpiadasida maktab sha'nini munosib himoya qilib, a'lo natijalarga erishdi. |
| 66 | tse_c02_tutuq_066 | Dasturchilar yangi tizimning ishlash sur'atini oshirish uchun sun'iy intellekt usullarini sinab ko'rishdi. | dasturchilar yangi tizimning ishlash sur'atini oshirish uchun sun'iy intellekt usullarini sinab ko'rishdi. |
| 67 | tse_c02_tutuq_067 | Bozorda qovun tanlayotganda ba'zi xaridorlar uning ta'mini bilish uchun bir tilim kesib berishni so'raydi. | bozorda qovun tanlayotganda ba'zi xaridorlar uning ta'mini bilish uchun bir tilim kesib berishni so'raydi. |
| 68 | tse_c02_tutuq_068 | Gid Ulug'bek madrasasi peshtoqidagi naqshlarning ma'nosini tushuntirib, me'morlarning mahoratini ta'riflab berdi. | gid ulug'bek madrasasi peshtoqidagi naqshlarning ma'nosini tushuntirib, me'morlarning mahoratini ta'riflab berdi. |
| 69 | tse_c02_tutuq_069 | Buxorodagi Ark qal'asi shaharning eng qadimiy me'moriy yodgorliklaridan biri hisoblanadi. | buxorodagi ark qal'asi shaharning eng qadimiy me'moriy yodgorliklaridan biri hisoblanadi. |
| 70 | tse_c02_tutuq_070 \* | Shaxmat musobaqasida o'n ikki yoshli ishtirokchi o'z iste'dodi va qat'iyati bilan tajribali raqibini mag'lub etdi. | shaxmat musobaqasida o'n ikki yoshli ishtirokchi o'z iste'dodi va qat'iyati bilan tajribali raqibini mag'lub etdi. |
| 71 | tse_c02_tutuq_071 | Bahorda adirlarda lola va na'matak gullaganda, tabiat go'zalligi har qanday rassomning e'tiborini tortadi. | bahorda adirlarda lola va na'matak gullaganda, tabiat go'zalligi har qanday rassomning e'tiborini tortadi. |
| 72 | tse_c02_tutuq_072 \* | Fiziklar yorug'lik tezligiga yaqin sur'atda harakatlanuvchi zarrachalar haqida yangi ma'lumotlar olishdi. | fiziklar yorug'lik tezligiga yaqin sur'atda harakatlanuvchi zarrachalar haqida yangi ma'lumotlar olishdi. |
| 73 | tse_c02_tutuq_073 | Baxshilar an'anaviy dostonlarni do'mbira jo'rligida kuylab, tinglovchilarga katta ma'naviy zavq bag'ishlaydi. | baxshilar an'anaviy dostonlarni do'mbira jo'rligida kuylab, tinglovchilarga katta ma'naviy zavq bag'ishlaydi. |
| 74 | tse_c02_tutuq_074 | Rishton kulollari ota-bobolardan qolgan an'analarni davom ettirib, kulolchilik san'atini rivojlantirmoqda. | rishton kulollari ota-bobolardan qolgan an'analarni davom ettirib, kulolchilik san'atini rivojlantirmoqda. |
| 75 | tse_c02_tutuq_075 | Marg'ilonlik ustalarning atlas to'qish san'ati xalqaro miqyosda e'tirof etilgan. | marg'ilonlik ustalarning atlas to'qish san'ati xalqaro miqyosda e'tirof etilgan. |
| 76 | tse_c02_tutuq_076 | Uyimiz kiraverishida ertaga suv o'chirilishi haqida e'lon osilgan, unda mas'ul ustaning telefon raqami ham bor. | uyimiz kiraverishida ertaga suv o'chirilishi haqida e'lon osilgan, unda mas'ul ustaning telefon raqami ham bor. |
| 77 | tse_c02_tutuq_077 | Bu she'rning ma'nosi juda chuqur ekan, uni qaysi shoir yozganini bilasizmi? | bu she'rning ma'nosi juda chuqur ekan, uni qaysi shoir yozganini bilasizmi? |
| 78 | tse_c02_tutuq_078 | Jamoa ketma-ket mag'lubiyatga uchragach, murabbiy iste'foga chiqishini e'lon qildi. | jamoa ketma-ket mag'lubiyatga uchragach, murabbiy iste'foga chiqishini e'lon qildi. |
| 79 | tse_c02_tutuq_079 | Bu jurnal yosh olimlar tomonidan ta'sis etilgan bo'lib, unda ilmiy-ommabop maqolalar e'lon qilinadi. | bu jurnal yosh olimlar tomonidan ta'sis etilgan bo'lib, unda ilmiy-ommabop maqolalar e'lon qilinadi. |
| 80 | tse_c02_tutuq_080 | Tilshunoslar Qur'onning turli davrlarda qilingan o'zbekcha tarjimalarini qiyosiy o'rganib, ulardagi ma'no farqlarini tahlil qilishmoqda. | tilshunoslar qur'onning turli davrlarda qilingan o'zbekcha tarjimalarini qiyosiy o'rganib, ulardagi ma'no farqlarini tahlil qilishmoqda. |
| 81 | tse_c02_tutuq_081 | Akam mening ta'nalarimga e'tibor bermay, ishini davom ettiraverdi. | akam mening ta'nalarimga e'tibor bermay, ishini davom ettiraverdi. |
| 82 | tse_c02_tutuq_082 | Muxlislarning shodlik na'ralari stadionni larzaga keltirib, o'yinchilarning jur'atini oshirdi. | muxlislarning shodlik na'ralari stadionni larzaga keltirib, o'yinchilarning jur'atini oshirdi. |
| 83 | tse_c02_tutuq_083 | Yozgi ta'tilni tog'da o'tkazishni ma'qul ko'rasizmi yoki dengiz bo'yida? | yozgi ta'tilni tog'da o'tkazishni ma'qul ko'rasizmi yoki dengiz bo'yida? |
| 84 | tse_c02_tutuq_084 | Ekologlar aholini plastik paketlardan voz kechishga da'vat etib, ularning tabiatga ta'sirini tushuntirishdi. | ekologlar aholini plastik paketlardan voz kechishga da'vat etib, ularning tabiatga ta'sirini tushuntirishdi. |
| 85 | tse_c02_tutuq_085 | Toshkent mash'um zilziladan keyin qayta qurilib, shaharning me'moriy qiyofasi butunlay o'zgardi. | toshkent mash'um zilziladan keyin qayta qurilib, shaharning me'moriy qiyofasi butunlay o'zgardi. |
| 86 | tse_c02_tutuq_086 | Yangi ta'mirlangan mo''jaz uyimizning har bir burchagi onamning mehri va e'tibori bilan bezatilgan. | yangi ta'mirlangan mo'jaz uyimizning har bir burchagi onamning mehri va e'tibori bilan bezatilgan. |
| 87 | tse_c02_tutuq_087 \* | Ob-havodan qat'i nazar, bobom har kuni ertalab bog'da sayr qilib, gullarning holatiga e'tibor beradi. | ob-havodan qat'i nazar, bobom har kuni ertalab bog'da sayr qilib, gullarning holatiga e'tibor beradi. |
| 88 | tse_c02_tutuq_088 | Ma'lumki, Oy Yerning yagona tabiiy yo'ldoshi, ammo sayyoramiz atrofida minglab sun'iy yo'ldoshlar aylanmoqda. | ma'lumki, oy yerning yagona tabiiy yo'ldoshi, ammo sayyoramiz atrofida minglab sun'iy yo'ldoshlar aylanmoqda. |
| 89 | tse_c02_tutuq_089 | Ertalabki yomg'ir hammaning ta'bini xira qilgan bo'lsa-da, peshinga kelib havo ochilib, kayfiyatimiz a'lo bo'ldi. | ertalabki yomg'ir hammaning ta'bini xira qilgan bo'lsa-da, peshinga kelib havo ochilib, kayfiyatimiz a'lo bo'ldi. |
| 90 | tse_c02_tutuq_090 | Gid muzeyda suratga olish qat'iyan man etilganini ta'kidladi. | gid muzeyda suratga olish qat'iyan man etilganini ta'kidladi. |
| 91 | tse_c02_tutuq_091 | O'zbek oilalarida keksalarni e'zozlash an'anasi asrlar davomida saqlanib kelmoqda. | o'zbek oilalarida keksalarni e'zozlash an'anasi asrlar davomida saqlanib kelmoqda. |
| 92 | tse_c02_tutuq_092 | Ra'no bilan Ma'mura bolalikdan qadrdon dugonalar bo'lib, bir maktabda ta'lim olishgan. | ra'no bilan ma'mura bolalikdan qadrdon dugonalar bo'lib, bir maktabda ta'lim olishgan. |
| 93 | tse_c02_tutuq_093 | Tandirda pishgan somsaning ta'mi gaz pechida pishganidan ancha farq qiladi, buni ko'pchilik e'tirof etadi. | tandirda pishgan somsaning ta'mi gaz pechida pishganidan ancha farq qiladi, buni ko'pchilik e'tirof etadi. |
| 94 | tse_c02_tutuq_094 \* | Ota-onam musiqa to'garagiga qatnash qarorimni ma'qullab, tug'ilgan kunimda menga gitara in'om etishdi. | ota-onam musiqa to'garagiga qatnash qarorimni ma'qullab, tug'ilgan kunimda menga gitara in'om etishdi. |
| 95 | tse_c02_tutuq_095 | San'at insonga ma'naviy ozuqa beradi. | san'at insonga ma'naviy ozuqa beradi. |
| 96 | tse_c02_tutuq_096 | Da'vogar sudda o'z da'vosini isbotlay oldi. | da'vogar sudda o'z da'vosini isbotlay oldi. |
| 97 | tse_c02_tutuq_097 | Mas'uliyatni bo'yinga olish jur'at talab qiladi. | mas'uliyatni bo'yinga olish jur'at talab qiladi. |
| 98 | tse_c02_tutuq_098 | Bobom har kuni kechqurun nevaralariga bitta she'r o'qib berishni an'anaga aylantirgan. | bobom har kuni kechqurun nevaralariga bitta she'r o'qib berishni an'anaga aylantirgan. |
| 99 | tse_c02_tutuq_099 | Buvim pishirgan o'rik murabbosining ta'm-mazasi butun mahallaga ma'lum. | buvim pishirgan o'rik murabbosining ta'm-mazasi butun mahallaga ma'lum. |
| 100 | tse_c02_tutuq_100 | Ta'til qachon boshlanishi e'lon qilindimi? | ta'til qachon boshlanishi e'lon qilindimi? |

## 3. ng birikmasi (c03_ng, 100 ta gap)

Har gapda kamida 2 ta ng so'z: so'z oxirida (`tong`, `ming`, bitta harf) yoki so'z ichida `n` + `g` (`dengiz`, `menga`).

| № | id | Gap | text_norm (o'qilishi) |
|---:|---|---|---|
| 1 | tse_c03_ng_001 | Tong otishi bilan qushlarning sayrashi butun bog'ni to'ldirdi. | tong otishi bilan qushlarning sayrashi butun bog'ni to'ldirdi. |
| 2 | tse_c03_ng_002 | Eng yaqin do'sting kimligini qiyin kunlarda bilib olasan. | eng yaqin do'sting kimligini qiyin kunlarda bilib olasan. |
| 3 | tse_c03_ng_003 | Ertalab barvaqt turing, nonushta qiling va darsga kechikmang. | ertalab barvaqt turing, nonushta qiling va darsga kechikmang. |
| 4 | tse_c03_ng_004 | Shahrimizning eng baland binosi o'ttiz qavatdan iborat. | shahrimizning eng baland binosi o'ttiz qavatdan iborat. |
| 5 | tse_c03_ng_005 | Kuzda chinorlarning sarg'aygan barglari xiyobonni eng go'zal manzaraga aylantiradi. | kuzda chinorlarning sarg'aygan barglari xiyobonni eng go'zal manzaraga aylantiradi. |
| 6 | tse_c03_ng_006 | Palov uchun guruchni bir necha marta yuving va iliq suvda ivitib qo'ying. | palov uchun guruchni bir necha marta yuving va iliq suvda ivitib qo'ying. |
| 7 | tse_c03_ng_007 | Bugun havo juda issiq bo'ladi, shuning uchun bosh kiyim kiyib oling. | bugun havo juda issiq bo'ladi, shuning uchun bosh kiyim kiyib oling. |
| 8 | tse_c03_ng_008 | Jamoamizning hujumchisi o'yinning oxirgi daqiqasida gol urdi. | jamoamizning hujumchisi o'yinning oxirgi daqiqasida gol urdi. |
| 9 | tse_c03_ng_009 | Agar telefonning quvvati tugab qolsa, uni darhol zaryadga ulang. | agar telefonning quvvati tugab qolsa, uni darhol zaryadga ulang. |
| 10 | tse_c03_ng_010 | Oyning yorug'ligi aslida Quyosh nurining aksidir. | oyning yorug'ligi aslida quyosh nurining aksidir. |
| 11 | tse_c03_ng_011 | Darslikni o'n beshinchi sahifadan oching va birinchi mashqni yozing. | darslikni o'n beshinchi sahifadan oching va birinchi mashqni yozing. |
| 12 | tse_c03_ng_012 | Mening akam har kuni tong saharda ishga jo'naydi. | mening akam har kuni tong saharda ishga jo'naydi. |
| 13 | tse_c03_ng_013 | Alisher Navoiyning g'azallari hozir ham eng ko'p o'qiladigan she'rlar qatoriga kiradi. | alisher navoiyning g'azallari hozir ham eng ko'p o'qiladigan she'rlar qatoriga kiradi. |
| 14 | tse_c03_ng_014 | Bozordan qaytishda bir bog' ko'kat olib keling, uni unutib qo'ymang. | bozordan qaytishda bir bog' ko'kat olib keling, uni unutib qo'ymang. |
| 15 | tse_c03_ng_015 | Kechasi kuchli shamol turib, hovlining har bir burchagini chang bosdi. | kechasi kuchli shamol turib, hovlining har bir burchagini chang bosdi. |
| 16 | tse_c03_ng_016 | Rahbarning topshirig'ini o'z vaqtida bajarish har bir xodimning burchidir. | rahbarning topshirig'ini o'z vaqtida bajarish har bir xodimning burchidir. |
| 17 | tse_c03_ng_017 | Baland tog'larning cho'qqilaridagi qor yozning o'rtasigacha ham erimaydi. | baland tog'larning cho'qqilaridagi qor yozning o'rtasigacha ham erimaydi. |
| 18 | tse_c03_ng_018 | Musobaqaning eng tezkor yuguruvchisi oltin medalni qo'lga kiritdi. | musobaqaning eng tezkor yuguruvchisi oltin medalni qo'lga kiritdi. |
| 19 | tse_c03_ng_019 | Kompyuterning xotirasi to'lib qolsa, keraksiz fayllarni o'chiring. | kompyuterning xotirasi to'lib qolsa, keraksiz fayllarni o'chiring. |
| 20 | tse_c03_ng_020 | Bu shaharning eng qadimiy bozori qayerda joylashgan? | bu shaharning eng qadimiy bozori qayerda joylashgan? |
| 21 | tse_c03_ng_021 | Poyezdning jo'nashiga o'n daqiqa qoldi, tezroq yuring! | poyezdning jo'nashiga o'n daqiqa qoldi, tezroq yuring! |
| 22 | tse_c03_ng_022 | Onang bilan otang seni kechki ovqatga kutishyapti. | onang bilan otang seni kechki ovqatga kutishyapti. |
| 23 | tse_c03_ng_023 | Toza suvning muzlash nuqtasi nol darajaga teng. | toza suvning muzlash nuqtasi nol darajaga teng. |
| 24 | tse_c03_ng_024 | Bayram kechasi otilgan mushaklarning rang-barang uchqunlari osmonni yoritdi. | bayram kechasi otilgan mushaklarning rang-barang uchqunlari osmonni yoritdi. |
| 25 | tse_c03_ng_025 | Ko'lning tiniq suvida baliqlarning suzib yurgani yaqqol ko'rinadi. | ko'lning tiniq suvida baliqlarning suzib yurgani yaqqol ko'rinadi. |
| 26 | tse_c03_ng_026 | Fermerning aytishicha, bu yil uzum oxirgi o'n yilning eng mo'l hosilini berdi. | fermerning aytishicha, bu yil uzum oxirgi o'n yilning eng mo'l hosilini berdi. |
| 27 | tse_c03_ng_027 | Iltimos, kutubxonada sekinroq gapiring va boshqalarga xalaqit bermang. | iltimos, kutubxonada sekinroq gapiring va boshqalarga xalaqit bermang. |
| 28 | tse_c03_ng_028 | Amir Temurning haykali Toshkentning markazida joylashgan. | amir temurning haykali toshkentning markazida joylashgan. |
| 29 | tse_c03_ng_029 | Shaxmatda raqibning yurishini oldindan ko'ra bilish g'alabaning kalitidir. | shaxmatda raqibning yurishini oldindan ko'ra bilish g'alabaning kalitidir. |
| 30 | tse_c03_ng_030 | Internetning tezligi oshgani sayin videolarning sifati ham yaxshilanadi. | internetning tezligi oshgani sayin videolarning sifati ham yaxshilanadi. |
| 31 | tse_c03_ng_031 | Ertaga tong paytida quyuq tuman tushishi kutilmoqda, haydovchilar, ehtiyot bo'ling! | ertaga tong paytida quyuq tuman tushishi kutilmoqda, haydovchilar, ehtiyot bo'ling! |
| 32 | tse_c03_ng_032 | Qovunning eng shirin navlari Xorazmda yetishtiriladi. | qovunning eng shirin navlari xorazmda yetishtiriladi. |
| 33 | tse_c03_ng_033 | Bobomning bog'ida olma, o'rik va uzumning har xil navlari bor. | bobomning bog'ida olma, o'rik va uzumning har xil navlari bor. |
| 34 | tse_c03_ng_034 \* | Sinfimizning eng yaxshi o'quvchisi viloyat olimpiadasida g'olib chiqdi. | sinfimizning eng yaxshi o'quvchisi viloyat olimpiadasida g'olib chiqdi. |
| 35 | tse_c03_ng_035 | Dutorning mayin ovozi xonaning sukunatini buzdi. | dutorning mayin ovozi xonaning sukunatini buzdi. |
| 36 | tse_c03_ng_036 | Buxoroning tor ko'chalarida adashib qolmaslik uchun xaritaga qarang. | buxoroning tor ko'chalarida adashib qolmaslik uchun xaritaga qarang. |
| 37 | tse_c03_ng_037 | Keling, avval choy iching, keyin gaplashamiz. | keling, avval choy iching, keyin gaplashamiz. |
| 38 | tse_c03_ng_038 | Asalarining umri qisqa bo'lsa-da, uning mehnati beqiyos. | asalarining umri qisqa bo'lsa-da, uning mehnati beqiyos. |
| 39 | tse_c03_ng_039 | Daryoning qirg'og'ida o'sgan tollarning shoxlari suvga egilib turibdi. | daryoning qirg'og'ida o'sgan tollarning shoxlari suvga egilib turibdi. |
| 40 | tse_c03_ng_040 | Kutubxonamizning fondida ikki ming jilddan ortiq noyob qo'lyozma saqlanadi. | kutubxonamizning fondida ikki ming jilddan ortiq noyob qo'lyozma saqlanadi. |
| 41 | tse_c03_ng_041 | Sening fikring qanday, bu rejani amalga oshirsak bo'ladimi? | sening fikring qanday, bu rejani amalga oshirsak bo'ladimi? |
| 42 | tse_c03_ng_042 | Tong shabadasi dalaning salqin havosini xonaga olib kirdi. | tong shabadasi dalaning salqin havosini xonaga olib kirdi. |
| 43 | tse_c03_ng_043 | Shifokorning maslahatiga ko'ra, kunning birinchi yarmida ko'proq suv iching. | shifokorning maslahatiga ko'ra, kunning birinchi yarmida ko'proq suv iching. |
| 44 | tse_c03_ng_044 | Kulolning qo'lida oddiy loy eng nafis ko'zaga aylandi. | kulolning qo'lida oddiy loy eng nafis ko'zaga aylandi. |
| 45 | tse_c03_ng_045 | Bolalarning quvnoq kulgisi butun mahallaning diqqatini tortdi. | bolalarning quvnoq kulgisi butun mahallaning diqqatini tortdi. |
| 46 | tse_c03_ng_046 | Kichik singlim har kuni kechqurun menga maktabda o'rgangan she'rlarini aytib beradi. | kichik singlim har kuni kechqurun menga maktabda o'rgangan she'rlarini aytib beradi. |
| 47 | tse_c03_ng_047 | Yozgi ta'tilda oilamiz bilan dengiz bo'yiga borib, yangi do'stlar orttirdik. | yozgi ta'tilda oilamiz bilan dengiz bo'yiga borib, yangi do'stlar orttirdik. |
| 48 | tse_c03_ng_048 | Ko'nglim sezib turibdi, bugungi imtihon yaxshi o'tadi. | ko'nglim sezib turibdi, bugungi imtihon yaxshi o'tadi. |
| 49 | tse_c03_ng_049 | Tongda yaylovga chiqqan cho'ponlar tungacha suruv yonidan jilishmadi. | tongda yaylovga chiqqan cho'ponlar tungacha suruv yonidan jilishmadi. |
| 50 | tse_c03_ng_050 | Bayram zalini bezash uchun mingta rangli shar sotib olindi. | bayram zalini bezash uchun mingta rangli shar sotib olindi. |
| 51 | tse_c03_ng_051 | Unga ayt, ertangi uchrashuv soat to'qqizga ko'chirildi. | unga ayt, ertangi uchrashuv soat to'qqizga ko'chirildi. |
| 52 | tse_c03_ng_052 | Bunga ishonish qiyin, ammo bu ingichka ko'prik yuz yildan beri buzilmay turibdi. | bunga ishonish qiyin, ammo bu ingichka ko'prik yuz yildan beri buzilmay turibdi. |
| 53 | tse_c03_ng_053 | Bugungi darsda ingliz tilidan yangi so'zlarni yodladik. | bugungi darsda ingliz tilidan yangi so'zlarni yodladik. |
| 54 | tse_c03_ng_054 \* | Namanganga boradigan keyingi avtobus bir soatdan so'ng jo'naydi. | namanganga boradigan keyingi avtobus bir soatdan so'ng jo'naydi. |
| 55 | tse_c03_ng_055 | Tungi yomg'irdan keyin tongda havo juda musaffo bo'lib qoldi. | tungi yomg'irdan keyin tongda havo juda musaffo bo'lib qoldi. |
| 56 | tse_c03_ng_056 | Yangam bayramga atab yangi retsept bo'yicha mazali somsa pishirdi. | yangam bayramga atab yangi retsept bo'yicha mazali somsa pishirdi. |
| 57 | tse_c03_ng_057 | Yengil vazn toifasidagi kurashchimiz finalda raqibini yengib, chempion bo'ldi. | yengil vazn toifasidagi kurashchimiz finalda raqibini yengib, chempion bo'ldi. |
| 58 | tse_c03_ng_058 | Yangi ilovani telefonga yuklab olish bir necha daqiqa vaqt oladi. | yangi ilovani telefonga yuklab olish bir necha daqiqa vaqt oladi. |
| 59 | tse_c03_ng_059 | Onam meni yangi ochilgan do'konga non olib kelishga yubordi. | onam meni yangi ochilgan do'konga non olib kelishga yubordi. |
| 60 | tse_c03_ng_060 | Musiqa to'garagida avval yangi kuyni diqqat bilan tingladik, so'ngra uni birgalikda kuyladik. | musiqa to'garagida avval yangi kuyni diqqat bilan tingladik, so'ngra uni birgalikda kuyladik. |
| 61 | tse_c03_ng_061 | Shanba kuni ko'ngilli yoshlar shahar chetidagi o'rmonga borib, ko'chat o'tqazishdi. | shanba kuni ko'ngilli yoshlar shahar chetidagi o'rmonga borib, ko'chat o'tqazishdi. |
| 62 | tse_c03_ng_062 | Angren shahri ko'mir konlari bilan tanilgan, u Ohangaron daryosi vodiysida joylashgan. | angren shahri ko'mir konlari bilan tanilgan, u ohangaron daryosi vodiysida joylashgan. |
| 63 | tse_c03_ng_063 | Kechqurun hovlida mangal yoqib, yangi qo'shnilarimizni kabobga taklif qildik. | kechqurun hovlida mangal yoqib, yangi qo'shnilarimizni kabobga taklif qildik. |
| 64 | tse_c03_ng_064 | Alyuminiy yengil va zanglamaydigan metall bo'lgani uchun samolyotsozlikda ko'p ishlatiladi. | alyuminiy yengil va zanglamaydigan metall bo'lgani uchun samolyotsozlikda ko'p ishlatiladi. |
| 65 | tse_c03_ng_065 | Bobom yoshligida dengizda ishlagani haqida menga ko'p marta gapirib bergan. | bobom yoshligida dengizda ishlagani haqida menga ko'p marta gapirib bergan. |
| 66 | tse_c03_ng_066 | Bo'limimizga ishga olingan muhandis Angliyada tahsil olgan. | bo'limimizga ishga olingan muhandis angliyada tahsil olgan. |
| 67 | tse_c03_ng_067 | Sinoptiklar bugungi iliq havo uzoq davom etmasligini, keyingi haftada keskin sovuq tushishini aytmoqda. | sinoptiklar bugungi iliq havo uzoq davom etmasligini, keyingi haftada keskin sovuq tushishini aytmoqda. |
| 68 | tse_c03_ng_068 | Tengdoshlarim bilan kutubxonaga borib, yangi kelgan kitoblarni varaqlab chiqdik. | tengdoshlarim bilan kutubxonaga borib, yangi kelgan kitoblarni varaqlab chiqdik. |
| 69 | tse_c03_ng_069 | Bu tenglamani yechish menga ancha qiyin tuyuldi. | bu tenglamani yechish menga ancha qiyin tuyuldi. |
| 70 | tse_c03_ng_070 | Dasturxonga tortilgan ingichka lag'mon mehmonlarga juda yoqdi. | dasturxonga tortilgan ingichka lag'mon mehmonlarga juda yoqdi. |
| 71 | tse_c03_ng_071 | Bu yangi noutbukni sotib olganingizga qancha vaqt bo'ldi? | bu yangi noutbukni sotib olganingizga qancha vaqt bo'ldi? |
| 72 | tse_c03_ng_072 | Singapurga uchadigan samolyot ertaga tongda havoga ko'tariladi. | singapurga uchadigan samolyot ertaga tongda havoga ko'tariladi. |
| 73 | tse_c03_ng_073 | Tarix muzeyida qadimiy kumush tangalar to'plami yangi ko'rgazmaga qo'yildi. | tarix muzeyida qadimiy kumush tangalar to'plami yangi ko'rgazmaga qo'yildi. |
| 74 | tse_c03_ng_074 | Onangizga mendan salom aytib qo'yishingizni so'rayman. | onangizga mendan salom aytib qo'yishingizni so'rayman. |
| 75 | tse_c03_ng_075 | Qayiq qirg'oqqa yaqinlashgach, dengizchilar langar tashlashdi. | qayiq qirg'oqqa yaqinlashgach, dengizchilar langar tashlashdi. |
| 76 | tse_c03_ng_076 | Ingichka ichak juda uzun, shunga qaramay u qorin bo'shlig'ida ixcham joylashgan. | ingichka ichak juda uzun, shunga qaramay u qorin bo'shlig'ida ixcham joylashgan. |
| 77 | tse_c03_ng_077 | Senga aytgan edim-ku, yangi tuflini yomg'irda kiyma, deb! | senga aytgan edim-ku, yangi tuflini yomg'irda kiyma, deb! |
| 78 | tse_c03_ng_078 | Yangi oy paytida tungi osmondagi yulduzlar yanada yorqin ko'rinadi. | yangi oy paytida tungi osmondagi yulduzlar yanada yorqin ko'rinadi. |
| 79 | tse_c03_ng_079 | Keksa duradgor yillar davomida o'rgangan sirlarini yangi shogirdlariga o'rgatmoqda. | keksa duradgor yillar davomida o'rgangan sirlarini yangi shogirdlariga o'rgatmoqda. |
| 80 | tse_c03_ng_080 | Kongo daryosi Angola chegarasi yaqinida Atlantika okeaniga quyiladi. | kongo daryosi angola chegarasi yaqinida atlantika okeaniga quyiladi. |
| 81 | tse_c03_ng_081 | Yangi o'quv yili boshlanganda maktab hovlisi gullar bilan bezatildi. | yangi o'quv yili boshlanganda maktab hovlisi gullar bilan bezatildi. |
| 82 | tse_c03_ng_082 | Juda charchaganingizni ko'rib turibman, ertaga davom ettirsangiz ham bo'ladi. | juda charchaganingizni ko'rib turibman, ertaga davom ettirsangiz ham bo'ladi. |
| 83 | tse_c03_ng_083 | Bahorda adirlar rangli lolalarga burkanadi, yangi unib chiqqan maysalar esa yam-yashil gilamni eslatadi. | bahorda adirlar rangli lolalarga burkanadi, yangi unib chiqqan maysalar esa yam-yashil gilamni eslatadi. |
| 84 | tse_c03_ng_084 | Ukam yengil atletika bilan shug'ullana boshlagach, tengdoshlaridan ancha chaqqon bo'lib qoldi. | ukam yengil atletika bilan shug'ullana boshlagach, tengdoshlaridan ancha chaqqon bo'lib qoldi. |
| 85 | tse_c03_ng_085 | Kechirasiz, menga stadionga qanday borishni tushuntirib bera olasizmi? | kechirasiz, menga stadionga qanday borishni tushuntirib bera olasizmi? |
| 86 | tse_c03_ng_086 | Yangi changyutgich eskisiga qaraganda ancha kam shovqin chiqaradi. | yangi changyutgich eskisiga qaraganda ancha kam shovqin chiqaradi. |
| 87 | tse_c03_ng_087 | Ulug'bek tuzgan yulduzlar jadvali keyingi asrlarda lotin tiliga ham tarjima qilingan. | ulug'bek tuzgan yulduzlar jadvali keyingi asrlarda lotin tiliga ham tarjima qilingan. |
| 88 | tse_c03_ng_088 | Opam yangi tug'ilgan qizchasiga Mohinur deb ism qo'ydi, bu ism menga juda yoqdi. | opam yangi tug'ilgan qizchasiga mohinur deb ism qo'ydi, bu ism menga juda yoqdi. |
| 89 | tse_c03_ng_089 | Har bir kunga oldindan reja tuzib olsangiz, vaqtni tejash ancha osonlashadi. | har bir kunga oldindan reja tuzib olsangiz, vaqtni tejash ancha osonlashadi. |
| 90 | tse_c03_ng_090 | Dangasa mushugimiz kunduzi uxlab, tunga yaqin uyg'onadi. | dangasa mushugimiz kunduzi uxlab, tunga yaqin uyg'onadi. |
| 91 | tse_c03_ng_091 | Singlingni ham uyg'otib qo'y, tong otmasdan yo'lga chiqishimiz kerak. | singlingni ham uyg'otib qo'y, tong otmasdan yo'lga chiqishimiz kerak. |
| 92 | tse_c03_ng_092 | Sizning fikringizcha, yangi bog'ni qayerda barpo etish ma'qul? | sizning fikringizcha, yangi bog'ni qayerda barpo etish ma'qul? |
| 93 | tse_c03_ng_093 | Dengiz bo'yida quyosh botishini kuzatish eng yoqimli mashg'ulotlardan biri. | dengiz bo'yida quyosh botishini kuzatish eng yoqimli mashg'ulotlardan biri. |
| 94 | tse_c03_ng_094 | Har yili minglab sayyohlar Xivaning qadimiy devorlarini ko'rgani keladi. | har yili minglab sayyohlar xivaning qadimiy devorlarini ko'rgani keladi. |
| 95 | tse_c03_ng_095 | Keling, menga yangi uyingizni ko'rsating, juda qiziqib turibman. | keling, menga yangi uyingizni ko'rsating, juda qiziqib turibman. |
| 96 | tse_c03_ng_096 | Tinglang, bu qo'shiqning ohangi menga bolaligimni eslatadi. | tinglang, bu qo'shiqning ohangi menga bolaligimni eslatadi. |
| 97 | tse_c03_ng_097 | Ko'ngling nimani xohlasa, shuni qil, faqat o'qishingni tashlama. | ko'ngling nimani xohlasa, shuni qil, faqat o'qishingni tashlama. |
| 98 | tse_c03_ng_098 | To'g'ri to'rtburchakning kengligi uzunligiga teng bo'lsa, u kvadrat deb ataladi. | to'g'ri to'rtburchakning kengligi uzunligiga teng bo'lsa, u kvadrat deb ataladi. |
| 99 | tse_c03_ng_099 | Yangi yilning birinchi tongida butun oila bilan tog'ga chiqdik. | yangi yilning birinchi tongida butun oila bilan tog'ga chiqdik. |
| 100 | tse_c03_ng_100 | Kechasi dengizning bir maromdagi shovqini menga alladek tuyuldi. | kechasi dengizning bir maromdagi shovqini menga alladek tuyuldi. |

## 4. Urg'u bilan farqlanadigan omograflar (c04_homograph, 50 ta gap)

Juft gaplar: bir xil yozilgan so'z ikki xil ma'no va urg'u bilan. Kontekst urg'uni aniq belgilashi kerak (oxirgi ustunda katta harf bilan urg'uli bo'g'in).

| № | id | Gap | text_norm (o'qilishi) | Omograf (urg'u) |
|---:|---|---|---|---|
| 1 | tse_c04_homograph_001 | Har kuni bitta olma yeyish sog'liq uchun foydali. | har kuni bitta olma yeyish sog'liq uchun foydali. | olma (ol-MA) |
| 2 | tse_c04_homograph_002 | Stol ustidagi qog'ozlarni olma, ular otamning ish hujjatlari. | stol ustidagi qog'ozlarni olma, ular otamning ish hujjatlari. | olma (OL-ma) |
| 3 | tse_c04_homograph_003 | Marg'ilonda to'qiladigan atlas yorqin ranglari bilan butun dunyoga mashhur. | marg'ilonda to'qiladigan atlas yorqin ranglari bilan butun dunyoga mashhur. | atlas (at-LAS) |
| 4 | tse_c04_homograph_004 | Geografiya o'qituvchisi har bir o'quvchiga yangi atlas tarqatdi. | geografiya o'qituvchisi har bir o'quvchiga yangi atlas tarqatdi. | atlas (AT-las) |
| 5 | tse_c04_homograph_005 | Imtihonning birinchi qismi yozma, ikkinchi qismi esa og'zaki tarzda o'tkaziladi. | imtihonning birinchi qismi yozma, ikkinchi qismi esa og'zaki tarzda o'tkaziladi. | yozma (yoz-MA) |
| 6 | tse_c04_homograph_006 | Daftarning muqovasiga hech narsa yozma, uni toza saqla. | daftarning muqovasiga hech narsa yozma, uni toza saqla. | yozma (YOZ-ma) |
| 7 | tse_c04_homograph_007 | Muhandis tayyorlagan bu chizma ko'prikning yon tomondan ko'rinishini aks ettiradi. | muhandis tayyorlagan bu chizma ko'prikning yon tomondan ko'rinishini aks ettiradi. | chizma (chiz-MA) |
| 8 | tse_c04_homograph_008 | Devorga qalam bilan chizma, keyin uni o'chirib bo'lmaydi. | devorga qalam bilan chizma, keyin uni o'chirib bo'lmaydi. | chizma (CHIZ-ma) |
| 9 | tse_c04_homograph_009 | Arizani bosma harflar bilan to'ldirish so'raladi. | arizani bosma harflar bilan to'ldirish so'raladi. | bosma (bos-MA) |
| 10 | tse_c04_homograph_010 | Liftdagi qizil tugmani bekorga bosma. | liftdagi qizil tugmani bekorga bosma. | bosma (BOS-ma) |
| 11 | tse_c04_homograph_011 | Daftaringizga uzunligi besh santimetr bo'lgan kesma chizing. | daftaringizga uzunligi besh santimetr bo'lgan kesma chizing. | kesma (kes-MA) |
| 12 | tse_c04_homograph_012 | Non hali juda issiq, uni hozircha kesma. | non hali juda issiq, uni hozircha kesma. | kesma (KES-ma) |
| 13 | tse_c04_homograph_013 | O'zbekiston zamini oltin, mis va tabiiy gaz kabi qazma boyliklarga boy. | o'zbekiston zamini oltin, mis va tabiiy gaz kabi qazma boyliklarga boy. | qazma (qaz-MA) |
| 14 | tse_c04_homograph_014 | Daraxt tagini chuqur qazma, ildizlari shikastlanishi mumkin. | daraxt tagini chuqur qazma, ildizlari shikastlanishi mumkin. | qazma (QAZ-ma) |
| 15 | tse_c04_homograph_015 | Markaziy bank zaxirasining bir qismini quyma oltin tashkil etadi. | markaziy bank zaxirasining bir qismini quyma oltin tashkil etadi. | quyma (quy-MA) |
| 16 | tse_c04_homograph_016 | Qaynoq suvni sovuq choynakka birdaniga quyma, avval uni iliq suv bilan chayib ol. | qaynoq suvni sovuq choynakka birdaniga quyma, avval uni iliq suv bilan chayib ol. | quyma (QUY-ma) |
| 17 | tse_c04_homograph_017 | Yozuv stolidagi yuqori tortma kalit bilan qulflanadi. | yozuv stolidagi yuqori tortma kalit bilan qulflanadi. | tortma (tort-MA) |
| 18 | tse_c04_homograph_018 | Mushukning dumidan tortma, u tirnab oladi. | mushukning dumidan tortma, u tirnab oladi. | tortma (TORT-ma) |
| 19 | tse_c04_homograph_019 | Futbol bo'yicha milliy terma jamoamiz navbatdagi o'yinga Toshkentda tayyorlanmoqda. | futbol bo'yicha milliy terma jamoamiz navbatdagi o'yinga toshkentda tayyorlanmoqda. | terma (ter-MA) |
| 20 | tse_c04_homograph_020 | Parkdagi gullarni terma, ular hamma uchun o'stirilgan. | parkdagi gullarni terma, ular hamma uchun o'stirilgan. | terma (TER-ma) |
| 21 | tse_c04_homograph_021 | Buvim har hafta uyda mazali suzma tayyorlaydi. | buvim har hafta uyda mazali suzma tayyorlaydi. | suzma (suz-MA) |
| 22 | tse_c04_homograph_022 | Agar suv sovuq bo'lsa, ko'lning chuqur joyida yolg'iz suzma. | agar suv sovuq bo'lsa, ko'lning chuqur joyida yolg'iz suzma. | suzma (SUZ-ma) |
| 23 | tse_c04_homograph_023 | Isitma ko'pincha shamollashning dastlabki belgilaridan biri hisoblanadi. | isitma ko'pincha shamollashning dastlabki belgilaridan biri hisoblanadi. | isitma (i-sit-MA) |
| 24 | tse_c04_homograph_024 | Sutni qaytadan isitma, u hali ham iliq. | sutni qaytadan isitma, u hali ham iliq. | isitma (i-SIT-ma) |
| 25 | tse_c04_homograph_025 | Ertaga tushlikka qovurma lag'mon tayyorlamoqchimiz. | ertaga tushlikka qovurma lag'mon tayyorlamoqchimiz. | qovurma (qo-vur-MA) |
| 26 | tse_c04_homograph_026 | Piyozni qorayguncha qovurma, taomning ta'mi achchiq bo'lib qoladi. | piyozni qorayguncha qovurma, taomning ta'mi achchiq bo'lib qoladi. | qovurma (qo-VUR-ma) |
| 27 | tse_c04_homograph_027 | Kuzda sabzavotlardan tayyorlangan dimlama ayniqsa mazali bo'ladi. | kuzda sabzavotlardan tayyorlangan dimlama ayniqsa mazali bo'ladi. | dimlama (dim-la-MA) |
| 28 | tse_c04_homograph_028 | Oshni hozir dimlama, guruch hali suvni to'liq tortmagan. | oshni hozir dimlama, guruch hali suvni to'liq tortmagan. | dimlama (dim-LA-ma) |
| 29 | tse_c04_homograph_029 | Yangi jadvalda o'qituvchilar uchun haftalik yuklama biroz kamaytirildi. | yangi jadvalda o'qituvchilar uchun haftalik yuklama biroz kamaytirildi. | yuklama (yuk-la-MA) |
| 30 | tse_c04_homograph_030 | Qutilarni mashinaga yuklama, avval ro'yxatni tekshirib chiqaylik. | qutilarni mashinaga yuklama, avval ro'yxatni tekshirib chiqaylik. | yuklama (yuk-LA-ma) |
| 31 | tse_c04_homograph_031 | Inson tanasidagi har bir to'qima ko'plab hujayralardan tashkil topgan. | inson tanasidagi har bir to'qima ko'plab hujayralardan tashkil topgan. | to'qima (to'-qi-MA) |
| 32 | tse_c04_homograph_032 | Bu ipdan sharf to'qima, u juda tez uziladi. | bu ipdan sharf to'qima, u juda tez uziladi. | to'qima (to'-QI-ma) |
| 33 | tse_c04_homograph_033 \* | Mehmonxona zalidagi yasama gullar xuddi haqiqiysidek ko'rinadi. | mehmonxona zalidagi yasama gullar xuddi haqiqiysidek ko'rinadi. | yasama (ya-sa-MA) |
| 34 | tse_c04_homograph_034 | Dars paytida qog'ozdan samolyot yasama. | dars paytida qog'ozdan samolyot yasama. | yasama (ya-SA-ma) |
| 35 | tse_c04_homograph_035 | Ko'prik ta'mirlanayotgani uchun haydovchilar aylanma yo'ldan foydalanmoqda. | ko'prik ta'mirlanayotgani uchun haydovchilar aylanma yo'ldan foydalanmoqda. | aylanma (ay-lan-MA) |
| 36 | tse_c04_homograph_036 | Qorong'i tushganda ko'chada uzoq aylanma, uyga vaqtida qayt. | qorong'i tushganda ko'chada uzoq aylanma, uyga vaqtida qayt. | aylanma (ay-LAN-ma) |
| 37 | tse_c04_homograph_037 | Har bir qisqartma lug'atning oxirida alohida izohlab berilgan. | har bir qisqartma lug'atning oxirida alohida izohlab berilgan. | qisqartma (qis-qart-MA) |
| 38 | tse_c04_homograph_038 | Hikoyani qisqartma, eng qiziq joyi oxirida. | hikoyani qisqartma, eng qiziq joyi oxirida. | qisqartma (qis-QART-ma) |
| 39 | tse_c04_homograph_039 | Ko'chirma gap odatda qo'shtirnoq ichida yoziladi. | ko'chirma gap odatda qo'shtirnoq ichida yoziladi. | ko'chirma (ko'-chir-MA) |
| 40 | tse_c04_homograph_040 | Uyga vazifani do'stingning daftaridan ko'chirma, o'zing bajar. | uyga vazifani do'stingning daftaridan ko'chirma, o'zing bajar. | ko'chirma (ko'-CHIR-ma) |
| 41 | tse_c04_homograph_041 | Maqol va matallarda so'zlar ko'pincha ko'chma ma'noda qo'llaniladi. | maqol va matallarda so'zlar ko'pincha ko'chma ma'noda qo'llaniladi. | ko'chma (ko'ch-MA) |
| 42 | tse_c04_homograph_042 | Bu yil boshqa shaharga ko'chma, avval o'qishingni tugat. | bu yil boshqa shaharga ko'chma, avval o'qishingni tugat. | ko'chma (KO'CH-ma) |
| 43 | tse_c04_homograph_043 | Toshkentda xorijiy sarmoya bilan yangi qo'shma korxona ochildi. | toshkentda xorijiy sarmoya bilan yangi qo'shma korxona ochildi. | qo'shma (qo'sh-MA) |
| 44 | tse_c04_homograph_044 | Salatga ortiqcha tuz qo'shma, bolalar sho'r taomni yoqtirmaydi. | salatga ortiqcha tuz qo'shma, bolalar sho'r taomni yoqtirmaydi. | qo'shma (QO'SH-ma) |
| 45 | tse_c04_homograph_045 | Qadimiy Xiva eshiklaridagi o'yma naqshlar ustalarning yuksak mahoratidan dalolat beradi. | qadimiy xiva eshiklaridagi o'yma naqshlar ustalarning yuksak mahoratidan dalolat beradi. | o'yma (o'y-MA) |
| 46 | tse_c04_homograph_046 | Hech qachon daraxt po'stlog'iga ismingni o'yma. | hech qachon daraxt po'stlog'iga ismingni o'yma. | o'yma (O'Y-ma) |
| 47 | tse_c04_homograph_047 | Yuk mashinasiga ulangan tirkama paxta bilan to'la edi. | yuk mashinasiga ulangan tirkama paxta bilan to'la edi. | tirkama (tir-ka-MA) |
| 48 | tse_c04_homograph_048 | Aravani traktorga tirkama, uning g'ildiragi teshilgan. | aravani traktorga tirkama, uning g'ildiragi teshilgan. | tirkama (tir-KA-ma) |
| 49 | tse_c04_homograph_049 | Qadimda ayollar qoshlariga o'sma, ko'zlariga esa surma qo'yishgan. | qadimda ayollar qoshlariga o'sma, ko'zlariga esa surma qo'yishgan. | surma (sur-MA) |
| 50 | tse_c04_homograph_050 | Divanni devorga juda yaqin surma, orqasida rozetka bor. | divanni devorga juda yaqin surma, orqasida rozetka bor. | surma (SUR-ma) |

## 5. Savol va darak gaplar (intonatsiya) (c05_intonation, 80 ta gap)

Juft gaplar: bittasi savol (`?` bilan), bittasi darak gap; mavzusi bir xil.

| № | id | Gap | text_norm (o'qilishi) | Juft |
|---:|---|---|---|---|
| 1 | tse_c05_intonation_001 | Siz ertaga ertalab Samarqandga jo'naysizmi? | siz ertaga ertalab samarqandga jo'naysizmi? | c5_01, savol |
| 2 | tse_c05_intonation_002 | Men ertaga ertalab do'stlarim bilan Samarqandga jo'nayman. | men ertaga ertalab do'stlarim bilan samarqandga jo'nayman. | c5_01, darak |
| 3 | tse_c05_intonation_003 | Bugun kechqurun kuchli yomg'ir yog'adimi? | bugun kechqurun kuchli yomg'ir yog'adimi? | c5_02, savol |
| 4 | tse_c05_intonation_004 | Ob-havo ma'lumotlariga ko'ra, bugun kechqurun kuchli yomg'ir yog'adi. | ob-havo ma'lumotlariga ko'ra, bugun kechqurun kuchli yomg'ir yog'adi. | c5_02, darak |
| 5 | tse_c05_intonation_005 | Bolalar, uy vazifasini hammangiz bajardingizmi? | bolalar, uy vazifasini hammangiz bajardingizmi? | c5_03, savol |
| 6 | tse_c05_intonation_006 | Uy vazifasini hammamiz kecha kechqurun bajarib qo'ydik. | uy vazifasini hammamiz kecha kechqurun bajarib qo'ydik. | c5_03, darak |
| 7 | tse_c05_intonation_007 | Muzlatgichda sut bilan qatiq qoldimi? | muzlatgichda sut bilan qatiq qoldimi? | c5_04, savol |
| 8 | tse_c05_intonation_008 | Muzlatgichda bir shisha sut bilan ozgina qatiq qoldi. | muzlatgichda bir shisha sut bilan ozgina qatiq qoldi. | c5_04, darak |
| 9 | tse_c05_intonation_009 | Buvingiz bu yil yozda qishloqdan mehmonga keladimi? | buvingiz bu yil yozda qishloqdan mehmonga keladimi? | c5_05, savol |
| 10 | tse_c05_intonation_010 | Buvim bu yil yozda qishloqdan mehmonga keladi, hammamiz uni sog'inib kutyapmiz. | buvim bu yil yozda qishloqdan mehmonga keladi, hammamiz uni sog'inib kutyapmiz. | c5_05, darak |
| 11 | tse_c05_intonation_011 | Kechagi futbol o'yinida terma jamoamiz g'alaba qozondimi? | kechagi futbol o'yinida terma jamoamiz g'alaba qozondimi? | c5_06, savol |
| 12 | tse_c05_intonation_012 | Kechagi futbol o'yinida terma jamoamiz ikki gol urib g'alaba qozondi. | kechagi futbol o'yinida terma jamoamiz ikki gol urib g'alaba qozondi. | c5_06, darak |
| 13 | tse_c05_intonation_013 | Telefoningizda mobil internet ishlayaptimi? | telefoningizda mobil internet ishlayaptimi? | c5_07, savol |
| 14 | tse_c05_intonation_014 | Telefonimda mobil internet ishlayapti, faqat tezligi biroz past. | telefonimda mobil internet ishlayapti, faqat tezligi biroz past. | c5_07, darak |
| 15 | tse_c05_intonation_015 | Bu daraxtning barglari kuzda sarg'ayib to'kiladimi? | bu daraxtning barglari kuzda sarg'ayib to'kiladimi? | c5_08, savol |
| 16 | tse_c05_intonation_016 | Bu daraxtning barglari kuzda sarg'ayib to'kiladi, bahorda esa yangi barglar chiqadi. | bu daraxtning barglari kuzda sarg'ayib to'kiladi, bahorda esa yangi barglar chiqadi. | c5_08, darak |
| 17 | tse_c05_intonation_017 | Yangi ofisimiz uchinchi qavatdami? | yangi ofisimiz uchinchi qavatdami? | c5_09, savol |
| 18 | tse_c05_intonation_018 | Yangi ofisimiz binoning uchinchi qavatida joylashgan. | yangi ofisimiz binoning uchinchi qavatida joylashgan. | c5_09, darak |
| 19 | tse_c05_intonation_019 | Siz Navoiy teatridagi yangi spektaklni hali ko'rmadingizmi? | siz navoiy teatridagi yangi spektaklni hali ko'rmadingizmi? | c5_10, savol |
| 20 | tse_c05_intonation_020 | Men Navoiy teatridagi yangi spektaklni hali ko'rmadim, keyingi haftaga chipta olaman. | men navoiy teatridagi yangi spektaklni hali ko'rmadim, keyingi haftaga chipta olaman. | c5_10, darak |
| 21 | tse_c05_intonation_021 | Dorixona yakshanba kuni ham ochiq bo'ladimi? | dorixona yakshanba kuni ham ochiq bo'ladimi? | c5_11, savol |
| 22 | tse_c05_intonation_022 | Bizning ko'chadagi dorixona yakshanba kuni ham ochiq bo'ladi. | bizning ko'chadagi dorixona yakshanba kuni ham ochiq bo'ladi. | c5_11, darak |
| 23 | tse_c05_intonation_023 | Toza suv har doim yuz darajada qaynaydimi? | toza suv har doim yuz darajada qaynaydimi? | c5_12, savol |
| 24 | tse_c05_intonation_024 | Toza suv faqat dengiz sathida yuz darajada qaynaydi, baland tog'larda esa pastroq haroratda qaynaydi. | toza suv faqat dengiz sathida yuz darajada qaynaydi, baland tog'larda esa pastroq haroratda qaynaydi. | c5_12, darak |
| 25 | tse_c05_intonation_025 | Shahringizda katta kutubxona bormi? | shahringizda katta kutubxona bormi? | c5_13, savol |
| 26 | tse_c05_intonation_026 | Shahrimizda kitoblari juda ko'p bo'lgan katta kutubxona bor. | shahrimizda kitoblari juda ko'p bo'lgan katta kutubxona bor. | c5_13, darak |
| 27 | tse_c05_intonation_027 | Mushugingiz bugun ertalab ovqatini yedimi? | mushugingiz bugun ertalab ovqatini yedimi? | c5_14, savol |
| 28 | tse_c05_intonation_028 | Mushugim bugun ertalab ovqatini oxirigacha yedi. | mushugim bugun ertalab ovqatini oxirigacha yedi. | c5_14, darak |
| 29 | tse_c05_intonation_029 | Eng yaqin avtobus bekati qayerda joylashgan? | eng yaqin avtobus bekati qayerda joylashgan? | c5_15, savol |
| 30 | tse_c05_intonation_030 | Eng yaqin avtobus bekati bozorning ro'parasida joylashgan. | eng yaqin avtobus bekati bozorning ro'parasida joylashgan. | c5_15, darak |
| 31 | tse_c05_intonation_031 | Siz bolaligingizda qayerda yashagansiz? | siz bolaligingizda qayerda yashagansiz? | c5_16, savol |
| 32 | tse_c05_intonation_032 | Men bolaligimda Farg'ona vodiysidagi kichik bir qishloqda yashaganman. | men bolaligimda farg'ona vodiysidagi kichik bir qishloqda yashaganman. | c5_16, darak |
| 33 | tse_c05_intonation_033 | Bu yil yozgi ta'tilda qayerga borishni rejalashtiryapsiz? | bu yil yozgi ta'tilda qayerga borishni rejalashtiryapsiz? | c5_17, savol |
| 34 | tse_c05_intonation_034 | Bu yil yozgi ta'tilda oilam bilan Chimyon tog'lariga borishni rejalashtiryapman. | bu yil yozgi ta'tilda oilam bilan chimyon tog'lariga borishni rejalashtiryapman. | c5_17, darak |
| 35 | tse_c05_intonation_035 | Navro'z bayrami har yili qachon nishonlanadi? | navro'z bayrami har yili qachon nishonlanadi? | c5_18, savol |
| 36 | tse_c05_intonation_036 \* | Navro'z bayrami har yili bahorda, kecha bilan kunduz tenglashgan kuni nishonlanadi. | navro'z bayrami har yili bahorda, kecha bilan kunduz tenglashgan kuni nishonlanadi. | c5_18, darak |
| 37 | tse_c05_intonation_037 | Shahar bog'idagi bugungi konsert qachon boshlanadi? | shahar bog'idagi bugungi konsert qachon boshlanadi? | c5_19, savol |
| 38 | tse_c05_intonation_038 | Shahar bog'idagi bugungi konsert kechki soat yettida boshlanadi. | shahar bog'idagi bugungi konsert kechki soat yettida boshlanadi. | c5_19, darak |
| 39 | tse_c05_intonation_039 | Siz velosiped minishni qachon o'rgangansiz? | siz velosiped minishni qachon o'rgangansiz? | c5_20, savol |
| 40 | tse_c05_intonation_040 | Men yetti yoshimda akamning yordamida velosiped minishni o'rganganman. | men yetti yoshimda akamning yordamida velosiped minishni o'rganganman. | c5_20, darak |
| 41 | tse_c05_intonation_041 | Bugun tushlikka nima tayyorlaymiz? | bugun tushlikka nima tayyorlaymiz? | c5_21, savol |
| 42 | tse_c05_intonation_042 | Bugun tushlikka mastava bilan pomidor salati tayyorlaymiz. | bugun tushlikka mastava bilan pomidor salati tayyorlaymiz. | c5_21, darak |
| 43 | tse_c05_intonation_043 | O'simliklar o'sishi uchun nima kerak? | o'simliklar o'sishi uchun nima kerak? | c5_22, savol |
| 44 | tse_c05_intonation_044 | O'simliklar o'sishi uchun suv, quyosh nuri va unumdor tuproq kerak. | o'simliklar o'sishi uchun suv, quyosh nuri va unumdor tuproq kerak. | c5_22, darak |
| 45 | tse_c05_intonation_045 | Bu chiroyli rasmni kim chizgan? | bu chiroyli rasmni kim chizgan? | c5_23, savol |
| 46 | tse_c05_intonation_046 | Bu chiroyli rasmni sinfimizdagi eng kichik qizcha chizgan. | bu chiroyli rasmni sinfimizdagi eng kichik qizcha chizgan. | c5_23, darak |
| 47 | tse_c05_intonation_047 | Zahiriddin Muhammad Bobur kim bo'lgan? | zahiriddin muhammad bobur kim bo'lgan? | c5_24, savol |
| 48 | tse_c05_intonation_048 | Zahiriddin Muhammad Bobur mashhur shoir, sarkarda va Boburiylar sulolasining asoschisi bo'lgan. | zahiriddin muhammad bobur mashhur shoir, sarkarda va boburiylar sulolasining asoschisi bo'lgan. | c5_24, darak |
| 49 | tse_c05_intonation_049 | Bu yilgi bitiruv kechasini kim tashkil qiladi? | bu yilgi bitiruv kechasini kim tashkil qiladi? | c5_25, savol |
| 50 | tse_c05_intonation_050 | Bu yilgi bitiruv kechasini ota-onalar qo'mitasi tashkil qiladi. | bu yilgi bitiruv kechasini ota-onalar qo'mitasi tashkil qiladi. | c5_25, darak |
| 51 | tse_c05_intonation_051 | Nega bugun darsga kech qolding? | nega bugun darsga kech qolding? | c5_26, savol |
| 52 | tse_c05_intonation_052 | Bugun avtobus kechikkani uchun darsga kech qoldim. | bugun avtobus kechikkani uchun darsga kech qoldim. | c5_26, darak |
| 53 | tse_c05_intonation_053 | Kuzda qushlar nega issiq o'lkalarga uchib ketadi? | kuzda qushlar nega issiq o'lkalarga uchib ketadi? | c5_27, savol |
| 54 | tse_c05_intonation_054 | Kuzda havo sovib, ozuqa kamaygani uchun qushlar issiq o'lkalarga uchib ketadi. | kuzda havo sovib, ozuqa kamaygani uchun qushlar issiq o'lkalarga uchib ketadi. | c5_27, darak |
| 55 | tse_c05_intonation_055 | Osmon nega ko'k rangda ko'rinadi? | osmon nega ko'k rangda ko'rinadi? | c5_28, savol |
| 56 | tse_c05_intonation_056 | Quyosh nuri havoda sochilgani uchun osmon ko'k rangda ko'rinadi. | quyosh nuri havoda sochilgani uchun osmon ko'k rangda ko'rinadi. | c5_28, darak |
| 57 | tse_c05_intonation_057 | Bozorda bir kilogramm uzum qancha turadi? | bozorda bir kilogramm uzum qancha turadi? | c5_29, savol |
| 58 | tse_c05_intonation_058 | Bugun bozorda bir kilogramm uzum o'n besh ming so'm turadi. | bugun bozorda bir kilogramm uzum o'n besh ming so'm turadi. | c5_29, darak |
| 59 | tse_c05_intonation_059 | Universitetga qanday borsa bo'ladi? | universitetga qanday borsa bo'ladi? | c5_30, savol |
| 60 | tse_c05_intonation_060 | Universitetga metroda borib, bekatdan besh daqiqa piyoda yursa bo'ladi. | universitetga metroda borib, bekatdan besh daqiqa piyoda yursa bo'ladi. | c5_30, darak |
| 61 | tse_c05_intonation_061 | Nonushtada choy ichasizmi yoki qahva? | nonushtada choy ichasizmi yoki qahva? | c5_31, savol |
| 62 | tse_c05_intonation_062 | Nonushtada men odatda qahva emas, ko'k choy ichaman. | nonushtada men odatda qahva emas, ko'k choy ichaman. | c5_31, darak |
| 63 | tse_c05_intonation_063 | Imtihon dushanba kuni bo'ladimi yoki seshanba kuni? | imtihon dushanba kuni bo'ladimi yoki seshanba kuni? | c5_32, savol |
| 64 | tse_c05_intonation_064 | Imtihon dushanba kuni emas, seshanba kuni ertalab bo'ladi. | imtihon dushanba kuni emas, seshanba kuni ertalab bo'ladi. | c5_32, darak |
| 65 | tse_c05_intonation_065 | To'yga avtobusda borasizmi yoki o'z mashinangizda? | to'yga avtobusda borasizmi yoki o'z mashinangizda? | c5_33, savol |
| 66 | tse_c05_intonation_066 | To'yga o'z mashinamizda boramiz, chunki to'yxona shahardan uzoqda. | to'yga o'z mashinamizda boramiz, chunki to'yxona shahardan uzoqda. | c5_33, darak |
| 67 | tse_c05_intonation_067 | O'g'lingiz rasm to'garagiga qatnaydimi yoki shaxmat to'garagiga? | o'g'lingiz rasm to'garagiga qatnaydimi yoki shaxmat to'garagiga? | c5_34, savol |
| 68 | tse_c05_intonation_068 | O'g'lim har hafta shaxmat to'garagiga qatnaydi, rasmni esa uyda chizadi. | o'g'lim har hafta shaxmat to'garagiga qatnaydi, rasmni esa uyda chizadi. | c5_34, darak |
| 69 | tse_c05_intonation_069 | Bu kitob qog'ozda chop etilganmi yoki faqat elektron shaklda? | bu kitob qog'ozda chop etilganmi yoki faqat elektron shaklda? | c5_35, savol |
| 70 | tse_c05_intonation_070 | Bu kitob hozircha qog'ozda chop etilmagan, faqat elektron shaklda bor. | bu kitob hozircha qog'ozda chop etilmagan, faqat elektron shaklda bor. | c5_35, darak |
| 71 | tse_c05_intonation_071 | Yangi uyingiz shahar markazidami yoki chekkasida? | yangi uyingiz shahar markazidami yoki chekkasida? | c5_36, savol |
| 72 | tse_c05_intonation_072 | Yangi uyimiz shahar markazidan uzoqda, tinch bir mahallada joylashgan. | yangi uyimiz shahar markazidan uzoqda, tinch bir mahallada joylashgan. | c5_36, darak |
| 73 | tse_c05_intonation_073 | Mehmonlarga palov damlaymizmi yoki manti pishiramiz? | mehmonlarga palov damlaymizmi yoki manti pishiramiz? | c5_37, savol |
| 74 | tse_c05_intonation_074 | Mehmonlarga manti pishiramiz, chunki kecha palov damlagan edik. | mehmonlarga manti pishiramiz, chunki kecha palov damlagan edik. | c5_37, darak |
| 75 | tse_c05_intonation_075 | Ertangi uchrashuv onlayn o'tadimi yoki yuzma-yuz? | ertangi uchrashuv onlayn o'tadimi yoki yuzma-yuz? | c5_38, savol |
| 76 | tse_c05_intonation_076 | Ertangi uchrashuv yuzma-yuz emas, onlayn tarzda o'tadi. | ertangi uchrashuv yuzma-yuz emas, onlayn tarzda o'tadi. | c5_38, darak |
| 77 | tse_c05_intonation_077 | Kit baliq hisoblanadimi yoki sutemizuvchi? | kit baliq hisoblanadimi yoki sutemizuvchi? | c5_39, savol |
| 78 | tse_c05_intonation_078 | Kit baliq emas, dengizda yashovchi sutemizuvchi hayvon hisoblanadi. | kit baliq emas, dengizda yashovchi sutemizuvchi hayvon hisoblanadi. | c5_39, darak |
| 79 | tse_c05_intonation_079 | Sizga qizil olmadan beraymi yoki yashilidan? | sizga qizil olmadan beraymi yoki yashilidan? | c5_40, savol |
| 80 | tse_c05_intonation_080 | Menga qizil olmadan bering, yashili biroz nordon ekan. | menga qizil olmadan bering, yashili biroz nordon ekan. | c5_40, darak |

## 6. Raqamlar, sanalar, vaqt, foiz, pul (c06_numbers, 100 ta gap)

Raqamlar raqam bilan yozilgan. `text_norm` dagi so'zlar siz ovoz chiqarib o'qiganingizga mos kelishi kerak.

| № | id | Gap | text_norm (o'qilishi) |
|---:|---|---|---|
| 1 | tse_c06_numbers_001 | Navro'z bayrami har yili 21-mart kuni keng nishonlanadi. | navro'z bayrami har yili yigirma birinchi mart kuni keng nishonlanadi. |
| 2 | tse_c06_numbers_002 | Ukam bu yil 5-sinfga o'tdi va yangi fanlarni o'rganishni boshladi. | ukam bu yil beshinchi sinfga o'tdi va yangi fanlarni o'rganishni boshladi. |
| 3 | tse_c06_numbers_003 | Poyezd Toshkentdan soat 6:55 da jo'nab, Samarqandga 9:05 da yetib boradi. | poyezd toshkentdan soat olti ellik beshda jo'nab, samarqandga to'qqiz nol beshda yetib boradi. |
| 4 | tse_c06_numbers_004 | Bayram munosabati bilan do'kondagi barcha kiyimlarga 30% chegirma e'lon qilindi. | bayram munosabati bilan do'kondagi barcha kiyimlarga o'ttiz foiz chegirma e'lon qilindi. |
| 5 | tse_c06_numbers_005 | Bozorda olmaning bir kilosi 12 000 so'mdan sotilmoqda. | bozorda olmaning bir kilosi o'n ikki ming so'mdan sotilmoqda. |
| 6 | tse_c06_numbers_006 \* | Bolaning tana harorati 39 darajaga ko'tarilgani uchun shifokor chaqirildi. | bolaning tana harorati o'ttiz to'qqiz darajaga ko'tarilgani uchun shifokor chaqirildi. |
| 7 | tse_c06_numbers_007 | Bu kitobni o'qib tugatishim uchun 10-15 kun kerak bo'ladi. | bu kitobni o'qib tugatishim uchun o'n-o'n besh kun kerak bo'ladi. |
| 8 | tse_c06_numbers_008 | Amir Temur 1336-yilda Kesh yaqinidagi Xo'ja Ilg'or qishlog'ida tug'ilgan. | amir temur bir ming uch yuz o'ttiz oltinchi yilda kesh yaqinidagi xo'ja ilg'or qishlog'ida tug'ilgan. |
| 9 | tse_c06_numbers_009 | Mirzo Ulug'bek Samarqanddagi mashhur rasadxonani 1420-yillarda qurdirgan. | mirzo ulug'bek samarqanddagi mashhur rasadxonani bir ming to'rt yuz yigirmanchi yillarda qurdirgan. |
| 10 | tse_c06_numbers_010 \* | 2025-2026-o'quv yilida maktabimizning 1-sinflariga 150 nafar bola qabul qilindi. | ikki ming yigirma beshinchi-ikki ming yigirma oltinchi o'quv yilida maktabimizning birinchi sinflariga yuz ellik nafar bola qabul qilindi. |
| 11 | tse_c06_numbers_011 | Jamoamiz final o'yinida raqibini 3-1 hisobida mag'lub etdi. | jamoamiz final o'yinida raqibini uch-bir hisobida mag'lub etdi. |
| 12 | tse_c06_numbers_012 | Bu yilgi bahorgi yarim marafonda 1 500 dan ortiq ishtirokchi 21 kilometr masofaga yugurdi, g'olib esa marraga 1 soat 4 daqiqada yetib keldi. | bu yilgi bahorgi yarim marafonda bir ming besh yuzdan ortiq ishtirokchi yigirma bir kilometr masofaga yugurdi, g'olib esa marraga bir soat to'rt daqiqada yetib keldi. |
| 13 | tse_c06_numbers_013 | Har oyning 10-sanasida xodimlarga ish haqi to'lanadi. | har oyning o'ninchi sanasida xodimlarga ish haqi to'lanadi. |
| 14 | tse_c06_numbers_014 \* | Tanlovga arizalar 2027-yil 15-yanvargacha qabul qilinadi. | tanlovga arizalar ikki ming yigirma yettinchi yil o'n beshinchi yanvargacha qabul qilinadi. |
| 15 | tse_c06_numbers_015 | Uyimiz 9 qavatli binoning 4-qavatida joylashgan. | uyimiz to'qqiz qavatli binoning to'rtinchi qavatida joylashgan. |
| 16 | tse_c06_numbers_016 | Yer Quyosh atrofini taxminan 365 kun 6 soatda to'liq aylanib chiqadi. | yer quyosh atrofini taxminan uch yuz oltmish besh kun olti soatda to'liq aylanib chiqadi. |
| 17 | tse_c06_numbers_017 | Toza suv dengiz sathida 100 darajada qaynaydi. | toza suv dengiz sathida yuz darajada qaynaydi. |
| 18 | tse_c06_numbers_018 | Katta yoshli odam tanasi vaznining qariyb 60%ini suv tashkil qiladi. | katta yoshli odam tanasi vaznining qariyb oltmish foizini suv tashkil qiladi. |
| 19 | tse_c06_numbers_019 | Kutubxona dushanbadan shanbagacha soat 9:00 dan 18:00 gacha ishlaydi. | kutubxona dushanbadan shanbagacha soat to'qqizdan o'n sakkizgacha ishlaydi. |
| 20 | tse_c06_numbers_020 | Men tanlagan noutbukning narxi 750 dollar atrofida ekan. | men tanlagan noutbukning narxi yetti yuz ellik dollar atrofida ekan. |
| 21 | tse_c06_numbers_021 | Qishda Toshkentda havo harorati ba'zan -10 darajagacha pasayadi. | qishda toshkentda havo harorati ba'zan minus o'n darajagacha pasayadi. |
| 22 | tse_c06_numbers_022 | 2026-yilda shahrimizda 3 ta yangi istirohat bog'i barpo etiladi. | ikki ming yigirma oltinchi yilda shahrimizda uchta yangi istirohat bog'i barpo etiladi. |
| 23 | tse_c06_numbers_023 | Bobom 1948-yilning qishida tug'ilgan, hozir u 78 yoshda. | bobom bir ming to'qqiz yuz qirq sakkizinchi yilning qishida tug'ilgan, hozir u yetmish sakkiz yoshda. |
| 24 | tse_c06_numbers_024 | Yozning eng uzun kunida Toshkentda quyosh taxminan 4:50 da chiqib, 19:55 da botadi. | yozning eng uzun kunida toshkentda quyosh taxminan to'rt ellikda chiqib, o'n to'qqiz ellik beshda botadi. |
| 25 | tse_c06_numbers_025 | 2-smena o'quvchilari maktabga soat 13:15 gacha yetib kelishlari kerak. | ikkinchi smena o'quvchilari maktabga soat o'n uch o'n beshgacha yetib kelishlari kerak. |
| 26 | tse_c06_numbers_026 | Imtihon 100 ballik tizimda baholanadi va o'tish uchun kamida 56 ball to'plash kerak. | imtihon yuz ballik tizimda baholanadi va o'tish uchun kamida ellik olti ball to'plash kerak. |
| 27 | tse_c06_numbers_027 | Amudaryoning umumiy uzunligi taxminan 2 540 kilometrga yetadi. | amudaryoning umumiy uzunligi taxminan ikki ming besh yuz qirq kilometrga yetadi. |
| 28 | tse_c06_numbers_028 | 21-asrda raqamli texnologiyalar jadal sur'atlar bilan rivojlanmoqda. | yigirma birinchi asrda raqamli texnologiyalar jadal sur'atlar bilan rivojlanmoqda. |
| 29 | tse_c06_numbers_029 | Samolyot hozir 10 500 metr balandlikda uchib bormoqda. | samolyot hozir o'n ming besh yuz metr balandlikda uchib bormoqda. |
| 30 | tse_c06_numbers_030 | Kursni tamomlagan tinglovchilarning 85%i ishga joylashdi. | kursni tamomlagan tinglovchilarning sakson besh foizi ishga joylashdi. |
| 31 | tse_c06_numbers_031 | Ota-onalar yig'ilishi 3-dekabr, payshanba kuni soat 17:00 da o'tkaziladi. | ota-onalar yig'ilishi uchinchi dekabr, payshanba kuni soat o'n yettida o'tkaziladi. |
| 32 | tse_c06_numbers_032 | Kitob 2019-yilda nashr etilgan bo'lib, 320 sahifadan iborat. | kitob ikki ming o'n to'qqizinchi yilda nashr etilgan bo'lib, uch yuz yigirma sahifadan iborat. |
| 33 | tse_c06_numbers_033 | Buxorodagi bu madrasa 18-19-asrlarda bir necha bor ta'mirlangan. | buxorodagi bu madrasa o'n sakkizinchi-o'n to'qqizinchi asrlarda bir necha bor ta'mirlangan. |
| 34 | tse_c06_numbers_034 | Men har kuni kamida 2 litr suv ichishga harakat qilaman. | men har kuni kamida ikki litr suv ichishga harakat qilaman. |
| 35 | tse_c06_numbers_035 | Xamir uchun 500 g un, 2 ta tuxum va 200 ml iliq sut kerak bo'ladi. | xamir uchun besh yuz gramm un, ikkita tuxum va ikki yuz millilitr iliq sut kerak bo'ladi. |
| 36 | tse_c06_numbers_036 \* | Palov damlash uchun bozordan 2 kg guruch va 1 kg mol go'shti oldik. | palov damlash uchun bozordan ikki kilogramm guruch va bir kilogramm mol go'shti oldik. |
| 37 | tse_c06_numbers_037 | Ustoz darslikning 45-betidagi 3-mashqni uyga vazifa qilib berdi. | ustoz darslikning qirq beshinchi betidagi uchinchi mashqni uyga vazifa qilib berdi. |
| 38 | tse_c06_numbers_038 | Katta Chimyon cho'qqisining balandligi 3 309 metrga teng. | katta chimyon cho'qqisining balandligi uch ming uch yuz to'qqiz metrga teng. |
| 39 | tse_c06_numbers_039 | Mehmonxonada bir kecha uchun 450 000 so'm to'ladik. | mehmonxonada bir kecha uchun to'rt yuz ellik ming so'm to'ladik. |
| 40 | tse_c06_numbers_040 | Kompyuterning operativ xotirasi 16 gigabayt, qattiq diski esa 512 gigabayt. | kompyuterning operativ xotirasi o'n olti gigabayt, qattiq diski esa besh yuz o'n ikki gigabayt. |
| 41 | tse_c06_numbers_041 | Telefon batareyasining quvvati 20%dan kamayganda uni quvvatlagichga ulash tavsiya etiladi. | telefon batareyasining quvvati yigirma foizdan kamayganda uni quvvatlagichga ulash tavsiya etiladi. |
| 42 | tse_c06_numbers_042 | Sportchimiz 100 metrga yugurishda 10,8 soniyalik natija ko'rsatdi. | sportchimiz yuz metrga yugurishda o'n butun o'ndan sakkiz soniyalik natija ko'rsatdi. |
| 43 | tse_c06_numbers_043 | Kecha kechqurun yomg'ir 2-3 soat davomida tinmay yog'di. | kecha kechqurun yomg'ir ikki-uch soat davomida tinmay yog'di. |
| 44 | tse_c06_numbers_044 | Onam bozordan 3 kilogramm pomidor va 2 bog' ko'kat olib keldi. | onam bozordan uch kilogramm pomidor va ikki bog' ko'kat olib keldi. |
| 45 | tse_c06_numbers_045 | Toshkent metrosining birinchi yo'nalishi 1977-yil 6-noyabrda ochilgan. | toshkent metrosining birinchi yo'nalishi bir ming to'qqiz yuz yetmish yettinchi yil oltinchi noyabrda ochilgan. |
| 46 | tse_c06_numbers_046 | Bu mobil ilovani 1 000 000 dan ortiq foydalanuvchi yuklab olgan. | bu mobil ilovani bir milliondan ortiq foydalanuvchi yuklab olgan. |
| 47 | tse_c06_numbers_047 | Samarqand shahrining 2 750 yillik yubileyi 2007-yilda nishonlangan. | samarqand shahrining ikki ming yetti yuz ellik yillik yubileyi ikki ming yettinchi yilda nishonlangan. |
| 48 | tse_c06_numbers_048 | Futbol maydonining uzunligi odatda 100-110 metr bo'ladi. | futbol maydonining uzunligi odatda yuz-yuz o'n metr bo'ladi. |
| 49 | tse_c06_numbers_049 | Konsert chiptalari 80 000 so'mdan 200 000 so'mgacha sotilmoqda. | konsert chiptalari sakson ming so'mdan ikki yuz ming so'mgacha sotilmoqda. |
| 50 | tse_c06_numbers_050 | Ishxonamizda tushlik tanaffusi 13:00 da boshlanib, roppa-rosa bir soat davom etadi. | ishxonamizda tushlik tanaffusi o'n uchda boshlanib, roppa-rosa bir soat davom etadi. |
| 51 | tse_c06_numbers_051 | Ko'k choy damlash uchun suvni 80-85 darajagacha isitish kifoya. | ko'k choy damlash uchun suvni sakson-sakson besh darajagacha isitish kifoya. |
| 52 | tse_c06_numbers_052 | Oliy o'quv yurtlariga hujjat qabul qilish 1-iyuldan 31-iyulgacha davom etadi. | oliy o'quv yurtlariga hujjat qabul qilish birinchi iyuldan o'ttiz birinchi iyulgacha davom etadi. |
| 53 | tse_c06_numbers_053 | Yangi o'quv yili 2-sentabrda Bilimlar kuni bilan boshlanadi. | yangi o'quv yili ikkinchi sentabrda bilimlar kuni bilan boshlanadi. |
| 54 | tse_c06_numbers_054 | Bu avtomobil har 100 kilometr yo'lga 7 litr benzin sarflaydi. | bu avtomobil har yuz kilometr yo'lga yetti litr benzin sarflaydi. |
| 55 | tse_c06_numbers_055 | Sut mahsulotlarining narxi o'tgan oyga nisbatan 5-7% ga oshdi. | sut mahsulotlarining narxi o'tgan oyga nisbatan besh-yetti foizga oshdi. |
| 56 | tse_c06_numbers_056 | Shaxmat turnirida turli shaharlardan kelgan 64 nafar shaxmatchi kuch sinashdi. | shaxmat turnirida turli shaharlardan kelgan oltmish to'rt nafar shaxmatchi kuch sinashdi. |
| 57 | tse_c06_numbers_057 | Bog'chaga 3 yoshdan 7 yoshgacha bo'lgan bolalar qabul qilinadi. | bog'chaga uch yoshdan yetti yoshgacha bo'lgan bolalar qabul qilinadi. |
| 58 | tse_c06_numbers_058 | Sayohatimiz davomida 4 ta davlatning 12 ta shahrida bo'ldik. | sayohatimiz davomida to'rtta davlatning o'n ikkita shahrida bo'ldik. |
| 59 | tse_c06_numbers_059 | Kichik qizim 2-sinfda o'qiydi, o'g'lim esa bu yil 9-sinfni tamomlaydi. | kichik qizim ikkinchi sinfda o'qiydi, o'g'lim esa bu yil to'qqizinchi sinfni tamomlaydi. |
| 60 | tse_c06_numbers_060 | Ijaraga olgan xonamizning maydoni atigi 18 m² ekan. | ijaraga olgan xonamizning maydoni atigi o'n sakkiz kvadrat metr ekan. |
| 61 | tse_c06_numbers_061 | Sayohat rejasiga ko'ra, biz 14-avgust kuni soat 8:00 da Buxoroga jo'naymiz, u yerda 3 kun qolib, 17-avgustda Xivaga yo'l olamiz. | sayohat rejasiga ko'ra, biz o'n to'rtinchi avgust kuni soat sakkizda buxoroga jo'naymiz, u yerda uch kun qolib, o'n yettinchi avgustda xivaga yo'l olamiz. |
| 62 | tse_c06_numbers_062 \* | Fermer bu bahorda 2,7 gektar yerga kartoshka ekdi. | fermer bu bahorda ikki butun o'ndan yetti gektar yerga kartoshka ekdi. |
| 63 | tse_c06_numbers_063 | Ekilgan ko'chatlarning 90% dan ortig'i tutib ketdi. | ekilgan ko'chatlarning to'qson foizdan ortig'i tutib ketdi. |
| 64 | tse_c06_numbers_064 | Ochiq osmon ostidagi konsertga 5 mingga yaqin tomoshabin yig'ildi. | ochiq osmon ostidagi konsertga besh mingga yaqin tomoshabin yig'ildi. |
| 65 | tse_c06_numbers_065 | Pi soni taxminan 3,14 ga teng. | pi soni taxminan uch butun yuzdan o'n to'rtga teng. |
| 66 | tse_c06_numbers_066 | Mehmonlar soat 19:00 ga taklif qilingan edi, ammo ko'pchiligi 19:30 larda yetib keldi. | mehmonlar soat o'n to'qqizga taklif qilingan edi, ammo ko'pchiligi o'n to'qqiz o'ttizlarda yetib keldi. |
| 67 | tse_c06_numbers_067 | Ertaga ertalab havo harorati +5 daraja bo'lib, kunduzi +14 darajagacha ko'tariladi. | ertaga ertalab havo harorati plyus besh daraja bo'lib, kunduzi plyus o'n to'rt darajagacha ko'tariladi. |
| 68 | tse_c06_numbers_068 | Singlim 2015-yil 17-aprelda Namanganda tug'ilgan. | singlim ikki ming o'n beshinchi yil o'n yettinchi aprelda namanganda tug'ilgan. |
| 69 | tse_c06_numbers_069 | Baykal ko'lining eng chuqur joyi 1 642 metrga yetadi. | baykal ko'lining eng chuqur joyi bir ming olti yuz qirq ikki metrga yetadi. |
| 70 | tse_c06_numbers_070 | O'g'lim viloyat matematika olimpiadasida 1-o'rinni egalladi. | o'g'lim viloyat matematika olimpiadasida birinchi o'rinni egalladi. |
| 71 | tse_c06_numbers_071 | Do'kondan yog'liligi 3,2% bo'lgan sut sotib oldim. | do'kondan yog'liligi uch butun o'ndan ikki foiz bo'lgan sut sotib oldim. |
| 72 | tse_c06_numbers_072 | Kabisa yilida fevral oyi 29 kundan iborat bo'ladi. | kabisa yilida fevral oyi yigirma to'qqiz kundan iborat bo'ladi. |
| 73 | tse_c06_numbers_073 | Sog'lom odamning yuragi daqiqasiga 60-80 marta uradi. | sog'lom odamning yuragi daqiqasiga oltmish-sakson marta uradi. |
| 74 | tse_c06_numbers_074 | Ushbu qurilma 220 volt kuchlanishli tarmoqda ishlaydi. | ushbu qurilma ikki yuz yigirma volt kuchlanishli tarmoqda ishlaydi. |
| 75 | tse_c06_numbers_075 | 8-mart arafasida gullarning narxi deyarli 2 baravar oshdi. | sakkizinchi mart arafasida gullarning narxi deyarli ikki baravar oshdi. |
| 76 | tse_c06_numbers_076 | Yer yuzasining qariyb 3/4 qismini suv egallaydi. | yer yuzasining qariyb to'rtdan uch qismini suv egallaydi. |
| 77 | tse_c06_numbers_077 | Yo'lovchilar aeroportga parvozdan kamida 2 soat oldin kelishlari kerak. | yo'lovchilar aeroportga parvozdan kamida ikki soat oldin kelishlari kerak. |
| 78 | tse_c06_numbers_078 | Oybekning "Navoiy" romani 1944-yilda nashr etilgan. | oybekning navoiy romani bir ming to'qqiz yuz qirq to'rtinchi yilda nashr etilgan. |
| 79 | tse_c06_numbers_079 | Alisher Navoiy 1441-yil 9-fevralda Hirotda tavallud topgan. | alisher navoiy bir ming to'rt yuz qirq birinchi yil to'qqizinchi fevralda hirotda tavallud topgan. |
| 80 | tse_c06_numbers_080 | Oilamiz 5 kishidan iborat: ota-onam, 2 akam va men. | oilamiz besh kishidan iborat: ota-onam, ikki akam va men. |
| 81 | tse_c06_numbers_081 | Shahar ichida avtomobillar soatiga 70 km dan tezroq harakatlanmasligi kerak. | shahar ichida avtomobillar soatiga yetmish kilometrdan tezroq harakatlanmasligi kerak. |
| 82 | tse_c06_numbers_082 | Do'kondan 3 ta daftar, 2 ta ruchka va 1 dona chizg'ich sotib oldim. | do'kondan uchta daftar, ikkita ruchka va bir dona chizg'ich sotib oldim. |
| 83 | tse_c06_numbers_083 | Oilaviy byudjetimizning qariyb 40%i oziq-ovqatga, 25%i kommunal to'lovlarga, qolgan qismi esa kiyim-kechak va boshqa ehtiyojlarga sarflanadi. | oilaviy byudjetimizning qariyb qirq foizi oziq-ovqatga, yigirma besh foizi kommunal to'lovlarga, qolgan qismi esa kiyim-kechak va boshqa ehtiyojlarga sarflanadi. |
| 84 | tse_c06_numbers_084 | Ushbu yo'lni ta'mirlashga 4,2 mlrd so'm sarflandi. | ushbu yo'lni ta'mirlashga to'rt butun o'ndan ikki milliard so'm sarflandi. |
| 85 | tse_c06_numbers_085 | Sport zaliga oylik obuna 300 ming so'm turadi. | sport zaliga oylik obuna uch yuz ming so'm turadi. |
| 86 | tse_c06_numbers_086 | Hunarmandchilik ko'rgazmasi 12-14-noyabr kunlari bo'lib o'tadi. | hunarmandchilik ko'rgazmasi o'n ikkinchi-o'n to'rtinchi noyabr kunlari bo'lib o'tadi. |
| 87 | tse_c06_numbers_087 | Chiptalarimiz 7-vagonning 15- va 16-o'rinlariga olingan. | chiptalarimiz yettinchi vagonning o'n beshinchi va o'n oltinchi o'rinlariga olingan. |
| 88 | tse_c06_numbers_088 | Men nazorat ishidagi 25 ta savoldan faqat 2 tasini xato yechdim. | men nazorat ishidagi yigirma beshta savoldan faqat ikkitasini xato yechdim. |
| 89 | tse_c06_numbers_089 | Yozda soat 12:00-16:00 oralig'ida quyosh ostida uzoq yurmaslik kerak. | yozda soat o'n ikki-o'n olti oralig'ida quyosh ostida uzoq yurmaslik kerak. |
| 90 | tse_c06_numbers_090 | Shifokor bemorga 3-5 kun uyda dam olishni maslahat berdi. | shifokor bemorga uch-besh kun uyda dam olishni maslahat berdi. |
| 91 | tse_c06_numbers_091 | Bu qish tog'larda qor qalinligi 1,8 metrga yetdi. | bu qish tog'larda qor qalinligi bir butun o'ndan sakkiz metrga yetdi. |
| 92 | tse_c06_numbers_092 | O'quv yilining 1-choragida qizim faqat a'lo baholar oldi. | o'quv yilining birinchi choragida qizim faqat a'lo baholar oldi. |
| 93 | tse_c06_numbers_093 | Suzish to'garagi 6-12 yoshdagi bolalar uchun mo'ljallangan. | suzish to'garagi olti-o'n ikki yoshdagi bolalar uchun mo'ljallangan. |
| 94 | tse_c06_numbers_094 | Yorug'lik bir soniyada taxminan 300 000 kilometr masofani bosib o'tadi. | yorug'lik bir soniyada taxminan uch yuz ming kilometr masofani bosib o'tadi. |
| 95 | tse_c06_numbers_095 | Oy bilan Yer orasidagi o'rtacha masofa 384 400 kilometrga teng. | oy bilan yer orasidagi o'rtacha masofa uch yuz sakson to'rt ming to'rt yuz kilometrga teng. |
| 96 | tse_c06_numbers_096 | Tog'li hududlarga uch kunlik sayohat narxi kishi boshiga $450 ni tashkil qiladi. | tog'li hududlarga uch kunlik sayohat narxi kishi boshiga to'rt yuz ellik dollarni tashkil qiladi. |
| 97 | tse_c06_numbers_097 | Germaniyada bir chashka qahva taxminan 3 yevro turadi. | germaniyada bir chashka qahva taxminan uch yevro turadi. |
| 98 | tse_c06_numbers_098 | Bog'imizdagi 40 tup olma daraxtidan bu yil 2 tonna hosil terib oldik. | bog'imizdagi qirq tup olma daraxtidan bu yil ikki tonna hosil terib oldik. |
| 99 | tse_c06_numbers_099 | Ushbu dori kuniga 3 mahal ovqatdan keyin 1 tabletkadan ichiladi. | ushbu dori kuniga uch mahal ovqatdan keyin bir tabletkadan ichiladi. |
| 100 | tse_c06_numbers_100 | Chaqaloqning vazni tug'ilganda 3,4 kg, bo'yi esa 52 sm edi. | chaqaloqning vazni tug'ilganda uch butun o'ndan to'rt kilogramm, bo'yi esa ellik ikki santimetr edi. |

## 7. Qisqartmalar va o'lchov birliklari (c07_abbrev, 60 ta gap)

Kamida bitta qisqartma (BMT, MCHJ) yoki raqamdan keyingi birlik (kg, km). `text_norm` dagi o'qilish (`be-em-te`, `kilogramm`) tabiiy o'qilishga mos kelishi kerak.

| № | id | Gap | text_norm (o'qilishi) |
|---:|---|---|---|
| 1 | tse_c07_abbrev_001 | BMT 1945-yilda tashkil topgan bo'lib, hozir unga 193 ta davlat a'zo. | be-em-te bir ming to'qqiz yuz qirq beshinchi yilda tashkil topgan bo'lib, hozir unga yuz to'qson uchta davlat a'zo. |
| 2 | tse_c07_abbrev_002 | O'zbekiston 1992-yil 2-martda BMTga qabul qilingan. | o'zbekiston bir ming to'qqiz yuz to'qson ikkinchi yil ikkinchi martda be-em-tega qabul qilingan. |
| 3 | tse_c07_abbrev_003 | BMT Bosh Assambleyasining navbatdagi sessiyasi har yili sentabr oyida ochiladi. | be-em-te bosh assambleyasining navbatdagi sessiyasi har yili sentabr oyida ochiladi. |
| 4 | tse_c07_abbrev_004 | BMT ma'lumotlariga ko'ra, 2050-yilga borib sayyoramiz aholisi qariyb 10 mlrd kishiga yetishi mumkin. | be-em-te ma'lumotlariga ko'ra, ikki ming elliginchi yilga borib sayyoramiz aholisi qariyb o'n milliard kishiga yetishi mumkin. |
| 5 | tse_c07_abbrev_005 | AQSHning poytaxti Vashington shahri hisoblanadi. | aqshning poytaxti vashington shahri hisoblanadi. |
| 6 | tse_c07_abbrev_006 | Akam o'tgan yili AQSHdagi universitetlardan birida tahsil oldi. | akam o'tgan yili aqshdagi universitetlardan birida tahsil oldi. |
| 7 | tse_c07_abbrev_007 | AQSH bilan Kanada o'rtasidagi chegara dunyodagi eng uzun quruqlik chegarasi sanaladi. | aqsh bilan kanada o'rtasidagi chegara dunyodagi eng uzun quruqlik chegarasi sanaladi. |
| 8 | tse_c07_abbrev_008 | MDH mamlakatlari universitetlari o'rtasida talabalar almashinuvi dasturi yo'lga qo'yildi. | em-de-ha mamlakatlari universitetlari o'rtasida talabalar almashinuvi dasturi yo'lga qo'yildi. |
| 9 | tse_c07_abbrev_009 | MDH 1991-yilning dekabr oyida tashkil etilgan. | em-de-ha bir ming to'qqiz yuz to'qson birinchi yilning dekabr oyida tashkil etilgan. |
| 10 | tse_c07_abbrev_010 | Toshkentdagi musobaqada MDH davlatlaridan kelgan yosh shaxmatchilar bellashdi. | toshkentdagi musobaqada em-de-ha davlatlaridan kelgan yosh shaxmatchilar bellashdi. |
| 11 | tse_c07_abbrev_011 \* | Yangi ochilgan MCHJ xodimlari uchun malaka oshirish kurslari tashkil etildi. | yangi ochilgan em-che-je xodimlari uchun malaka oshirish kurslari tashkil etildi. |
| 12 | tse_c07_abbrev_012 \* | Ko'plab MCHJlar o'z mahsulotlarini onlayn do'konlar orqali sotmoqda. | ko'plab em-che-jelar o'z mahsulotlarini onlayn do'konlar orqali sotmoqda. |
| 13 | tse_c07_abbrev_013 \* | Olimlar qadimiy suyak qoldiqlaridan ajratib olingan DNKni o'rganib, yangi xulosalarga kelishdi. | olimlar qadimiy suyak qoldiqlaridan ajratib olingan de-en-kani o'rganib, yangi xulosalarga kelishdi. |
| 14 | tse_c07_abbrev_014 | NATOning bosh qarorgohi Belgiyaning Bryussel shahrida joylashgan. | natoning bosh qarorgohi belgiyaning bryussel shahrida joylashgan. |
| 15 | tse_c07_abbrev_015 | NATO 1949-yilda o'n ikki davlat tomonidan tuzilgan. | nato bir ming to'qqiz yuz qirq to'qqizinchi yilda o'n ikki davlat tomonidan tuzilgan. |
| 16 | tse_c07_abbrev_016 | Anjumanda NATO vakillari tabiiy ofatlar oqibatlarini bartaraf etish bo'yicha hamkorlikni muhokama qilishdi. | anjumanda nato vakillari tabiiy ofatlar oqibatlarini bartaraf etish bo'yicha hamkorlikni muhokama qilishdi. |
| 17 | tse_c07_abbrev_017 | Festival voqealarini ko'plab OAV vakillari yoritib bordi. | festival voqealarini ko'plab o-a-ve vakillari yoritib bordi. |
| 18 | tse_c07_abbrev_018 | Yangi kutubxona ochilgani haqidagi xabar mahalliy OAVda keng tarqaldi. | yangi kutubxona ochilgani haqidagi xabar mahalliy o-a-veda keng tarqaldi. |
| 19 | tse_c07_abbrev_019 | Universitetda jurnalistika talabalari uchun OAV bilan ishlash bo'yicha qisqa kurs tashkil etildi. | universitetda jurnalistika talabalari uchun o-a-ve bilan ishlash bo'yicha qisqa kurs tashkil etildi. |
| 20 | tse_c07_abbrev_020 | Bayram kunlari IIV xodimlari markaziy maydonlarda jamoat tartibini ta'minladi. | bayram kunlari i-i-ve xodimlari markaziy maydonlarda jamoat tartibini ta'minladi. |
| 21 | tse_c07_abbrev_021 | IIV haydovchilar uchun yo'l harakati xavfsizligi bo'yicha yangi qo'llanma chop etdi. | i-i-ve haydovchilar uchun yo'l harakati xavfsizligi bo'yicha yangi qo'llanma chop etdi. |
| 22 | tse_c07_abbrev_022 | Biometrik pasport olish uchun IIVning migratsiya bo'limiga murojaat qilish kerak. | biometrik pasport olish uchun i-i-vening migratsiya bo'limiga murojaat qilish kerak. |
| 23 | tse_c07_abbrev_023 | FVV aholini kuchli shamol va chang bo'roni haqida oldindan ogohlantirdi. | ef-ve-ve aholini kuchli shamol va chang bo'roni haqida oldindan ogohlantirdi. |
| 24 | tse_c07_abbrev_024 | FVV mutaxassislari maktab o'quvchilariga zilzila paytida o'zini tutish qoidalarini o'rgatishdi. | ef-ve-ve mutaxassislari maktab o'quvchilariga zilzila paytida o'zini tutish qoidalarini o'rgatishdi. |
| 25 | tse_c07_abbrev_025 | Tog'da adashib qolgan sayyohlarni FVV qutqaruvchilari ikki soat ichida topishdi. | tog'da adashib qolgan sayyohlarni ef-ve-ve qutqaruvchilari ikki soat ichida topishdi. |
| 26 | tse_c07_abbrev_026 | FVV xodimlari 3 km uzunlikdagi tog' yo'lini qor uyumlaridan tozalashdi. | ef-ve-ve xodimlari uch kilometr uzunlikdagi tog' yo'lini qor uyumlaridan tozalashdi. |
| 27 | tse_c07_abbrev_027 | Samarqand, Buxoro va Xivadagi tarixiy obidalar YuNESKOning Butunjahon merosi ro'yxatiga kiritilgan. | samarqand, buxoro va xivadagi tarixiy obidalar yuneskoning butunjahon merosi ro'yxatiga kiritilgan. |
| 28 | tse_c07_abbrev_028 | Parijdagi YuNESKO qarorgohida o'zbek hunarmandlarining ko'rgazmasi tashkil etildi. | parijdagi yunesko qarorgohida o'zbek hunarmandlarining ko'rgazmasi tashkil etildi. |
| 29 | tse_c07_abbrev_029 | Palov madaniyati va an'analari YuNESKO tomonidan nomoddiy madaniy meros sifatida e'tirof etilgan. | palov madaniyati va an'analari yunesko tomonidan nomoddiy madaniy meros sifatida e'tirof etilgan. |
| 30 | tse_c07_abbrev_030 | YuNESKO hisobotiga ko'ra, dunyoda qariyb 250 mln bola maktabga qatnamaydi. | yunesko hisobotiga ko'ra, dunyoda qariyb ikki yuz ellik million bola maktabga qatnamaydi. |
| 31 | tse_c07_abbrev_031 \* | Do'kondan 2 kg shakar va bir quti choy sotib oldim. | do'kondan ikki kilogramm shakar va bir quti choy sotib oldim. |
| 32 | tse_c07_abbrev_032 | Ko'pgina aviareyslarda yukxonaga topshiriladigan chamadon og'irligi 23 kg dan oshmasligi kerak. | ko'pgina aviareyslarda yukxonaga topshiriladigan chamadon og'irligi yigirma uch kilogrammdan oshmasligi kerak. |
| 33 | tse_c07_abbrev_033 | Sizningcha, bu tarvuz 8 kg keladimi? | sizningcha, bu tarvuz sakkiz kilogramm keladimi? |
| 34 | tse_c07_abbrev_034 | Toshkent bilan Samarqand oralig'idagi masofa taxminan 300 km. | toshkent bilan samarqand oralig'idagi masofa taxminan uch yuz kilometr. |
| 35 | tse_c07_abbrev_035 | Har kuni ertalab istirohat bog'ida 5 km yuguraman. | har kuni ertalab istirohat bog'ida besh kilometr yuguraman. |
| 36 | tse_c07_abbrev_036 | Tezyurar poyezd soatiga 250 km tezlikda harakatlana oladi. | tezyurar poyezd soatiga ikki yuz ellik kilometr tezlikda harakatlana oladi. |
| 37 | tse_c07_abbrev_037 | Ertaga 10 km masofaga yugurish musobaqasida qatnashasanmi? | ertaga o'n kilometr masofaga yugurish musobaqasida qatnashasanmi? |
| 38 | tse_c07_abbrev_038 | Bir yil ichida o'g'limning bo'yi 6 sm o'sdi. | bir yil ichida o'g'limning bo'yi olti santimetr o'sdi. |
| 39 | tse_c07_abbrev_039 | Daftarning eni 17 sm, bo'yi esa 20 sm. | daftarning eni o'n yetti santimetr, bo'yi esa yigirma santimetr. |
| 40 | tse_c07_abbrev_040 | Kecha tunda tog'li hududlarga 40 sm qalinlikda qor yog'di. | kecha tunda tog'li hududlarga qirq santimetr qalinlikda qor yog'di. |
| 41 | tse_c07_abbrev_041 | Oktabr oyida shaharga 25 mm yog'in tushdi. | oktabr oyida shaharga yigirma besh millimetr yog'in tushdi. |
| 42 | tse_c07_abbrev_042 | Usta 8 mm qalinlikdagi faner taxtalardan kitob javoni yasadi. | usta sakkiz millimetr qalinlikdagi faner taxtalardan kitob javoni yasadi. |
| 43 | tse_c07_abbrev_043 | Ko'rgazmada qalinligi atigi 7 mm bo'lgan yangi smartfon namoyish etildi. | ko'rgazmada qalinligi atigi yetti millimetr bo'lgan yangi smartfon namoyish etildi. |
| 44 | tse_c07_abbrev_044 | Bolalar maktab stadionida 100 m masofaga yugurish bo'yicha bellashishdi. | bolalar maktab stadionida yuz metr masofaga yugurish bo'yicha bellashishdi. |
| 45 | tse_c07_abbrev_045 | Toshkent teleminorasining balandligi 375 m bo'lib, u Markaziy Osiyodagi eng baland inshoot hisoblanadi. | toshkent teleminorasining balandligi uch yuz yetmish besh metr bo'lib, u markaziy osiyodagi eng baland inshoot hisoblanadi. |
| 46 | tse_c07_abbrev_046 | Olimpiya basseynining uzunligi 50 m, chuqurligi esa kamida 2 m bo'lishi kerak. | olimpiya basseynining uzunligi ellik metr, chuqurligi esa kamida ikki metr bo'lishi kerak. |
| 47 | tse_c07_abbrev_047 | Poytaxt aholisi bugungi kunda qariyb 3 mln kishini tashkil etadi. | poytaxt aholisi bugungi kunda qariyb uch million kishini tashkil etadi. |
| 48 | tse_c07_abbrev_048 | Yangi maktab binosi qurilishiga 15 mlrd so'm mablag' ajratildi. | yangi maktab binosi qurilishiga o'n besh milliard so'm mablag' ajratildi. |
| 49 | tse_c07_abbrev_051 | Olimlarning hisoblashicha, inson miyasida taxminan 86 mlrd neyron bor. | olimlarning hisoblashicha, inson miyasida taxminan sakson olti milliard neyron bor. |
| 50 | tse_c07_abbrev_052 | Yuk mashinasi 20 t qum ortib, qurilish maydoniga yo'l oldi. | yuk mashinasi yigirma tonna qum ortib, qurilish maydoniga yo'l oldi. |
| 51 | tse_c07_abbrev_053 | Fermer xo'jaligi bu mavsumda 120 t paxta yetishtirdi. | fermer xo'jaligi bu mavsumda yuz yigirma tonna paxta yetishtirdi. |
| 52 | tse_c07_abbrev_058 | Sigirimiz kuniga 15 l sut beradi. | sigirimiz kuniga o'n besh litr sut beradi. |
| 53 | tse_c07_abbrev_059 \* | Xamir uchun 1 kg un, 3 ta tuxum va 500 ml iliq sut tayyorlab qo'ying. | xamir uchun bir kilogramm un, uchta tuxum va besh yuz millilitr iliq sut tayyorlab qo'ying. |
| 54 | tse_c07_abbrev_060 | Avtomobilning yoqilg'i bakiga 50 l benzin sig'adi. | avtomobilning yoqilg'i bakiga ellik litr benzin sig'adi. |
| 55 | tse_c07_abbrev_061 \* | Tog' daryosi bo'yida quvvati 12 MVt bo'lgan kichik GES qurilmoqda. | tog' daryosi bo'yida quvvati o'n ikki megavatt bo'lgan kichik ges qurilmoqda. |
| 56 | tse_c07_abbrev_062 \* | Dunyodagi birinchi AES 1954-yilda Obninsk shahrida ishga tushirilgan. | dunyodagi birinchi a-e-es bir ming to'qqiz yuz ellik to'rtinchi yilda obninsk shahrida ishga tushirilgan. |
| 57 | tse_c07_abbrev_063 \* | Shifokor kuniga ikki mahal 250 mg dori ichishni buyurdi. | shifokor kuniga ikki mahal ikki yuz ellik milligramm dori ichishni buyurdi. |
| 58 | tse_c07_abbrev_064 \* | Choynakka 5 g ko'k choy solib, ustidan 300 ml qaynoq suv quying. | choynakka besh gramm ko'k choy solib, ustidan uch yuz millilitr qaynoq suv quying. |
| 59 | tse_c07_abbrev_065 \* | Oy Yer atrofida taxminan 384 000 km masofada aylanadi. | oy yer atrofida taxminan uch yuz sakson to'rt ming kilometr masofada aylanadi. |
| 60 | tse_c07_abbrev_066 \* | Yangi changyutgichning quvvati 1800 Vt bo'lsa ham, u juda kam shovqin chiqaradi. | yangi changyutgichning quvvati bir ming sakkiz yuz vatt bo'lsa ham, u juda kam shovqin chiqaradi. |

## 8. Undoshlar yonma-yon keladigan o'zlashmalar (c08_clusters, 100 ta gap)

Har gapda bo'g'in ichida yonma-yon undoshli kamida 2 ta so'z (`transport`, `spektr`, `shrift`).

| № | id | Gap | text_norm (o'qilishi) |
|---:|---|---|---|
| 1 | tse_c08_clusters_001 | Ertalabki soatlarda ko'chalar tirband bo'lgani uchun men jamoat transportidan, ayniqsa tramvaydan foydalanaman. | ertalabki soatlarda ko'chalar tirband bo'lgani uchun men jamoat transportidan, ayniqsa tramvaydan foydalanaman. |
| 2 | tse_c08_clusters_002 | Prizma oq yorug'likni spektrga ajratib, kamalak ranglarini hosil qiladi. | prizma oq yorug'likni spektrga ajratib, kamalak ranglarini hosil qiladi. |
| 3 | tse_c08_clusters_003 | Oshxonadagi eski stol bilan to'rtta stulni yangi kvartiramizga olib ketdik. | oshxonadagi eski stol bilan to'rtta stulni yangi kvartiramizga olib ketdik. |
| 4 | tse_c08_clusters_004 | Fermer bahorgi shudgor uchun kuchliroq traktor va yangi plug sotib oldi. | fermer bahorgi shudgor uchun kuchliroq traktor va yangi plug sotib oldi. |
| 5 | tse_c08_clusters_005 | Kecha teatrda qo'yilgan yangi spektakl tomoshabinlarda katta taassurot qoldirdi. | kecha teatrda qo'yilgan yangi spektakl tomoshabinlarda katta taassurot qoldirdi. |
| 6 | tse_c08_clusters_006 | Universitet rahbariyati o'quv rejasining strukturasini o'zgartirishdan oldin xalqaro ekspertlar bilan maslahatlashdi. | universitet rahbariyati o'quv rejasining strukturasini o'zgartirishdan oldin xalqaro ekspertlar bilan maslahatlashdi. |
| 7 | tse_c08_clusters_007 | Kontrakt shartlariga ko'ra, qurilish ishlari kelasi bahorgacha yakunlanishi kerak. | kontrakt shartlariga ko'ra, qurilish ishlari kelasi bahorgacha yakunlanishi kerak. |
| 8 | tse_c08_clusters_008 | Musiqa maktabining bolalar orkestri milliy va zamonaviy instrumentlarda birdek mohirona ijro etadi. | musiqa maktabining bolalar orkestri milliy va zamonaviy instrumentlarda birdek mohirona ijro etadi. |
| 9 | tse_c08_clusters_009 | Rassomning abstrakt suratlari ekspozitsiyaning eng ko'p muhokama qilingan qismi bo'ldi. | rassomning abstrakt suratlari ekspozitsiyaning eng ko'p muhokama qilingan qismi bo'ldi. |
| 10 | tse_c08_clusters_010 | Sinoptiklar prognoziga ko'ra, shimoldan sovuq havo fronti kirib kelmoqda. | sinoptiklar prognoziga ko'ra, shimoldan sovuq havo fronti kirib kelmoqda. |
| 11 | tse_c08_clusters_011 | Akam yoshligidan sport bilan shug'ullanadi va har kuni ertalab stadionda yuguradi. | akam yoshligidan sport bilan shug'ullanadi va har kuni ertalab stadionda yuguradi. |
| 12 | tse_c08_clusters_012 | Transport oqimi ko'paygach, chorrahaga yangi svetofor o'rnatildi. | transport oqimi ko'paygach, chorrahaga yangi svetofor o'rnatildi. |
| 13 | tse_c08_clusters_013 | Talabalar laboratoriyada spektrometr yordamida turli kristallarning tarkibini aniqlashdi. | talabalar laboratoriyada spektrometr yordamida turli kristallarning tarkibini aniqlashdi. |
| 14 | tse_c08_clusters_014 | Astronomlar zamonaviy teleskop yordamida Quyosh tizimidan tashqaridagi planetalarni qidirmoqda. | astronomlar zamonaviy teleskop yordamida quyosh tizimidan tashqaridagi planetalarni qidirmoqda. |
| 15 | tse_c08_clusters_015 | Kosmonavtlar orbital stansiyada yarim yildan ortiq vaqt o'tkazib, Yerga eson-omon qaytishdi. | kosmonavtlar orbital stansiyada yarim yildan ortiq vaqt o'tkazib, yerga eson-omon qaytishdi. |
| 16 | tse_c08_clusters_016 | Mahalladagi eski transformator almashtirilgach, elektr ta'minoti ancha barqaror bo'ldi. | mahalladagi eski transformator almashtirilgach, elektr ta'minoti ancha barqaror bo'ldi. |
| 17 | tse_c08_clusters_017 | Ekspress avtobus aeroportdan to'g'ridan-to'g'ri temir yo'l vokzaligacha qatnaydi. | ekspress avtobus aeroportdan to'g'ridan-to'g'ri temir yo'l vokzaligacha qatnaydi. |
| 18 | tse_c08_clusters_018 | Sport zalida yangi trenajyorlar o'rnatilgani sababli, a'zolar soni ikki baravar oshdi. | sport zalida yangi trenajyorlar o'rnatilgani sababli, a'zolar soni ikki baravar oshdi. |
| 19 | tse_c08_clusters_019 | Xalqaro shaxmat turnirida yosh grossmeyster startdan boshlab yetakchilikni qo'ldan bermadi. | xalqaro shaxmat turnirida yosh grossmeyster startdan boshlab yetakchilikni qo'ldan bermadi. |
| 20 | tse_c08_clusters_020 | Fizika darsida o'qituvchi elektr zanjiriga ampermetr va voltmetrni qanday ulashni ko'rsatdi. | fizika darsida o'qituvchi elektr zanjiriga ampermetr va voltmetrni qanday ulashni ko'rsatdi. |
| 21 | tse_c08_clusters_021 | Ma'ruza konspektini daftarga yozib oling, so'ng asosiy tushunchalarni sxema shaklida chizib chiqing. | ma'ruza konspektini daftarga yozib oling, so'ng asosiy tushunchalarni sxema shaklida chizib chiqing. |
| 22 | tse_c08_clusters_022 | Sirk arenasida akrobatlar va dressirovkachilarning chiqishlari bolalarga juda yoqdi. | sirk arenasida akrobatlar va dressirovkachilarning chiqishlari bolalarga juda yoqdi. |
| 23 | tse_c08_clusters_023 | Yengil atletika musobaqasida sportchimiz yuz metrlik sprintda g'olib chiqdi. | yengil atletika musobaqasida sportchimiz yuz metrlik sprintda g'olib chiqdi. |
| 24 | tse_c08_clusters_024 | Kvartiramiz to'qqizinchi qavatda bo'lgani uchun lift ishlamay qolganda zinadan chiqish ancha qiyin. | kvartiramiz to'qqizinchi qavatda bo'lgani uchun lift ishlamay qolganda zinadan chiqish ancha qiyin. |
| 25 | tse_c08_clusters_025 | Kompyuter klaviaturasini tozalash uchun maxsus cho'tka va spirtli salfetka ishlatiladi. | kompyuter klaviaturasini tozalash uchun maxsus cho'tka va spirtli salfetka ishlatiladi. |
| 26 | tse_c08_clusters_026 | Printer qog'ozni tortmay qo'ygani uchun hujjatlarni skaner qilib, elektron pochta orqali yubordim. | printer qog'ozni tortmay qo'ygani uchun hujjatlarni skaner qilib, elektron pochta orqali yubordim. |
| 27 | tse_c08_clusters_027 \* | Dasturchi algoritmni optimallashtirgach, smartfondagi dastur sezilarli darajada tez ishlay boshladi. | dasturchi algoritmni optimallashtirgach, smartfondagi dastur sezilarli darajada tez ishlay boshladi. |
| 28 | tse_c08_clusters_028 | Stomatolog tishni plomba qilishdan oldin rentgen suratini ko'rib chiqdi. | stomatolog tishni plomba qilishdan oldin rentgen suratini ko'rib chiqdi. |
| 29 | tse_c08_clusters_029 | Derazadagi termometr tunda havo harorati noldan yigirma gradus pastga tushganini ko'rsatdi. | derazadagi termometr tunda havo harorati noldan yigirma gradus pastga tushganini ko'rsatdi. |
| 30 | tse_c08_clusters_030 | Kuchli shtorm sababli port vaqtincha yopildi va kemalar ochiq dengizga chiqmadi. | kuchli shtorm sababli port vaqtincha yopildi va kemalar ochiq dengizga chiqmadi. |
| 31 | tse_c08_clusters_031 | Singlimning tug'ilgan kuniga shokoladli tort va mevali keks pishirdik. | singlimning tug'ilgan kuniga shokoladli tort va mevali keks pishirdik. |
| 32 | tse_c08_clusters_032 | Kechqurun do'stlarim bilan park bo'ylab sayr qildik, keyin kinoteatrga bordik. | kechqurun do'stlarim bilan park bo'ylab sayr qildik, keyin kinoteatrga bordik. |
| 33 | tse_c08_clusters_033 | Ushbu film uchun ssenariy mashhur romanning syujeti asosida yozilgan. | ushbu film uchun ssenariy mashhur romanning syujeti asosida yozilgan. |
| 34 | tse_c08_clusters_034 | Teatr truppasi yangi drama uchun har kuni kechgacha repetitsiya qilmoqda. | teatr truppasi yangi drama uchun har kuni kechgacha repetitsiya qilmoqda. |
| 35 | tse_c08_clusters_035 | Simfonik orkestrda eng ko'p uchraydigan cholg'u skripka bo'lib, skripkachilar sahnaning old qismida o'tiradi. | simfonik orkestrda eng ko'p uchraydigan cholg'u skripka bo'lib, skripkachilar sahnaning old qismida o'tiradi. |
| 36 | tse_c08_clusters_036 | Muzeyning yangi zalida antik davrga oid skulpturalar va freskalar namoyish etilmoqda. | muzeyning yangi zalida antik davrga oid skulpturalar va freskalar namoyish etilmoqda. |
| 37 | tse_c08_clusters_037 | Ko'prikning po'lat konstruksiyasini tekshirish uchun maxsus inspektorlar guruhi keldi. | ko'prikning po'lat konstruksiyasini tekshirish uchun maxsus inspektorlar guruhi keldi. |
| 38 | tse_c08_clusters_038 | Geografiya darsida o'qituvchi globusda kontinentlar va okeanlarning joylashuvini ko'rsatib berdi. | geografiya darsida o'qituvchi globusda kontinentlar va okeanlarning joylashuvini ko'rsatib berdi. |
| 39 | tse_c08_clusters_039 | Antarktida va Arktika muzliklarining erishi global iqlim o'zgarishining belgisi hisoblanadi. | antarktida va arktika muzliklarining erishi global iqlim o'zgarishining belgisi hisoblanadi. |
| 40 | tse_c08_clusters_040 | Instruktor ekstremal sport ishqibozlariga parashyut bilan sakrash qoidalarini tushuntirdi. | instruktor ekstremal sport ishqibozlariga parashyut bilan sakrash qoidalarini tushuntirdi. |
| 41 | tse_c08_clusters_041 | Ekologlar ko'l suvidagi plastik zarralari miqdorini aniqlash uchun maxsus filtrlardan foydalanishdi. | ekologlar ko'l suvidagi plastik zarralari miqdorini aniqlash uchun maxsus filtrlardan foydalanishdi. |
| 42 | tse_c08_clusters_042 | Yotoqxonaga kiyim uchun ikki eshikli shkaf va yumshoq kreslo qo'ydik. | yotoqxonaga kiyim uchun ikki eshikli shkaf va yumshoq kreslo qo'ydik. |
| 43 | tse_c08_clusters_043 | Usta oshxonadagi eski kranni almashtirib, kir yuvish mashinasiga yangi shlang ulab berdi. | usta oshxonadagi eski kranni almashtirib, kir yuvish mashinasiga yangi shlang ulab berdi. |
| 44 | tse_c08_clusters_044 | Qurilish brigadasi qish kirmasidan oldin binoning beton plitalarini yotqizib bo'ldi. | qurilish brigadasi qish kirmasidan oldin binoning beton plitalarini yotqizib bo'ldi. |
| 45 | tse_c08_clusters_045 | Magistratura talabalari a'lo baholar uchun oshirilgan stipendiya oladi. | magistratura talabalari a'lo baholar uchun oshirilgan stipendiya oladi. |
| 46 | tse_c08_clusters_046 | Professor va dotsentlar ilmiy konferensiyada o'z tadqiqotlari natijalarini taqdim etishdi. | professor va dotsentlar ilmiy konferensiyada o'z tadqiqotlari natijalarini taqdim etishdi. |
| 47 | tse_c08_clusters_047 | Yangi mavzuni tushuntirish uchun o'qituvchi proyektor orqali slaydlarni ko'rsatdi. | yangi mavzuni tushuntirish uchun o'qituvchi proyektor orqali slaydlarni ko'rsatdi. |
| 48 | tse_c08_clusters_048 | Konsertdan keyin xonanda muxlislariga o'z portreti tushirilgan plakatlarga imzo qo'yib berdi. | konsertdan keyin xonanda muxlislariga o'z portreti tushirilgan plakatlarga imzo qo'yib berdi. |
| 49 | tse_c08_clusters_049 | Tarjimon matnning kontekstini hisobga olmay, so'zma-so'z tarjima qilgani uchun xatoga yo'l qo'ydi. | tarjimon matnning kontekstini hisobga olmay, so'zma-so'z tarjima qilgani uchun xatoga yo'l qo'ydi. |
| 50 | tse_c08_clusters_050 | Ovoz yozish studiyasida mikrofon, pult va kuchaytirgichlar bitta katta stol ustiga joylashtirilgan. | ovoz yozish studiyasida mikrofon, pult va kuchaytirgichlar bitta katta stol ustiga joylashtirilgan. |
| 51 | tse_c08_clusters_051 | Sun'iy yo'ldoshdan infraqizil spektrda olingan suratlar o'rmon yong'inlarini erta aniqlashga yordam beradi. | sun'iy yo'ldoshdan infraqizil spektrda olingan suratlar o'rmon yong'inlarini erta aniqlashga yordam beradi. |
| 52 | tse_c08_clusters_052 | Elektromobillarni zaryadlash stansiyalari shahar ko'chalarida tobora ko'paymoqda. | elektromobillarni zaryadlash stansiyalari shahar ko'chalarida tobora ko'paymoqda. |
| 53 | tse_c08_clusters_053 | Dehqonlar kombayn bilan bug'doyni o'rib, hosilni don qabul qilish punktiga tashishdi. | dehqonlar kombayn bilan bug'doyni o'rib, hosilni don qabul qilish punktiga tashishdi. |
| 54 | tse_c08_clusters_054 | Onam haftada uch marta fitnes klubiga borib, trener bilan shug'ullanadi. | onam haftada uch marta fitnes klubiga borib, trener bilan shug'ullanadi. |
| 55 | tse_c08_clusters_055 | Yangi stadion atrofida yuguruvchilar uchun maxsus trek qurildi. | yangi stadion atrofida yuguruvchilar uchun maxsus trek qurildi. |
| 56 | tse_c08_clusters_056 | Velosiped sporti bo'yicha musobaqada ishtirokchilar tog'li trassa bo'ylab yuz kilometr masofani bosib o'tishdi. | velosiped sporti bo'yicha musobaqada ishtirokchilar tog'li trassa bo'ylab yuz kilometr masofani bosib o'tishdi. |
| 57 | tse_c08_clusters_057 | Alpinistlar tog' cho'qqisiga chiqish uchun eng qisqa, lekin eng xavfli marshrutni tanlashdi. | alpinistlar tog' cho'qqisiga chiqish uchun eng qisqa, lekin eng xavfli marshrutni tanlashdi. |
| 58 | tse_c08_clusters_058 | Buvimga yozgan xatimni konvertga solib, ekspress pochta orqali jo'natdim. | buvimga yozgan xatimni konvertga solib, ekspress pochta orqali jo'natdim. |
| 59 | tse_c08_clusters_059 | Xorijga sayohatdan oldin pasport muddati va tranzit qoidalarini albatta tekshirib oling. | xorijga sayohatdan oldin pasport muddati va tranzit qoidalarini albatta tekshirib oling. |
| 60 | tse_c08_clusters_060 | Planetariyda bolalar yulduz turkumlarining proyeksiyasini katta gumbaz ostida tomosha qilishdi. | planetariyda bolalar yulduz turkumlarining proyeksiyasini katta gumbaz ostida tomosha qilishdi. |
| 61 | tse_c08_clusters_061 | Kimyo o'qituvchisi probirkani spirt lampasi ustida qizdirib, eritma rangi qanday o'zgarishini ko'rsatdi. | kimyo o'qituvchisi probirkani spirt lampasi ustida qizdirib, eritma rangi qanday o'zgarishini ko'rsatdi. |
| 62 | tse_c08_clusters_062 | Bu fabrikaning tayyor mahsulotlari maxsus kontrakt asosida Yevropa davlatlariga eksport qilinadi. | bu fabrikaning tayyor mahsulotlari maxsus kontrakt asosida yevropa davlatlariga eksport qilinadi. |
| 63 | tse_c08_clusters_063 | Yangi smartfonning displeyi yorqinroq, protsessori esa avvalgisidan ancha tezroq. | yangi smartfonning displeyi yorqinroq, protsessori esa avvalgisidan ancha tezroq. |
| 64 | tse_c08_clusters_064 | Brauzerni yangilaganimdan keyin saytlarning ochilishi tezlashdi. | brauzerni yangilaganimdan keyin saytlarning ochilishi tezlashdi. |
| 65 | tse_c08_clusters_065 \* | Matn faylini saqlashdan oldin shrift o'lchamini kattalashtiring. | matn faylini saqlashdan oldin shrift o'lchamini kattalashtiring. |
| 66 | tse_c08_clusters_066 | Bank kredit kartalari bo'yicha foiz stavkalarini pasaytirdi. | bank kredit kartalari bo'yicha foiz stavkalarini pasaytirdi. |
| 67 | tse_c08_clusters_067 | Ta'lim sohasidagi yangi standart har bir fan bo'yicha aniq test topshiriqlarini nazarda tutadi. | ta'lim sohasidagi yangi standart har bir fan bo'yicha aniq test topshiriqlarini nazarda tutadi. |
| 68 | tse_c08_clusters_068 | Qish kunlari magistral yo'llarda qor tozalovchi traktorlar va greyderlar tun bo'yi ishlaydi. | qish kunlari magistral yo'llarda qor tozalovchi traktorlar va greyderlar tun bo'yi ishlaydi. |
| 69 | tse_c08_clusters_069 | Avtomobil ustaxonasida mexaniklar dvigatelni tekshirib, yangi filtr o'rnatishdi. | avtomobil ustaxonasida mexaniklar dvigatelni tekshirib, yangi filtr o'rnatishdi. |
| 70 | tse_c08_clusters_070 | Shirinliklar do'konida biskvit, kruassan va turli kremli pishiriqlar sotiladi. | shirinliklar do'konida biskvit, kruassan va turli kremli pishiriqlar sotiladi. |
| 71 | tse_c08_clusters_071 | Dorixonadan isitmani tushiruvchi tabletka va bir o'ram steril bint sotib oldim. | dorixonadan isitmani tushiruvchi tabletka va bir o'ram steril bint sotib oldim. |
| 72 | tse_c08_clusters_072 | Hamshira bir martalik shprits yordamida bemorni grippga qarshi emladi. | hamshira bir martalik shprits yordamida bemorni grippga qarshi emladi. |
| 73 | tse_c08_clusters_073 \* | Ilmiy ekspeditsiya a'zolari Orolbo'yi cho'llarida qum bo'ronlarining trayektoriyasini o'rganishdi. | ilmiy ekspeditsiya a'zolari orolbo'yi cho'llarida qum bo'ronlarining trayektoriyasini o'rganishdi. |
| 74 | tse_c08_clusters_074 | Yosh ixtirochilar ko'rgazmasida o'quvchilar konstruktor detallaridan yasalgan dronlarni namoyish qilishdi. | yosh ixtirochilar ko'rgazmasida o'quvchilar konstruktor detallaridan yasalgan dronlarni namoyish qilishdi. |
| 75 | tse_c08_clusters_075 | Nonushtada bir stakan yogurt ichib, asal surtilgan tost yedim. | nonushtada bir stakan yogurt ichib, asal surtilgan tost yedim. |
| 76 | tse_c08_clusters_076 | Kinofestival doirasida mashhur rejissyorlar va aktyorlar bilan ijodiy uchrashuvlar o'tkazildi. | kinofestival doirasida mashhur rejissyorlar va aktyorlar bilan ijodiy uchrashuvlar o'tkazildi. |
| 77 | tse_c08_clusters_077 | Rasm to'garagida bolalar kvadrat va uchburchaklardan abstrakt kompozitsiya yaratishdi. | rasm to'garagida bolalar kvadrat va uchburchaklardan abstrakt kompozitsiya yaratishdi. |
| 78 | tse_c08_clusters_078 | Elektromagnit to'lqinlar spektri radio to'lqinlardan gamma nurlarigacha bo'lgan keng diapazonni qamrab oladi. | elektromagnit to'lqinlar spektri radio to'lqinlardan gamma nurlarigacha bo'lgan keng diapazonni qamrab oladi. |
| 79 | tse_c08_clusters_079 | Ukam sport maktabida boks bilan shug'ullanadi va hech bir mashg'ulotni qoldirmaydi. | ukam sport maktabida boks bilan shug'ullanadi va hech bir mashg'ulotni qoldirmaydi. |
| 80 | tse_c08_clusters_080 | Yozgi ta'tilda biz dengiz bo'yidagi kurortda dam olib, har kuni plyajga tushdik. | yozgi ta'tilda biz dengiz bo'yidagi kurortda dam olib, har kuni plyajga tushdik. |
| 81 | tse_c08_clusters_081 | Kitob ko'rgazmasining stendlarida yangi nashrlar va noyob qo'lyozmalar namoyish etildi. | kitob ko'rgazmasining stendlarida yangi nashrlar va noyob qo'lyozmalar namoyish etildi. |
| 82 | tse_c08_clusters_082 | Samarqanddagi qadimiy obidalarni ta'mirlashda xalqaro ekspertlar va mahalliy ustalar birga ishlamoqda. | samarqanddagi qadimiy obidalarni ta'mirlashda xalqaro ekspertlar va mahalliy ustalar birga ishlamoqda. |
| 83 | tse_c08_clusters_083 | Jaz ansamblida kontrabas, saksofon va barabanlar ajoyib uyg'unlikda yangradi. | jaz ansamblida kontrabas, saksofon va barabanlar ajoyib uyg'unlikda yangradi. |
| 84 | tse_c08_clusters_084 | Gitara chalishni o'rganayotganlar avval oddiy akkordlarni yodlab, so'ng ritmni mashq qiladi. | gitara chalishni o'rganayotganlar avval oddiy akkordlarni yodlab, so'ng ritmni mashq qiladi. |
| 85 | tse_c08_clusters_085 | Elektron kutubxona talabalarga minglab kitob va jurnallarni onlayn o'qish imkonini beradi. | elektron kutubxona talabalarga minglab kitob va jurnallarni onlayn o'qish imkonini beradi. |
| 86 | tse_c08_clusters_086 | Chimyondagi tog' chang'isi trassasida yangi kresloli ko'targich ishga tushirildi. | chimyondagi tog' chang'isi trassasida yangi kresloli ko'targich ishga tushirildi. |
| 87 | tse_c08_clusters_087 | Kichik ukam kosmik kemalar va astronavtlar haqidagi multfilmlarni sevib tomosha qiladi. | kichik ukam kosmik kemalar va astronavtlar haqidagi multfilmlarni sevib tomosha qiladi. |
| 88 | tse_c08_clusters_088 | Kechki ovqatdan so'ng dadam sport yangiliklarida futbol transferlari haqidagi xabarlarni tinglaydi. | kechki ovqatdan so'ng dadam sport yangiliklarida futbol transferlari haqidagi xabarlarni tinglaydi. |
| 89 | tse_c08_clusters_089 | Biologiya darsida o'quvchilar mikroskop ostida barg hujayrasidagi xloroplastlarni kuzatishdi. | biologiya darsida o'quvchilar mikroskop ostida barg hujayrasidagi xloroplastlarni kuzatishdi. |
| 90 | tse_c08_clusters_090 | Styuardessa yo'lovchilarni trap yonida kutib olib, ularga o'rinlarini ko'rsatdi. | styuardessa yo'lovchilarni trap yonida kutib olib, ularga o'rinlarini ko'rsatdi. |
| 91 | tse_c08_clusters_091 | Og'ir atletikachi shtangani ko'tarib, yangi rekord o'rnatdi. | og'ir atletikachi shtangani ko'tarib, yangi rekord o'rnatdi. |
| 92 | tse_c08_clusters_092 | Murabbiy final oldidan jamoaning start tarkibi va o'yin strategiyasini e'lon qildi. | murabbiy final oldidan jamoaning start tarkibi va o'yin strategiyasini e'lon qildi. |
| 93 | tse_c08_clusters_093 | Atom yadrosi proton va neytronlardan tashkil topgan. | atom yadrosi proton va neytronlardan tashkil topgan. |
| 94 | tse_c08_clusters_094 | Akam to'yga kiyish uchun to'q ko'k kostyum va yo'l-yo'l galstuk tanladi. | akam to'yga kiyish uchun to'q ko'k kostyum va yo'l-yo'l galstuk tanladi. |
| 95 | tse_c08_clusters_095 | Mevali kokteyl tayyorlash uchun banan, qulupnay va sutni blenderda aralashtiring. | mevali kokteyl tayyorlash uchun banan, qulupnay va sutni blenderda aralashtiring. |
| 96 | tse_c08_clusters_096 | Ozon qatlami stratosferada joylashgan bo'lib, Yerni ultrabinafsha nurlardan himoya qiladi. | ozon qatlami stratosferada joylashgan bo'lib, yerni ultrabinafsha nurlardan himoya qiladi. |
| 97 | tse_c08_clusters_097 | Printerning kartriji tugagani sababli hisobotni chop eta olmadim. | printerning kartriji tugagani sababli hisobotni chop eta olmadim. |
| 98 | tse_c08_clusters_098 | Ertangi spektaklga chiptalarni oldindan bron qildingizmi? | ertangi spektaklga chiptalarni oldindan bron qildingizmi? |
| 99 | tse_c08_clusters_099 | Metroga kirish uchun transport kartangizni turniket ustidagi skanerga yaqinlashtiring. | metroga kirish uchun transport kartangizni turniket ustidagi skanerga yaqinlashtiring. |
| 100 | tse_c08_clusters_100 | Iltimos, kompyuterni o'chirishdan oldin barcha fayllarni saqlang. | iltimos, kompyuterni o'chirishdan oldin barcha fayllarni saqlang. |

## 9. Uzun gaplar (c09_long, 60 ta gap)

Har bir gap 25-40 so'z.

| № | id | Gap | text_norm (o'qilishi) |
|---:|---|---|---|
| 1 | tse_c09_long_001 \* | Kecha kechqurun kuchli yomg'ir yoqqani sababli ertalab ko'chalar loy-balchiq bo'lib qolgan edi, shuning uchun bolalar rezina etiklarini kiyib, soyabonlarini ham o'zlari bilan olib, maktabga jo'nab ketishdi. | kecha kechqurun kuchli yomg'ir yoqqani sababli ertalab ko'chalar loy-balchiq bo'lib qolgan edi, shuning uchun bolalar rezina etiklarini kiyib, soyabonlarini ham o'zlari bilan olib, maktabga jo'nab ketishdi. |
| 2 | tse_c09_long_002 | Buvim har yili kuz kelishi bilan bog'dagi olma va noklarni terib, ularning bir qismini qishga saqlab qo'yadi, qolganidan esa mazali murabbo tayyorlab, qo'shnilarimiz va qarindoshlarimizga ulashadi. | buvim har yili kuz kelishi bilan bog'dagi olma va noklarni terib, ularning bir qismini qishga saqlab qo'yadi, qolganidan esa mazali murabbo tayyorlab, qo'shnilarimiz va qarindoshlarimizga ulashadi. |
| 3 | tse_c09_long_003 | O'qituvchimiz darsda suv uch xil holatda bo'lishi mumkinligini tushuntirib berganidan keyin, biz kichik guruhlarga bo'linib, muzni isitish orqali uning avval suyuqlikka, so'ngra bug'ga aylanishini o'z ko'zimiz bilan kuzatdik. | o'qituvchimiz darsda suv uch xil holatda bo'lishi mumkinligini tushuntirib berganidan keyin, biz kichik guruhlarga bo'linib, muzni isitish orqali uning avval suyuqlikka, so'ngra bug'ga aylanishini o'z ko'zimiz bilan kuzatdik. |
| 4 | tse_c09_long_004 | Samarqandga birinchi marta borgan sayyohlar Registon maydonidagi madrasalarning ulug'vorligini ko'rib hayratga tushishadi, chunki bu binolar bir necha asr oldin qurilgan bo'lsa ham, hozirgacha o'z go'zalligini yo'qotmagan. | samarqandga birinchi marta borgan sayyohlar registon maydonidagi madrasalarning ulug'vorligini ko'rib hayratga tushishadi, chunki bu binolar bir necha asr oldin qurilgan bo'lsa ham, hozirgacha o'z go'zalligini yo'qotmagan. |
| 5 | tse_c09_long_005 | Onam palov damlayotganda avval go'shtni qizigan yog'da qovurib, keyin to'g'ralgan piyoz bilan sabzini qo'shib zirvak tayyorlaydi, oxirida esa yuvilgan guruchni bir tekis yoyib, qozonning qopqog'ini mahkam yopib qo'yadi. | onam palov damlayotganda avval go'shtni qizigan yog'da qovurib, keyin to'g'ralgan piyoz bilan sabzini qo'shib zirvak tayyorlaydi, oxirida esa yuvilgan guruchni bir tekis yoyib, qozonning qopqog'ini mahkam yopib qo'yadi. |
| 6 | tse_c09_long_006 | Maktabimizning futbol jamoasi mavsum davomida tinmay mashq qilgani va o'yinchilar bir-birini yaxshi tushunishni o'rgangani tufayli, final o'yinida kuchli raqibni ishonchli tarzda mag'lub etib, shahar kubogini qo'lga kiritdi. | maktabimizning futbol jamoasi mavsum davomida tinmay mashq qilgani va o'yinchilar bir-birini yaxshi tushunishni o'rgangani tufayli, final o'yinida kuchli raqibni ishonchli tarzda mag'lub etib, shahar kubogini qo'lga kiritdi. |
| 7 | tse_c09_long_007 | Hozirgi kunda ko'plab odamlar kommunal to'lovlarni telefon orqali amalga oshirishadi, chunki bu usul vaqtni tejaydi va navbatda turishga hojat qoldirmaydi, ammo keksa avlod vakillari hali ham bankka borishni afzal ko'rishadi. | hozirgi kunda ko'plab odamlar kommunal to'lovlarni telefon orqali amalga oshirishadi, chunki bu usul vaqtni tejaydi va navbatda turishga hojat qoldirmaydi, ammo keksa avlod vakillari hali ham bankka borishni afzal ko'rishadi. |
| 8 | tse_c09_long_008 | Bahor kelib, tog' etaklaridagi qorlar eriy boshlaganda, daryo va soylarda suv ko'payadi, qir-adirlar yam-yashil o'tlar bilan qoplanadi va cho'ponlar qo'y-qo'zilarini uzoqdagi yaylovlarga haydab chiqishga tayyorgarlik ko'ra boshlashadi. | bahor kelib, tog' etaklaridagi qorlar eriy boshlaganda, daryo va soylarda suv ko'payadi, qir-adirlar yam-yashil o'tlar bilan qoplanadi va cho'ponlar qo'y-qo'zilarini uzoqdagi yaylovlarga haydab chiqishga tayyorgarlik ko'ra boshlashadi. |
| 9 | tse_c09_long_009 | Yangi ishga kirgan yosh muhandis birinchi oylarda tajribali hamkasblaridan ko'p narsani o'rgandi, ular unga murakkab chizmalarni o'qishni, xatolarni o'z vaqtida topishni va loyiha muddatlarini to'g'ri rejalashtirishni sabr bilan o'rgatishdi. | yangi ishga kirgan yosh muhandis birinchi oylarda tajribali hamkasblaridan ko'p narsani o'rgandi, ular unga murakkab chizmalarni o'qishni, xatolarni o'z vaqtida topishni va loyiha muddatlarini to'g'ri rejalashtirishni sabr bilan o'rgatishdi. |
| 10 | tse_c09_long_010 | Navro'z bayrami kunlarida mahallamizda katta qozonlarda sumalak pishiriladi, ayollar tun bo'yi uni navbatma-navbat kavlab, qo'shiq aytishadi, bolalar esa ertalab birinchi bo'lib shirin sumalakdan tatib ko'rishni intiq kutishadi. | navro'z bayrami kunlarida mahallamizda katta qozonlarda sumalak pishiriladi, ayollar tun bo'yi uni navbatma-navbat kavlab, qo'shiq aytishadi, bolalar esa ertalab birinchi bo'lib shirin sumalakdan tatib ko'rishni intiq kutishadi. |
| 11 | tse_c09_long_011 | Shifokorlar har kuni kamida yarim soat toza havoda yurishni, ko'proq sabzavot va meva iste'mol qilishni hamda kechasi yetarlicha uxlashni maslahat berishadi, chunki bu oddiy odatlar ko'plab kasalliklarning oldini olishga yordam beradi. | shifokorlar har kuni kamida yarim soat toza havoda yurishni, ko'proq sabzavot va meva iste'mol qilishni hamda kechasi yetarlicha uxlashni maslahat berishadi, chunki bu oddiy odatlar ko'plab kasalliklarning oldini olishga yordam beradi. |
| 12 | tse_c09_long_012 | Amir Temur davrida Samarqand nafaqat davlat poytaxti, balki ilm-fan va hunarmandchilik markazi ham bo'lgan, chunki o'sha paytda shaharga turli o'lkalardan mohir ustalar, me'morlar va olimlar olib kelingan, ular yaratgan obidalar esa bugungi kungacha shahar ko'rkiga ko'rk qo'shib turibdi. | amir temur davrida samarqand nafaqat davlat poytaxti, balki ilm-fan va hunarmandchilik markazi ham bo'lgan, chunki o'sha paytda shaharga turli o'lkalardan mohir ustalar, me'morlar va olimlar olib kelingan, ular yaratgan obidalar esa bugungi kungacha shahar ko'rkiga ko'rk qo'shib turibdi. |
| 13 | tse_c09_long_013 | Mirzo Ulug'bek o'z rasadxonasida ko'p yillar davomida osmon jismlarini kuzatib, mingdan ortiq yulduzning o'rnini aniqlagan, u tuzgan jadvallar esa keyinchalik boshqa mamlakatlar olimlari tomonidan ham yuqori baholangan. | mirzo ulug'bek o'z rasadxonasida ko'p yillar davomida osmon jismlarini kuzatib, mingdan ortiq yulduzning o'rnini aniqlagan, u tuzgan jadvallar esa keyinchalik boshqa mamlakatlar olimlari tomonidan ham yuqori baholangan. |
| 14 | tse_c09_long_014 | Ertalab ishga ketayotganimda avtobus odatdagidan kech kelgani va yo'lda katta tirbandlik bo'lgani sababli, ofisga deyarli yarim soat kechikib bordim, lekin rahbarim vaziyatni tushunib, menga hech narsa demadi. | ertalab ishga ketayotganimda avtobus odatdagidan kech kelgani va yo'lda katta tirbandlik bo'lgani sababli, ofisga deyarli yarim soat kechikib bordim, lekin rahbarim vaziyatni tushunib, menga hech narsa demadi. |
| 15 | tse_c09_long_015 | Shahrimizda har yili bahorda o'tkaziladigan ko'kalamzorlashtirish tadbirida maktab o'quvchilari, talabalar va keksalar birgalikda yuzlab ko'chat o'tqazishadi, keyin esa yoz bo'yi ularni muntazam sug'orib, parvarish qilib borishadi, natijada bir necha yildan so'ng bo'm-bo'sh maydonlar o'rnida soya-salqin xiyobonlar paydo bo'ladi. | shahrimizda har yili bahorda o'tkaziladigan ko'kalamzorlashtirish tadbirida maktab o'quvchilari, talabalar va keksalar birgalikda yuzlab ko'chat o'tqazishadi, keyin esa yoz bo'yi ularni muntazam sug'orib, parvarish qilib borishadi, natijada bir necha yildan so'ng bo'm-bo'sh maydonlar o'rnida soya-salqin xiyobonlar paydo bo'ladi. |
| 16 | tse_c09_long_016 | Kitob o'qishni yaxshi ko'radigan singlim har oy kutubxonadan kamida to'rtta kitob olib keladi va ularni o'qib bo'lgach, o'ziga eng yoqqan qahramonlar haqida kundaligiga qisqacha fikrlarini yozib qo'yadi. | kitob o'qishni yaxshi ko'radigan singlim har oy kutubxonadan kamida to'rtta kitob olib keladi va ularni o'qib bo'lgach, o'ziga eng yoqqan qahramonlar haqida kundaligiga qisqacha fikrlarini yozib qo'yadi. |
| 17 | tse_c09_long_017 | Uzum yig'im-terimi boshlanishidan oldin bog'bonlar tokzorlardagi hosilni sinchiklab ko'zdan kechirishadi, savatlar va qutilarni tayyorlab qo'yishadi hamda ob-havo ma'lumotlarini kuzatib, terimni qaysi kundan boshlash qulayligini oldindan belgilab olishadi. | uzum yig'im-terimi boshlanishidan oldin bog'bonlar tokzorlardagi hosilni sinchiklab ko'zdan kechirishadi, savatlar va qutilarni tayyorlab qo'yishadi hamda ob-havo ma'lumotlarini kuzatib, terimni qaysi kundan boshlash qulayligini oldindan belgilab olishadi. |
| 18 | tse_c09_long_018 | Sun'iy intellekt texnologiyalari tez rivojlanayotgan bugungi kunda odamlar avvalo tanqidiy fikrlashni va ma'lumotlarning ishonchliligini tekshirishni o'rganishi kerak, aks holda internetdagi har qanday xabarga ko'r-ko'rona ishonish xavfi tobora ortib boradi. | sun'iy intellekt texnologiyalari tez rivojlanayotgan bugungi kunda odamlar avvalo tanqidiy fikrlashni va ma'lumotlarning ishonchliligini tekshirishni o'rganishi kerak, aks holda internetdagi har qanday xabarga ko'r-ko'rona ishonish xavfi tobora ortib boradi. |
| 19 | tse_c09_long_019 | Toshkentdan Buxoroga tezyurar poyezdda yo'l olganimizda, deraza ortida cho'zilib yotgan keng dalalar, kichik qishloqlar va uzoqdagi qumtepalarni tomosha qilib, vaqt qanday o'tib ketganini sezmay ham qoldik. | toshkentdan buxoroga tezyurar poyezdda yo'l olganimizda, deraza ortida cho'zilib yotgan keng dalalar, kichik qishloqlar va uzoqdagi qumtepalarni tomosha qilib, vaqt qanday o'tib ketganini sezmay ham qoldik. |
| 20 | tse_c09_long_020 | Qish juda sovuq kelgan yili tog'li qishloqlarda qor shu qadar ko'p yog'diki, ba'zi yo'llar bir necha kun yopilib qoldi va aholi oziq-ovqat hamda yoqilg'ini oldindan g'amlab qo'yganidan xursand bo'ldi. | qish juda sovuq kelgan yili tog'li qishloqlarda qor shu qadar ko'p yog'diki, ba'zi yo'llar bir necha kun yopilib qoldi va aholi oziq-ovqat hamda yoqilg'ini oldindan g'amlab qo'yganidan xursand bo'ldi. |
| 21 | tse_c09_long_021 | Universitetga kirish imtihonlariga tayyorlanayotgan akam kunduzi matematika va fizikadan masalalar yechar, kechqurun esa ingliz tilidan yangi so'zlar yodlab, bilimini sinash uchun o'tgan yillardagi test savollari ustida ishlardi. | universitetga kirish imtihonlariga tayyorlanayotgan akam kunduzi matematika va fizikadan masalalar yechar, kechqurun esa ingliz tilidan yangi so'zlar yodlab, bilimini sinash uchun o'tgan yillardagi test savollari ustida ishlardi. |
| 22 | tse_c09_long_022 | Marg'ilonlik hunarmandlar atlas tayyorlashda ipak iplarini avval tabiiy bo'yoqlar bilan bo'yab, so'ngra ularni dastgohda to'qishadi, shu sababli har bir mato o'ziga xos naqshi va yorqin ranglari bilan ajralib turadi. | marg'ilonlik hunarmandlar atlas tayyorlashda ipak iplarini avval tabiiy bo'yoqlar bilan bo'yab, so'ngra ularni dastgohda to'qishadi, shu sababli har bir mato o'ziga xos naqshi va yorqin ranglari bilan ajralib turadi. |
| 23 | tse_c09_long_023 | Tandirda non yopish uchun xamir kechqurun qorilib, tun bo'yi oshishi uchun iliq joyda qoldiriladi, ertalab esa undan dumaloq zuvalalar yasalib, ustiga kunjut sepiladi va ular qizigan tandir devoriga yopishtiriladi. | tandirda non yopish uchun xamir kechqurun qorilib, tun bo'yi oshishi uchun iliq joyda qoldiriladi, ertalab esa undan dumaloq zuvalalar yasalib, ustiga kunjut sepiladi va ular qizigan tandir devoriga yopishtiriladi. |
| 24 | tse_c09_long_024 | Shaxmat to'garagiga qatnay boshlagan ukam dastlab ko'p yutqazgan bo'lsa ham, har bir mag'lubiyatdan keyin murabbiyi bilan xatolarini tahlil qilib borgani uchun, bir yil o'tib shahar musobaqasida faxrli uchinchi o'rinni egalladi. | shaxmat to'garagiga qatnay boshlagan ukam dastlab ko'p yutqazgan bo'lsa ham, har bir mag'lubiyatdan keyin murabbiyi bilan xatolarini tahlil qilib borgani uchun, bir yil o'tib shahar musobaqasida faxrli uchinchi o'rinni egalladi. |
| 25 | tse_c09_long_025 | Yangi olgan telefonim ikki kun o'tmasdan ishlamay qolgani uchun uni do'konga qaytarib olib bordim, sotuvchi esa u kafolat ostida ekanini aytib, uni hech qanday to'lovsiz yangisiga almashtirib berdi. | yangi olgan telefonim ikki kun o'tmasdan ishlamay qolgani uchun uni do'konga qaytarib olib bordim, sotuvchi esa u kafolat ostida ekanini aytib, uni hech qanday to'lovsiz yangisiga almashtirib berdi. |
| 26 | tse_c09_long_026 | Orol dengizining so'nggi o'n yilliklar davomida tobora qurib borishi atrofdagi hududlarning iqlimiga jiddiy ta'sir ko'rsatgan, shuning uchun olimlar sho'rlangan yerlarni tiklash maqsadida qurg'oqchilikka chidamli butalar va saksovul ekishni tavsiya qilishmoqda. | orol dengizining so'nggi o'n yilliklar davomida tobora qurib borishi atrofdagi hududlarning iqlimiga jiddiy ta'sir ko'rsatgan, shuning uchun olimlar sho'rlangan yerlarni tiklash maqsadida qurg'oqchilikka chidamli butalar va saksovul ekishni tavsiya qilishmoqda. |
| 27 | tse_c09_long_027 | Opamning to'yiga tayyorgarlik ko'rish uchun bir oy oldin butun oila bo'lib yig'ildik, mehmonlar ro'yxatini tuzdik, dasturxon uchun taomlarni tanladik va uzoq shaharlarda yashaydigan qarindoshlarimizga taklifnomalarni o'z vaqtida yubordik. | opamning to'yiga tayyorgarlik ko'rish uchun bir oy oldin butun oila bo'lib yig'ildik, mehmonlar ro'yxatini tuzdik, dasturxon uchun taomlarni tanladik va uzoq shaharlarda yashaydigan qarindoshlarimizga taklifnomalarni o'z vaqtida yubordik. |
| 28 | tse_c09_long_028 | Yorug'lik tovushga qaraganda ancha tez tarqalgani sababli, biz avval chaqmoq chaqnaganini ko'ramiz, momaqaldiroq gumburlashini esa bir necha soniyadan keyin eshitamiz va shu orqali bo'ron qanchalik uzoqda ekanini taxminan bilib olishimiz mumkin. | yorug'lik tovushga qaraganda ancha tez tarqalgani sababli, biz avval chaqmoq chaqnaganini ko'ramiz, momaqaldiroq gumburlashini esa bir necha soniyadan keyin eshitamiz va shu orqali bo'ron qanchalik uzoqda ekanini taxminan bilib olishimiz mumkin. |
| 29 | tse_c09_long_029 | Yakshanba kunlari shahar bog'ida odam juda ko'p bo'ladi: kimdir velosiped haydaydi, kimdir ko'l bo'yida kitob o'qiydi, bolalar esa attraksionlarda aylanib, muzqaymoq yeb, ota-onalari bilan quvnoq vaqt o'tkazishadi. | yakshanba kunlari shahar bog'ida odam juda ko'p bo'ladi: kimdir velosiped haydaydi, kimdir ko'l bo'yida kitob o'qiydi, bolalar esa attraksionlarda aylanib, muzqaymoq yeb, ota-onalari bilan quvnoq vaqt o'tkazishadi. |
| 30 | tse_c09_long_030 | Agar shifokor sizga antibiotik buyurgan bo'lsa, o'zingizni yaxshi his qila boshlaganingizda ham dori ichishni to'xtatmasdan, belgilangan davolash kursini oxirigacha davom ettirishingiz kerak, aks holda kasallik qaytadan kuchayishi mumkin. | agar shifokor sizga antibiotik buyurgan bo'lsa, o'zingizni yaxshi his qila boshlaganingizda ham dori ichishni to'xtatmasdan, belgilangan davolash kursini oxirigacha davom ettirishingiz kerak, aks holda kasallik qaytadan kuchayishi mumkin. |
| 31 | tse_c09_long_031 | Bolaligimda yozgi ta'tilni doim qishloqdagi bobomlarnikida o'tkazardim, u yerda erta tongda buvimga yordamlashib sigir sog'ishni, tushda ariqda cho'milishni, kechqurun esa so'rida yotib yulduzlarni sanashni juda yaxshi ko'rardim. | bolaligimda yozgi ta'tilni doim qishloqdagi bobomlarnikida o'tkazardim, u yerda erta tongda buvimga yordamlashib sigir sog'ishni, tushda ariqda cho'milishni, kechqurun esa so'rida yotib yulduzlarni sanashni juda yaxshi ko'rardim. |
| 32 | tse_c09_long_032 | Bozorga borganimda sotuvchilar bilan savdolashishni unchalik uddalay olmayman, shuning uchun onam menga har safar ro'yxat tuzib berib, qaysi mahsulotni taxminan qancha narxda olish kerakligini oldindan tushuntirib qo'yadi. | bozorga borganimda sotuvchilar bilan savdolashishni unchalik uddalay olmayman, shuning uchun onam menga har safar ro'yxat tuzib berib, qaysi mahsulotni taxminan qancha narxda olish kerakligini oldindan tushuntirib qo'yadi. |
| 33 | tse_c09_long_033 | Siz hech o'ylab ko'rganmisiz, nega kuz kelishi bilan ko'pchilik daraxtlarning barglari sarg'ayib to'kiladi, archa va qarag'ay kabi ignabargli daraxtlar esa qattiq sovuqlarda ham yam-yashil bo'lib turaveradi? | siz hech o'ylab ko'rganmisiz, nega kuz kelishi bilan ko'pchilik daraxtlarning barglari sarg'ayib to'kiladi, archa va qarag'ay kabi ignabargli daraxtlar esa qattiq sovuqlarda ham yam-yashil bo'lib turaveradi? |
| 34 | tse_c09_long_034 | Pandemiya davrida ko'plab maktab va universitetlar masofaviy ta'limga o'tishga majbur bo'ldi, bu esa o'qituvchilardan yangi raqamli vositalarni qisqa vaqt ichida o'zlashtirishni va darslarni butunlay boshqacha tarzda tashkil etishni talab qildi. | pandemiya davrida ko'plab maktab va universitetlar masofaviy ta'limga o'tishga majbur bo'ldi, bu esa o'qituvchilardan yangi raqamli vositalarni qisqa vaqt ichida o'zlashtirishni va darslarni butunlay boshqacha tarzda tashkil etishni talab qildi. |
| 35 | tse_c09_long_035 | Bizning hovlimizda yashaydigan oppoq mushuk har kuni kechqurun ostonada o'tirib, otamning ishdan qaytishini kutadi va darvoza ochilishi bilan uning oyoqlariga suykalib, qorni ochligini bildirish uchun miyovlay boshlaydi. | bizning hovlimizda yashaydigan oppoq mushuk har kuni kechqurun ostonada o'tirib, otamning ishdan qaytishini kutadi va darvoza ochilishi bilan uning oyoqlariga suykalib, qorni ochligini bildirish uchun miyovlay boshlaydi. |
| 36 | tse_c09_long_036 | Xivadagi Ichan qal'a majmuasi baland loy devorlar bilan o'ralgan bo'lib, uning tor ko'chalari bo'ylab yurganingizda o'zingizni go'yo bir necha asr orqaga qaytib, qadimiy madrasalar va minoralar orasida sayr qilayotgandek his qilasiz. | xivadagi ichan qal'a majmuasi baland loy devorlar bilan o'ralgan bo'lib, uning tor ko'chalari bo'ylab yurganingizda o'zingizni go'yo bir necha asr orqaga qaytib, qadimiy madrasalar va minoralar orasida sayr qilayotgandek his qilasiz. |
| 37 | tse_c09_long_037 | Loyiha muddati yaqinlashib qolgani sababli jamoamiz a'zolari bilan bir hafta davomida kechgacha ishladik va hamma o'z vazifasini mas'uliyat bilan bajargani tufayli, ishni belgilangan kundan bir kun oldin topshirishga muvaffaq bo'ldik. | loyiha muddati yaqinlashib qolgani sababli jamoamiz a'zolari bilan bir hafta davomida kechgacha ishladik va hamma o'z vazifasini mas'uliyat bilan bajargani tufayli, ishni belgilangan kundan bir kun oldin topshirishga muvaffaq bo'ldik. |
| 38 | tse_c09_long_038 | Chet tilini o'rganayotgan odam xato qilishdan qo'rqmasligi kerak, chunki suhbat davomida yo'l qo'yilgan har bir kichik xato keyinchalik to'g'ri gapirishni o'rganishga yordam beradigan qimmatli tajriba bo'lib qoladi. | chet tilini o'rganayotgan odam xato qilishdan qo'rqmasligi kerak, chunki suhbat davomida yo'l qo'yilgan har bir kichik xato keyinchalik to'g'ri gapirishni o'rganishga yordam beradigan qimmatli tajriba bo'lib qoladi. |
| 39 | tse_c09_long_039 | Inson birinchi marta Oyga qadam qo'yganida butun dunyo bo'ylab millionlab odamlar bu voqeani televizor orqali hayajon bilan kuzatgan va o'sha kun, ko'pchilikning fikricha, fan va texnika tarixidagi eng muhim kunlardan biri sifatida xotiralarda qolgan. | inson birinchi marta oyga qadam qo'yganida butun dunyo bo'ylab millionlab odamlar bu voqeani televizor orqali hayajon bilan kuzatgan va o'sha kun, ko'pchilikning fikricha, fan va texnika tarixidagi eng muhim kunlardan biri sifatida xotiralarda qolgan. |
| 40 | tse_c09_long_040 | Otam nafaqaga chiqqanidan keyin hovlining bir chetida kichik issiqxona qurib, u yerda pomidor, bodring va turli ko'katlar yetishtira boshladi, endi esa qishda ham dasturxonimizdan yangi uzilgan sabzavotlar arimaydi. | otam nafaqaga chiqqanidan keyin hovlining bir chetida kichik issiqxona qurib, u yerda pomidor, bodring va turli ko'katlar yetishtira boshladi, endi esa qishda ham dasturxonimizdan yangi uzilgan sabzavotlar arimaydi. |
| 41 | tse_c09_long_041 | Diplom ishini yozayotgan talaba kerakli manbalarni topish uchun bir necha hafta kutubxonada o'tirdi, eski jurnallarni varaqladi va ilmiy rahbari bilan maslahatlashib, tadqiqot rejasini qayta-qayta ko'rib chiqdi. | diplom ishini yozayotgan talaba kerakli manbalarni topish uchun bir necha hafta kutubxonada o'tirdi, eski jurnallarni varaqladi va ilmiy rahbari bilan maslahatlashib, tadqiqot rejasini qayta-qayta ko'rib chiqdi. |
| 42 | tse_c09_long_042 | Yozning eng issiq kunlarida suv tanqisligi sezila boshlagani uchun mahalla faollari xonadonma-xonadon yurib, aholini ekinlarni faqat kechqurun sug'orishga, quvurlardagi teshiklarni o'z vaqtida tuzatishga va suvni isrof qilmaslikka chaqirishdi. | yozning eng issiq kunlarida suv tanqisligi sezila boshlagani uchun mahalla faollari xonadonma-xonadon yurib, aholini ekinlarni faqat kechqurun sug'orishga, quvurlardagi teshiklarni o'z vaqtida tuzatishga va suvni isrof qilmaslikka chaqirishdi. |
| 43 | tse_c09_long_043 | Dutor chalishni o'rganmoqchi bo'lgan qizim har kuni maktabdan qaytgach bir soat mashq qiladi, ustozi esa unga avval oddiy kuylarni, so'ngra qadimiy maqom yo'llarini asta-sekin o'rgatib bormoqda. | dutor chalishni o'rganmoqchi bo'lgan qizim har kuni maktabdan qaytgach bir soat mashq qiladi, ustozi esa unga avval oddiy kuylarni, so'ngra qadimiy maqom yo'llarini asta-sekin o'rgatib bormoqda. |
| 44 | tse_c09_long_044 | Haydovchilar qishda yo'llar muzlab qolganida tezlikni kamaytirishi, oldidagi mashinadan yetarlicha masofa saqlashi va keskin tormoz bermasligi lozim, chunki sirpanchiq yo'lda avtomobilni boshqarish odatdagidan ancha qiyinlashadi va kichik xato ham jiddiy oqibatlarga olib kelishi mumkin. | haydovchilar qishda yo'llar muzlab qolganida tezlikni kamaytirishi, oldidagi mashinadan yetarlicha masofa saqlashi va keskin tormoz bermasligi lozim, chunki sirpanchiq yo'lda avtomobilni boshqarish odatdagidan ancha qiyinlashadi va kichik xato ham jiddiy oqibatlarga olib kelishi mumkin. |
| 45 | tse_c09_long_045 | Quyoshli kunlar ko'p bo'lgan hududlarda uylarning tomiga quyosh panellari o'rnatish tobora ommalashib bormoqda, chunki ular oilaning elektr energiyasiga ketadigan xarajatlarini sezilarli darajada kamaytiradi va atrof-muhitni ifloslantirmaydi. | quyoshli kunlar ko'p bo'lgan hududlarda uylarning tomiga quyosh panellari o'rnatish tobora ommalashib bormoqda, chunki ular oilaning elektr energiyasiga ketadigan xarajatlarini sezilarli darajada kamaytiradi va atrof-muhitni ifloslantirmaydi. |
| 46 | tse_c09_long_046 | Ko'p yillar oldin boshqa shaharga ko'chib ketgan maktabdoshim bilan yaqinda ijtimoiy tarmoq orqali qayta topishib, uzoq suhbatlashdik va keyingi yozda albatta uchrashib, eski ustozlarimizdan birga xabar olishga kelishib oldik. | ko'p yillar oldin boshqa shaharga ko'chib ketgan maktabdoshim bilan yaqinda ijtimoiy tarmoq orqali qayta topishib, uzoq suhbatlashdik va keyingi yozda albatta uchrashib, eski ustozlarimizdan birga xabar olishga kelishib oldik. |
| 47 | tse_c09_long_047 | Asalarilar gullardan nektar yig'ib, uni uyaga olib kelgach, quyuq va shirin asalga aylantiradi, shu bilan birga ular o'simliklarni changlatib, ko'plab meva va sabzavot ekinlarining hosildorligini oshirishga yordam beradi. | asalarilar gullardan nektar yig'ib, uni uyaga olib kelgach, quyuq va shirin asalga aylantiradi, shu bilan birga ular o'simliklarni changlatib, ko'plab meva va sabzavot ekinlarining hosildorligini oshirishga yordam beradi. |
| 48 | tse_c09_long_048 | Dasturchi yangi ilovani foydalanuvchilarga taqdim etishdan oldin uni turli qurilmalarda sinab ko'radi, topilgan xatolarni tuzatadi va ilova sekin ishlamasligi hamda shaxsiy ma'lumotlarni xavfsiz saqlashi uchun kodni qayta tekshiradi. | dasturchi yangi ilovani foydalanuvchilarga taqdim etishdan oldin uni turli qurilmalarda sinab ko'radi, topilgan xatolarni tuzatadi va ilova sekin ishlamasligi hamda shaxsiy ma'lumotlarni xavfsiz saqlashi uchun kodni qayta tekshiradi. |
| 49 | tse_c09_long_049 | Yangi yil arafasida shahar markazidagi maydon chiroqlar bilan bezatiladi, katta archa o'rnatiladi va kechqurun u yerga yig'ilgan odamlar musiqa tinglab, bir-birini kirib kelayotgan yil bilan tabriklab, tun yarmigacha sayr qilishadi. | yangi yil arafasida shahar markazidagi maydon chiroqlar bilan bezatiladi, katta archa o'rnatiladi va kechqurun u yerga yig'ilgan odamlar musiqa tinglab, bir-birini kirib kelayotgan yil bilan tabriklab, tun yarmigacha sayr qilishadi. |
| 50 | tse_c09_long_050 | Chimyon tog'lari Toshkentdan unchalik uzoq bo'lmagani uchun dam olish kunlari ko'plab oilalar u yerga borib, qishda chang'i uchishadi, yozda esa salqin havoda piyoda sayr qilib, tog' daryolari bo'yida hordiq chiqarishadi. | chimyon tog'lari toshkentdan unchalik uzoq bo'lmagani uchun dam olish kunlari ko'plab oilalar u yerga borib, qishda chang'i uchishadi, yozda esa salqin havoda piyoda sayr qilib, tog' daryolari bo'yida hordiq chiqarishadi. |
| 51 | tse_c09_long_051 | Iqtisodchilarning fikricha, har bir oila oylik daromadining kamida o'ndan bir qismini kutilmagan xarajatlar uchun chetga olib qo'yishi kerak, chunki bunday jamg'arma qiyin paytlarda qarz olishga ehtiyoj qoldirmaydi. | iqtisodchilarning fikricha, har bir oila oylik daromadining kamida o'ndan bir qismini kutilmagan xarajatlar uchun chetga olib qo'yishi kerak, chunki bunday jamg'arma qiyin paytlarda qarz olishga ehtiyoj qoldirmaydi. |
| 52 | tse_c09_long_052 | Teatrga birinchi marta borgan jiyanim spektakl davomida sahnadagi aktyorlarning har bir harakatini diqqat bilan kuzatib o'tirdi, tomosha tugagach esa uyga qaytguncha ko'rgan voqealari haqida to'xtovsiz gapirib bordi. | teatrga birinchi marta borgan jiyanim spektakl davomida sahnadagi aktyorlarning har bir harakatini diqqat bilan kuzatib o'tirdi, tomosha tugagach esa uyga qaytguncha ko'rgan voqealari haqida to'xtovsiz gapirib bordi. |
| 53 | tse_c09_long_053 | Ko'ngilli talabalar har shanba kuni shahar kasalxonasining bolalar bo'limiga borib, kichik bemorlarga ertak o'qib berishadi, ular bilan rasm chizishadi va shu tariqa ularning kayfiyatini ko'tarishga harakat qilishadi. | ko'ngilli talabalar har shanba kuni shahar kasalxonasining bolalar bo'limiga borib, kichik bemorlarga ertak o'qib berishadi, ular bilan rasm chizishadi va shu tariqa ularning kayfiyatini ko'tarishga harakat qilishadi. |
| 54 | tse_c09_long_054 | Qadimda Buyuk Ipak yo'li orqali Xitoydan G'arbga ipak, chinni va ziravorlar olib borilgan, karvonlar esa yo'l-yo'lakay O'rta Osiyo shaharlarida to'xtab, nafaqat savdo qilgan, balki turli xalqlarning bilim va urf-odatlarini ham tarqatgan. | qadimda buyuk ipak yo'li orqali xitoydan g'arbga ipak, chinni va ziravorlar olib borilgan, karvonlar esa yo'l-yo'lakay o'rta osiyo shaharlarida to'xtab, nafaqat savdo qilgan, balki turli xalqlarning bilim va urf-odatlarini ham tarqatgan. |
| 55 | tse_c09_long_055 | Imtihon arafasida tong otguncha uxlamay dars qilish unchalik foydali emas, chunki charchagan miya yangi ma'lumotni yaxshi eslab qololmaydi va ertasi kuni odam diqqatini bir joyga jamlay olmay qiynaladi. | imtihon arafasida tong otguncha uxlamay dars qilish unchalik foydali emas, chunki charchagan miya yangi ma'lumotni yaxshi eslab qololmaydi va ertasi kuni odam diqqatini bir joyga jamlay olmay qiynaladi. |
| 56 | tse_c09_long_056 | Ob-havo ma'lumotlariga ko'ra, ertaga kunduzi osmon ochiq bo'lib, havo ancha isiydi, ammo kechga tomon shimoldan kuchli shamol esishi va ayrim tumanlarda qisqa muddatli yomg'ir yog'ishi kutilmoqda. | ob-havo ma'lumotlariga ko'ra, ertaga kunduzi osmon ochiq bo'lib, havo ancha isiydi, ammo kechga tomon shimoldan kuchli shamol esishi va ayrim tumanlarda qisqa muddatli yomg'ir yog'ishi kutilmoqda. |
| 57 | tse_c09_long_057 | O'zbek xonadonlarida mehmon kelganda dasturxonga avval non, choy va shirinliklar qo'yiladi, so'ngra issiq taom tortiladi, mezbonlar esa mehmon o'zini uydagidek erkin his qilishi uchun barcha qulayliklarni yaratishga intilishadi. | o'zbek xonadonlarida mehmon kelganda dasturxonga avval non, choy va shirinliklar qo'yiladi, so'ngra issiq taom tortiladi, mezbonlar esa mehmon o'zini uydagidek erkin his qilishi uchun barcha qulayliklarni yaratishga intilishadi. |
| 58 | tse_c09_long_058 | Rishtonda yasalgan sopol idishlar moviy va yashil ranglardagi nafis naqshlari bilan ko'plab mamlakatlarda ham mashhur bo'lib, mahalliy kulollar bu nozik hunarning sirlarini asrlar davomida otadan o'g'ilga o'tkazib kelishgan. | rishtonda yasalgan sopol idishlar moviy va yashil ranglardagi nafis naqshlari bilan ko'plab mamlakatlarda ham mashhur bo'lib, mahalliy kulollar bu nozik hunarning sirlarini asrlar davomida otadan o'g'ilga o'tkazib kelishgan. |
| 59 | tse_c09_long_059 | Oilaviy kengashda yangi uyga ko'chib o'tishni yozgacha kechiktirishga qaror qildik, chunki shunda bolalar o'quv yilini eski maktabda tugatib olishadi, biz esa ta'mirlash ishlarini shoshilmasdan, sifatli qilib bajarishga ulguramiz. | oilaviy kengashda yangi uyga ko'chib o'tishni yozgacha kechiktirishga qaror qildik, chunki shunda bolalar o'quv yilini eski maktabda tugatib olishadi, biz esa ta'mirlash ishlarini shoshilmasdan, sifatli qilib bajarishga ulguramiz. |
| 60 | tse_c09_long_060 | Bobom bilan dam olish kuni tong saharda ko'l bo'yiga baliq oviga borganimizda, u menga qarmoqni qanday tashlashni, sabr bilan kutishni va tutilgan mayda baliqlarni yana suvga qo'yib yuborishni o'rgatdi. | bobom bilan dam olish kuni tong saharda ko'l bo'yiga baliq oviga borganimizda, u menga qarmoqni qanday tashlashni, sabr bilan kutishni va tutilgan mayda baliqlarni yana suvga qo'yib yuborishni o'rgatdi. |

## 10. Atoqli otlar (c10_names, 100 ta gap)

Har gapda kamida 2 ta atoqli ot: o'zbek, rus va boshqa tillardan kirgan nomlar, standart o'zbek lotin yozuvida.

| № | id | Gap | text_norm (o'qilishi) |
|---:|---|---|---|
| 1 | tse_c10_names_001 | Samarqand va Buxoro qadimda Buyuk ipak yo'li ustidagi eng gavjum shaharlardan bo'lgan. | samarqand va buxoro qadimda buyuk ipak yo'li ustidagi eng gavjum shaharlardan bo'lgan. |
| 2 | tse_c10_names_002 | Mirzo Ulug'bek Samarqandda qurdirgan rasadxonada mingdan ortiq yulduzning jadvali tuzilgan. | mirzo ulug'bek samarqandda qurdirgan rasadxonada mingdan ortiq yulduzning jadvali tuzilgan. |
| 3 | tse_c10_names_003 | Alisher Navoiy beshta dostondan iborat Xamsa asarini Hirotda yaratgan. | alisher navoiy beshta dostondan iborat xamsa asarini hirotda yaratgan. |
| 4 | tse_c10_names_004 | Abu Ali ibn Sino Buxoro yaqinidagi Afshona qishlog'ida tug'ilgan. | abu ali ibn sino buxoro yaqinidagi afshona qishlog'ida tug'ilgan. |
| 5 | tse_c10_names_005 | Zahiriddin Muhammad Bobur Andijonda tug'ilgan va Boburnoma asarini yozib qoldirgan. | zahiriddin muhammad bobur andijonda tug'ilgan va boburnoma asarini yozib qoldirgan. |
| 6 | tse_c10_names_006 | Amir Temur Shahrisabz yaqinida tug'ilgan, shahardagi Oqsaroy qoldiqlari hozirgacha saqlanib qolgan. | amir temur shahrisabz yaqinida tug'ilgan, shahardagi oqsaroy qoldiqlari hozirgacha saqlanib qolgan. |
| 7 | tse_c10_names_007 | Samarqanddagi Registon maydonida Ulug'bek, Sherdor va Tillakori madrasalari joylashgan. | samarqanddagi registon maydonida ulug'bek, sherdor va tillakori madrasalari joylashgan. |
| 8 | tse_c10_names_008 | Siz Samarqanddagi Shohi Zinda majmuasini ko'rganmisiz? | siz samarqanddagi shohi zinda majmuasini ko'rganmisiz? |
| 9 | tse_c10_names_009 | Xiva shahridagi Ichan qal'a ochiq osmon ostidagi muzey deb ataladi. | xiva shahridagi ichan qal'a ochiq osmon ostidagi muzey deb ataladi. |
| 10 | tse_c10_names_010 | Farg'ona vodiysidagi Rishton sopollari va Marg'ilon atlasi butun dunyoga mashhur. | farg'ona vodiysidagi rishton sopollari va marg'ilon atlasi butun dunyoga mashhur. |
| 11 | tse_c10_names_011 | Qo'qondagi Xudoyorxon o'rdasi bugungi kunda o'lkashunoslik muzeyi sifatida ishlaydi. | qo'qondagi xudoyorxon o'rdasi bugungi kunda o'lkashunoslik muzeyi sifatida ishlaydi. |
| 12 | tse_c10_names_012 | Amudaryo va Sirdaryo suvlari bir vaqtlar Orol dengiziga to'liq yetib borardi. | amudaryo va sirdaryo suvlari bir vaqtlar orol dengiziga to'liq yetib borardi. |
| 13 | tse_c10_names_013 | Dam olish kunlari Toshkentdan Chimyon tog'lariga borib, Chorvoq suv omborida cho'mildik. | dam olish kunlari toshkentdan chimyon tog'lariga borib, chorvoq suv omborida cho'mildik. |
| 14 | tse_c10_names_014 | Abdulla Qodiriyning O'tkan kunlar asari o'zbek adabiyotidagi ilk roman hisoblanadi. | abdulla qodiriyning o'tkan kunlar asari o'zbek adabiyotidagi ilk roman hisoblanadi. |
| 15 | tse_c10_names_015 | G'afur G'ulomning Shum bola qissasidagi voqealar Toshkent va uning atrofidagi qishloqlarda kechadi. | g'afur g'ulomning shum bola qissasidagi voqealar toshkent va uning atrofidagi qishloqlarda kechadi. |
| 16 | tse_c10_names_016 | Hamid Olimjon va Zulfiya o'zbek she'riyatida o'chmas iz qoldirgan ijodkor er-xotin edi. | hamid olimjon va zulfiya o'zbek she'riyatida o'chmas iz qoldirgan ijodkor er-xotin edi. |
| 17 | tse_c10_names_017 | Kamoliddin Behzod Hirotda, Husayn Boyqaro saroyida ijod qilgan mashhur musavvir edi. | kamoliddin behzod hirotda, husayn boyqaro saroyida ijod qilgan mashhur musavvir edi. |
| 18 | tse_c10_names_018 | Farhod va Shirin dostonida Alisher Navoiy mehr va sadoqatni ulug'lagan. | farhod va shirin dostonida alisher navoiy mehr va sadoqatni ulug'lagan. |
| 19 | tse_c10_names_019 | Shoir Furqat Qo'qonda tug'ilgan, umrining oxirini esa olis Yorkend shahrida o'tkazgan. | shoir furqat qo'qonda tug'ilgan, umrining oxirini esa olis yorkend shahrida o'tkazgan. |
| 20 | tse_c10_names_020 | Shashmaqom Buxoro va Samarqandda shakllangan mumtoz musiqa turkumidir. | shashmaqom buxoro va samarqandda shakllangan mumtoz musiqa turkumidir. |
| 21 | tse_c10_names_021 | Voy, Chorsu bozoridagi Farg'ona anori naqadar shirin ekan! | voy, chorsu bozoridagi farg'ona anori naqadar shirin ekan! |
| 22 | tse_c10_names_022 | Ob-havo ma'lumotiga ko'ra, ertaga Toshkent va Samarqandda kuchli yomg'ir yog'adi. | ob-havo ma'lumotiga ko'ra, ertaga toshkent va samarqandda kuchli yomg'ir yog'adi. |
| 23 | tse_c10_names_023 | Dilnoza bilan Jasur shanba kuni Chirchiqdagi buvisinikiga mehmonga borishdi. | dilnoza bilan jasur shanba kuni chirchiqdagi buvisinikiga mehmonga borishdi. |
| 24 | tse_c10_names_024 | Buvim Shahrisabzda tug'ilgan, bobom esa qo'shni Kitob tumanidan bo'lgan. | buvim shahrisabzda tug'ilgan, bobom esa qo'shni kitob tumanidan bo'lgan. |
| 25 | tse_c10_names_025 | Muhammad al-Xorazmiy Bag'dodda ilm bilan shug'ullangan, algoritm so'zi esa uning nomidan kelib chiqqan. | muhammad al-xorazmiy bag'dodda ilm bilan shug'ullangan, algoritm so'zi esa uning nomidan kelib chiqqan. |
| 26 | tse_c10_names_026 | Abdulla Qahhor Anton Chexovni o'ziga ustoz deb bilgan va uning hikoyalarini o'zbekchaga o'girgan. | abdulla qahhor anton chexovni o'ziga ustoz deb bilgan va uning hikoyalarini o'zbekchaga o'girgan. |
| 27 | tse_c10_names_027 | Ahmad al-Farg'oniy Qohira yaqinida Nil suvining sathini o'lchaydigan inshoot qurilishiga rahbarlik qilgan. | ahmad al-farg'oniy qohira yaqinida nil suvining sathini o'lchaydigan inshoot qurilishiga rahbarlik qilgan. |
| 28 | tse_c10_names_028 | Ali Qushchi Samarqanddan Istanbulga ko'chib borib, u yerda falakiyot ilmidan dars bergan. | ali qushchi samarqanddan istanbulga ko'chib borib, u yerda falakiyot ilmidan dars bergan. |
| 29 | tse_c10_names_029 | Panjikent Samarqanddan uncha uzoq emas, lekin u Tojikiston hududida joylashgan. | panjikent samarqanddan uncha uzoq emas, lekin u tojikiston hududida joylashgan. |
| 30 | tse_c10_names_030 | Qaysi shahar kattaroq, Toshkentmi yoki Olmaotami? | qaysi shahar kattaroq, toshkentmi yoki olmaotami? |
| 31 | tse_c10_names_031 | Toshkentdagi Alisher Navoiy nomidagi teatrda bu kecha Verdining Aida operasi qo'yiladi. | toshkentdagi alisher navoiy nomidagi teatrda bu kecha verdining aida operasi qo'yiladi. |
| 32 | tse_c10_names_032 | Akam Moskvada o'qiydi, singlim esa Toshkentdagi universitetga hujjat topshirdi. | akam moskvada o'qiydi, singlim esa toshkentdagi universitetga hujjat topshirdi. |
| 33 | tse_c10_names_033 | Dadam Andijondagi zavodda muhandis bo'lib ishlaydi, ba'zan Qozonga xizmat safariga boradi. | dadam andijondagi zavodda muhandis bo'lib ishlaydi, ba'zan qozonga xizmat safariga boradi. |
| 34 | tse_c10_names_034 | Mening do'stim Sankt-Peterburgdan kelib, Buxoroning tor ko'chalarini ko'rib hayron qoldi. | mening do'stim sankt-peterburgdan kelib, buxoroning tor ko'chalarini ko'rib hayron qoldi. |
| 35 | tse_c10_names_035 | Londonda tug'ilgan qo'shnimiz endi Samarqanddagi maktabda ingliz tilidan dars beradi. | londonda tug'ilgan qo'shnimiz endi samarqanddagi maktabda ingliz tilidan dars beradi. |
| 36 | tse_c10_names_036 | Nodira Kembrijda magistraturada o'qib, Shekspir ijodi bo'yicha ilmiy ish yozmoqda. | nodira kembrijda magistraturada o'qib, shekspir ijodi bo'yicha ilmiy ish yozmoqda. |
| 37 | tse_c10_names_037 | O'qituvchimiz Pushkin va Lermontov she'rlarini taqqoslab insho yozishni topshirdi. | o'qituvchimiz pushkin va lermontov she'rlarini taqqoslab insho yozishni topshirdi. |
| 38 | tse_c10_names_038 | Aleksandr Pushkin Moskvada tug'ilgan, ammo umrining ko'p qismi Sankt-Peterburgda o'tgan. | aleksandr pushkin moskvada tug'ilgan, ammo umrining ko'p qismi sankt-peterburgda o'tgan. |
| 39 | tse_c10_names_039 | Pyotr Chaykovskiy yashagan Klin shahridagi uy hozir muzeyga aylantirilgan. | pyotr chaykovskiy yashagan klin shahridagi uy hozir muzeyga aylantirilgan. |
| 40 | tse_c10_names_040 | Moskvadagi Bolshoy teatrida Chaykovskiyning Oqqush ko'li baleti ko'p marta sahnalashtirilgan. | moskvadagi bolshoy teatrida chaykovskiyning oqqush ko'li baleti ko'p marta sahnalashtirilgan. |
| 41 | tse_c10_names_041 | Moskvadagi Tretyakov galereyasida Ilya Repin va Ivan Shishkin rasmlarini ko'rish mumkin. | moskvadagi tretyakov galereyasida ilya repin va ivan shishkin rasmlarini ko'rish mumkin. |
| 42 | tse_c10_names_042 | Lev Tolstoy Yasnaya Polyana qishlog'ida yashab, ko'plab asarlarini o'sha yerda yozgan. | lev tolstoy yasnaya polyana qishlog'ida yashab, ko'plab asarlarini o'sha yerda yozgan. |
| 43 | tse_c10_names_043 | Anton Chexov shifokor ham bo'lgan va Melixovo qishlog'ida dehqonlarni tekinga davolagan. | anton chexov shifokor ham bo'lgan va melixovo qishlog'ida dehqonlarni tekinga davolagan. |
| 44 | tse_c10_names_044 | Fyodor Dostoyevskiy romanlari Yaponiya va Germaniyada ham juda ko'p o'qiladi. | fyodor dostoyevskiy romanlari yaponiya va germaniyada ham juda ko'p o'qiladi. |
| 45 | tse_c10_names_045 | Mixail Lermontov Kavkaz tog'lari haqida ko'plab she'r va dostonlar yozgan. | mixail lermontov kavkaz tog'lari haqida ko'plab she'r va dostonlar yozgan. |
| 46 | tse_c10_names_046 \* | Nikolay Gogol bir necha yil Rimda yashab, eng mashhur asarlaridan biri ustida o'sha yerda ishlagan. | nikolay gogol bir necha yil rimda yashab, eng mashhur asarlaridan biri ustida o'sha yerda ishlagan. |
| 47 | tse_c10_names_047 | Ivan Turgenev ko'p yillar Fransiyada yashagan va Parijdagi yozuvchilar bilan do'stlashgan. | ivan turgenev ko'p yillar fransiyada yashagan va parijdagi yozuvchilar bilan do'stlashgan. |
| 48 | tse_c10_names_048 | Ivan Ayvazovskiy Qora dengiz manzaralarini chizgan rassom sifatida tanilgan. | ivan ayvazovskiy qora dengiz manzaralarini chizgan rassom sifatida tanilgan. |
| 49 | tse_c10_names_049 | Ivan Pavlov Sankt-Peterburgda olib borgan tadqiqotlari uchun Nobel mukofotiga sazovor bo'lgan. | ivan pavlov sankt-peterburgda olib borgan tadqiqotlari uchun nobel mukofotiga sazovor bo'lgan. |
| 50 | tse_c10_names_050 | Dmitriy Mendeleyev Sibirdagi Tobolsk shahrida tug'ilgan va kimyoviy elementlarning davriy jadvalini yaratgan. | dmitriy mendeleyev sibirdagi tobolsk shahrida tug'ilgan va kimyoviy elementlarning davriy jadvalini yaratgan. |
| 51 | tse_c10_names_051 | Yuriy Gagarin Boyqo'ng'ir kosmodromidan koinotga uchgan birinchi inson edi. | yuriy gagarin boyqo'ng'ir kosmodromidan koinotga uchgan birinchi inson edi. |
| 52 | tse_c10_names_052 | Valentina Tereshkova Yaroslavl viloyatida tug'ilgan va ayollar orasida birinchi bo'lib koinotga parvoz qilgan. | valentina tereshkova yaroslavl viloyatida tug'ilgan va ayollar orasida birinchi bo'lib koinotga parvoz qilgan. |
| 53 | tse_c10_names_053 | Mixail Lomonosov Arxangelsk tomonlardagi qishloqdan piyoda yurib, Moskvaga o'qishga kelgan. | mixail lomonosov arxangelsk tomonlardagi qishloqdan piyoda yurib, moskvaga o'qishga kelgan. |
| 54 | tse_c10_names_054 | Ermitaj muzeyi Sankt-Peterburgdagi Qishki saroyda joylashgan. | ermitaj muzeyi sankt-peterburgdagi qishki saroyda joylashgan. |
| 55 | tse_c10_names_055 | Volga daryosi Yevropadagi eng uzun daryo bo'lib, Kaspiy dengiziga quyiladi. | volga daryosi yevropadagi eng uzun daryo bo'lib, kaspiy dengiziga quyiladi. |
| 56 | tse_c10_names_056 | Baykal ko'li Sibirda joylashgan va dunyodagi eng chuqur ko'l hisoblanadi. | baykal ko'li sibirda joylashgan va dunyodagi eng chuqur ko'l hisoblanadi. |
| 57 | tse_c10_names_057 | Sergey Yesenin she'rlarida Ryazan dalalari va rus qishlog'i hayoti tez-tez tasvirlanadi. | sergey yesenin she'rlarida ryazan dalalari va rus qishlog'i hayoti tez-tez tasvirlanadi. |
| 58 | tse_c10_names_058 | Qish kunlari Yakutskda sovuq juda qattiq bo'ladi, Moskvada esa havo ancha iliqroq. | qish kunlari yakutskda sovuq juda qattiq bo'ladi, moskvada esa havo ancha iliqroq. |
| 59 | tse_c10_names_059 | Kutubxonadan Jek London va Mark Tven kitoblarini olib keldim. | kutubxonadan jek london va mark tven kitoblarini olib keldim. |
| 60 | tse_c10_names_060 | Shekspirning Romeo va Julyetta fojiasi Toshkent teatrlarida ham sahnaga qo'yilgan. | shekspirning romeo va julyetta fojiasi toshkent teatrlarida ham sahnaga qo'yilgan. |
| 61 | tse_c10_names_061 | Yozgi ta'tilda biz Londondan poyezdda Edinburgga bordik. | yozgi ta'tilda biz londondan poyezdda edinburgga bordik. |
| 62 | tse_c10_names_062 | Oksford va Kembrij universitetlari Angliyadagi eng qadimiy oliygohlardir. | oksford va kembrij universitetlari angliyadagi eng qadimiy oliygohlardir. |
| 63 | tse_c10_names_063 | Temza daryosi London markazidan oqib o'tadi va uning ustida ko'plab ko'priklar bor. | temza daryosi london markazidan oqib o'tadi va uning ustida ko'plab ko'priklar bor. |
| 64 | tse_c10_names_064 | Isaak Nyuton Kembrij universitetida o'qigan va keyinchalik o'sha yerda dars bergan. | isaak nyuton kembrij universitetida o'qigan va keyinchalik o'sha yerda dars bergan. |
| 65 | tse_c10_names_065 | Charlz Darvin Bigl kemasida sayohat qilib, Galapagos orollarida ko'plab kuzatishlar olib borgan. | charlz darvin bigl kemasida sayohat qilib, galapagos orollarida ko'plab kuzatishlar olib borgan. |
| 66 | tse_c10_names_066 | Charlz Dikkens romanlarida o'n to'qqizinchi asr Londonining hayoti tasvirlangan. | charlz dikkens romanlarida o'n to'qqizinchi asr londonining hayoti tasvirlangan. |
| 67 | tse_c10_names_067 | Mark Tven yoshligida Missisipi daryosida kema boshqaruvchisi bo'lib ishlagan. | mark tven yoshligida missisipi daryosida kema boshqaruvchisi bo'lib ishlagan. |
| 68 | tse_c10_names_068 | Tomas Edison Amerikada elektr lampochkasini takomillashtirgan ixtirochi sifatida tanilgan. | tomas edison amerikada elektr lampochkasini takomillashtirgan ixtirochi sifatida tanilgan. |
| 69 | tse_c10_names_069 | Nikola Tesla Nyu-Yorkka kelgach, bir muddat Tomas Edison qo'l ostida ishlagan. | nikola tesla nyu-yorkka kelgach, bir muddat tomas edison qo'l ostida ishlagan. |
| 70 | tse_c10_names_070 | Albert Eynshteyn Germaniyaning Ulm shahrida tug'ilgan, keyinchalik Amerikaning Prinston shahrida yashagan. | albert eynshteyn germaniyaning ulm shahrida tug'ilgan, keyinchalik amerikaning prinston shahrida yashagan. |
| 71 | tse_c10_names_071 | Nyu-Yorkdan Vashingtonga poyezdda taxminan uch soatda yetib boriladi. | nyu-yorkdan vashingtonga poyezdda taxminan uch soatda yetib boriladi. |
| 72 | tse_c10_names_072 | Nyu-Yorkdagi Ozodlik haykalini Amerikaga Fransiya xalqi sovg'a qilgan. | nyu-yorkdagi ozodlik haykalini amerikaga fransiya xalqi sovg'a qilgan. |
| 73 | tse_c10_names_073 | San-Fransiskodagi Oltin darvoza ko'prigi Kaliforniyaning eng mashhur ramzlaridan biri. | san-fransiskodagi oltin darvoza ko'prigi kaliforniyaning eng mashhur ramzlaridan biri. |
| 74 | tse_c10_names_074 | Amerikaning Ogayo shtatida tug'ilgan Nil Armstrong Oy yuzasiga birinchi bo'lib qadam qo'ygan. | amerikaning ogayo shtatida tug'ilgan nil armstrong oy yuzasiga birinchi bo'lib qadam qo'ygan. |
| 75 | tse_c10_names_075 | Ada Lavleys Charlz Bebbijning hisoblash mashinasi uchun ilk dasturlardan birini yozgan. | ada lavleys charlz bebbijning hisoblash mashinasi uchun ilk dasturlardan birini yozgan. |
| 76 | tse_c10_names_076 | Alan Tyuring Manchester universitetida ilk kompyuterlar ustida ishlagan. | alan tyuring manchester universitetida ilk kompyuterlar ustida ishlagan. |
| 77 | tse_c10_names_077 | Agata Kristi kitoblarida belgiyalik izquvar Erkyul Puaro murakkab jumboqlarni yechadi. | agata kristi kitoblarida belgiyalik izquvar erkyul puaro murakkab jumboqlarni yechadi. |
| 78 | tse_c10_names_078 | Avstraliyaning eng katta shahri Sidney bo'lsa, poytaxti Kanberra hisoblanadi. | avstraliyaning eng katta shahri sidney bo'lsa, poytaxti kanberra hisoblanadi. |
| 79 | tse_c10_names_079 | Parijdagi Eyfel minorasi va Luvr muzeyini ko'rish uchun har yili millionlab sayyohlar keladi. | parijdagi eyfel minorasi va luvr muzeyini ko'rish uchun har yili millionlab sayyohlar keladi. |
| 80 | tse_c10_names_080 | Rimdagi Kolizey qariyb ikki ming yildan beri saqlanib kelmoqda. | rimdagi kolizey qariyb ikki ming yildan beri saqlanib kelmoqda. |
| 81 | tse_c10_names_081 | Volfgang Amadey Motsart umrining so'nggi yillarini Vena shahrida o'tkazgan. | volfgang amadey motsart umrining so'nggi yillarini vena shahrida o'tkazgan. |
| 82 | tse_c10_names_082 | Lyudvig van Betxoven Germaniyaning Bonn shahrida tug'ilib, keyinchalik Venaga ko'chib o'tgan. | lyudvig van betxoven germaniyaning bonn shahrida tug'ilib, keyinchalik venaga ko'chib o'tgan. |
| 83 | tse_c10_names_083 | Iogann Sebastyan Bax bilan Georg Fridrix Gendel bir yilda tug'ilgan nemis bastakorlaridir. | iogann sebastyan bax bilan georg fridrix gendel bir yilda tug'ilgan nemis bastakorlaridir. |
| 84 | tse_c10_names_084 | Frederik Shopen fortepiano uchun yozgan asarlari bilan Polsha musiqasini dunyoga tanitgan. | frederik shopen fortepiano uchun yozgan asarlari bilan polsha musiqasini dunyoga tanitgan. |
| 85 | tse_c10_names_085 | Mariya Kyuri Varshavada tug'ilgan, ammo ilmiy kashfiyotlarini Parijda qilgan. | mariya kyuri varshavada tug'ilgan, ammo ilmiy kashfiyotlarini parijda qilgan. |
| 86 | tse_c10_names_086 | Galileo Galiley Piza shahrida tug'ilgan va osmonni teleskop orqali kuzatgan ilk olimlardan biri bo'lgan. | galileo galiley piza shahrida tug'ilgan va osmonni teleskop orqali kuzatgan ilk olimlardan biri bo'lgan. |
| 87 | tse_c10_names_087 | Kristofor Kolumb Ispaniyadan g'arbga suzib, Amerika qirg'oqlariga yetib borgan. | kristofor kolumb ispaniyadan g'arbga suzib, amerika qirg'oqlariga yetib borgan. |
| 88 | tse_c10_names_088 | Marko Polo Venetsiyadan Xitoygacha bo'lgan uzoq yo'lni bosib o'tgan. | marko polo venetsiyadan xitoygacha bo'lgan uzoq yo'lni bosib o'tgan. |
| 89 | tse_c10_names_089 | Jyul Vern Fransiyaning Nant shahrida tug'ilgan va sarguzasht romanlari bilan shuhrat qozongan. | jyul vern fransiyaning nant shahrida tug'ilgan va sarguzasht romanlari bilan shuhrat qozongan. |
| 90 | tse_c10_names_090 | Migel de Servantes Don Kixot haqidagi romani bilan jahon adabiyotiga kirgan. | migel de servantes don kixot haqidagi romani bilan jahon adabiyotiga kirgan. |
| 91 | tse_c10_names_091 | Vinsent van Gog Niderlandiyada tug'ilgan, ammo eng mashhur rasmlarini Fransiyaning janubida chizgan. | vinsent van gog niderlandiyada tug'ilgan, ammo eng mashhur rasmlarini fransiyaning janubida chizgan. |
| 92 | tse_c10_names_092 | Bu yozda Parijga borasizmi yoki Rimgami? | bu yozda parijga borasizmi yoki rimgami? |
| 93 | tse_c10_names_093 | Tokio bilan Kioto o'rtasida tezyurar poyezd ikki soatdan sal ko'proq yuradi. | tokio bilan kioto o'rtasida tezyurar poyezd ikki soatdan sal ko'proq yuradi. |
| 94 | tse_c10_names_094 | Hindistonning Agra shahridagi Toj Mahal oppoq marmardan qurilgan. | hindistonning agra shahridagi toj mahal oppoq marmardan qurilgan. |
| 95 | tse_c10_names_095 | Toj Mahalni Boburning avlodi Shoh Jahon qurdirgan. | toj mahalni boburning avlodi shoh jahon qurdirgan. |
| 96 | tse_c10_names_096 | Istanbul Bosfor bo'g'ozining ikki qirg'og'ida joylashgan. | istanbul bosfor bo'g'ozining ikki qirg'og'ida joylashgan. |
| 97 | tse_c10_names_097 | Everest cho'qqisi Himolay tog'larida, Nepal bilan Xitoy chegarasida joylashgan. | everest cho'qqisi himolay tog'larida, nepal bilan xitoy chegarasida joylashgan. |
| 98 | tse_c10_names_098 | Futbol bo'yicha birinchi jahon chempionati Urugvay poytaxti Montevideoda bo'lib o'tgan. | futbol bo'yicha birinchi jahon chempionati urugvay poytaxti montevideoda bo'lib o'tgan. |
| 99 | tse_c10_names_099 | Ibn Battuta Marokashdan yo'lga chiqib, Xorazm va Buxoroga ham kelgan. | ibn battuta marokashdan yo'lga chiqib, xorazm va buxoroga ham kelgan. |
| 100 | tse_c10_names_100 | Italiyaning Neapol shahri pitsaning vatani hisoblanadi. | italiyaning neapol shahri pitsaning vatani hisoblanadi. |

## 11. Bo'g'in turlari (c11_syllables, 150 ta gap)

Har gapda 8 turdan (V, CV, VC, CVC, CVCC, CCV, CCVC, VCC) kamida 4 tasi; butun toifada har tur kamida 30 marta uchraydi.

| № | id | Gap | text_norm (o'qilishi) |
|---:|---|---|---|
| 1 | tse_c11_syllables_001 | Onam yangi stakanlarni oshxonadagi shkafga terib qo'ydi. | onam yangi stakanlarni oshxonadagi shkafga terib qo'ydi. |
| 2 | tse_c11_syllables_002 | Kvartiramiz to'rtinchi qavatda joylashgan, binodagi lift esa yaqinda ta'mirlandi. | kvartiramiz to'rtinchi qavatda joylashgan, binodagi lift esa yaqinda ta'mirlandi. |
| 3 | tse_c11_syllables_003 | Bobom eski kreslosida o'tirib, gazeta o'qishni yaxshi ko'radi. | bobom eski kreslosida o'tirib, gazeta o'qishni yaxshi ko'radi. |
| 4 | tse_c11_syllables_004 | Stol ustida bir stakan iliq sut va ikki bo'lak non turibdi. | stol ustida bir stakan iliq sut va ikki bo'lak non turibdi. |
| 5 | tse_c11_syllables_005 | Ukam yangi stulni o'z xonasiga olib kirib, deraza oldiga qo'ydi. | ukam yangi stulni o'z xonasiga olib kirib, deraza oldiga qo'ydi. |
| 6 | tse_c11_syllables_006 | Akam kompyuterning quvvat blokini almashtirgach, u yana ishlay boshladi. | akam kompyuterning quvvat blokini almashtirgach, u yana ishlay boshladi. |
| 7 | tse_c11_syllables_007 | Oshxonadagi kran buzilgani uchun usta chaqirishga to'g'ri keldi. | oshxonadagi kran buzilgani uchun usta chaqirishga to'g'ri keldi. |
| 8 | tse_c11_syllables_008 | Singlim ertalab yuziga krem surtib, maktabga shoshilib ketdi. | singlim ertalab yuziga krem surtib, maktabga shoshilib ketdi. |
| 9 | tse_c11_syllables_009 | Buvim plitada sut qaynatayotganda, mushuk oshxonaga kirib keldi. | buvim plitada sut qaynatayotganda, mushuk oshxonaga kirib keldi. |
| 10 | tse_c11_syllables_010 | Professor talabalarga grammatika qoidalarini sodda misollar bilan tushuntirdi. | professor talabalarga grammatika qoidalarini sodda misollar bilan tushuntirdi. |
| 11 | tse_c11_syllables_011 \* | Har bir talaba semestr oxirida yozma imtihon topshirib, kerakli kreditlarni to'playdi. | har bir talaba semestr oxirida yozma imtihon topshirib, kerakli kreditlarni to'playdi. |
| 12 | tse_c11_syllables_012 | A'lo baholari uchun unga oylik stipendiya tayinlandi. | a'lo baholari uchun unga oylik stipendiya tayinlandi. |
| 13 | tse_c11_syllables_013 | Kutubxonada inglizcha lug'atlar uchun maxsus javon bor. | kutubxonada inglizcha lug'atlar uchun maxsus javon bor. |
| 14 | tse_c11_syllables_014 | O'qituvchi doskaga sxema chizib, yangi mavzuni bir necha daqiqada tushuntirdi. | o'qituvchi doskaga sxema chizib, yangi mavzuni bir necha daqiqada tushuntirdi. |
| 15 | tse_c11_syllables_015 | Bobom ilm olishga hech qachon kech emasligini doim aytadi. | bobom ilm olishga hech qachon kech emasligini doim aytadi. |
| 16 | tse_c11_syllables_016 | Ekskursiya paytida talabalar tarixiy muzeyning eksponatlarini ko'zdan kechirib, ularni suratga olishdi. | ekskursiya paytida talabalar tarixiy muzeyning eksponatlarini ko'zdan kechirib, ularni suratga olishdi. |
| 17 | tse_c11_syllables_017 | Maktabimizning sport zalida yangi trenajyorlar o'rnatildi. | maktabimizning sport zalida yangi trenajyorlar o'rnatildi. |
| 18 | tse_c11_syllables_018 | Kimyo darsida laborant bizga tuz kristallarini o'stirishni ko'rsatdi. | kimyo darsida laborant bizga tuz kristallarini o'stirishni ko'rsatdi. |
| 19 | tse_c11_syllables_019 | Olimlar teleskop yordamida uzoqdagi planetalarni kuzatmoqda. | olimlar teleskop yordamida uzoqdagi planetalarni kuzatmoqda. |
| 20 | tse_c11_syllables_020 | Ulkan aysberglar okean oqimlari bilan minglab kilometr suzib ketishi mumkin. | ulkan aysberglar okean oqimlari bilan minglab kilometr suzib ketishi mumkin. |
| 21 | tse_c11_syllables_021 | Protsessor qizib ketmasligi uchun noutbukni yumshoq ko'rpa ustiga qo'ymang. | protsessor qizib ketmasligi uchun noutbukni yumshoq ko'rpa ustiga qo'ymang. |
| 22 | tse_c11_syllables_022 | Bu brauzer sahifalarni tez ochadi va kam xotira talab qiladi. | bu brauzer sahifalarni tez ochadi va kam xotira talab qiladi. |
| 23 | tse_c11_syllables_023 | Klaviaturadagi ba'zi tugmalar ishlamay qolgani uchun yangisini sotib oldim. | klaviaturadagi ba'zi tugmalar ishlamay qolgani uchun yangisini sotib oldim. |
| 24 | tse_c11_syllables_024 | Laboratoriyadagi eksperiment natijalari ilmiy jurnalda e'lon qilindi. | laboratoriyadagi eksperiment natijalari ilmiy jurnalda e'lon qilindi. |
| 25 | tse_c11_syllables_025 | Yangi planshetning ekrani katta, batareyasi esa uzoq vaqt chidaydi. | yangi planshetning ekrani katta, batareyasi esa uzoq vaqt chidaydi. |
| 26 | tse_c11_syllables_026 | Proyektor ishlamay qolgach, o'qituvchi darsni an'anaviy usulda, bo'r va doska bilan o'tdi. | proyektor ishlamay qolgach, o'qituvchi darsni an'anaviy usulda, bo'r va doska bilan o'tdi. |
| 27 | tse_c11_syllables_027 | Dasturchilar mobil ilova uchun yangi platforma ustida ishlashmoqda. | dasturchilar mobil ilova uchun yangi platforma ustida ishlashmoqda. |
| 28 | tse_c11_syllables_028 | Tropik o'rmonlarda yil bo'yi issiq va nam iqlim saqlanadi. | tropik o'rmonlarda yil bo'yi issiq va nam iqlim saqlanadi. |
| 29 | tse_c11_syllables_029 | Ob-havo prognoziga ko'ra, ertaga kuchli shamol esib, yomg'ir yog'adi. | ob-havo prognoziga ko'ra, ertaga kuchli shamol esib, yomg'ir yog'adi. |
| 30 | tse_c11_syllables_030 | Erta bahorda dehqonlar traktorlarda yerni haydab, ekishga tayyorlay boshlaydi. | erta bahorda dehqonlar traktorlarda yerni haydab, ekishga tayyorlay boshlaydi. |
| 31 | tse_c11_syllables_031 | Flamingolar sayoz ko'llarda bir oyog'ida tik turib dam oladi. | flamingolar sayoz ko'llarda bir oyog'ida tik turib dam oladi. |
| 32 | tse_c11_syllables_032 | Antarktidada qishda harorat minus ellik darajadan ham pastga tushadi. | antarktidada qishda harorat minus ellik darajadan ham pastga tushadi. |
| 33 | tse_c11_syllables_033 | Biz Toshkentdan Samarqandga tezyurar poyezdda ikki soatda yetib bordik. | biz toshkentdan samarqandga tezyurar poyezdda ikki soatda yetib bordik. |
| 34 | tse_c11_syllables_034 | Bekatda tramvay kutib turganimizda, osmonni qora bulut qopladi. | bekatda tramvay kutib turganimizda, osmonni qora bulut qopladi. |
| 35 | tse_c11_syllables_035 | Shahar markazidan aeroportgacha trolleybusda borish mumkin. | shahar markazidan aeroportgacha trolleybusda borish mumkin. |
| 36 | tse_c11_syllables_036 | Pragaga birinchi marta borganimizda, eski ko'priklar bizni hayratda qoldirdi. | pragaga birinchi marta borganimizda, eski ko'priklar bizni hayratda qoldirdi. |
| 37 | tse_c11_syllables_037 | Yozgi ta'tilda oilamiz bilan Gruziyaning tog'li qishloqlariga sayohat qildik. | yozgi ta'tilda oilamiz bilan gruziyaning tog'li qishloqlariga sayohat qildik. |
| 38 | tse_c11_syllables_038 | Braziliyada har yili katta karnaval o'tkaziladi va unga millionlab sayyohlar keladi. | braziliyada har yili katta karnaval o'tkaziladi va unga millionlab sayyohlar keladi. |
| 39 | tse_c11_syllables_039 | Fransiyaning janubida uzumzorlar va lavanda dalalari ko'p uchraydi. | fransiyaning janubida uzumzorlar va lavanda dalalari ko'p uchraydi. |
| 40 | tse_c11_syllables_040 | Shveysariyaning qorli tog'lari chang'ichilar uchun eng sevimli maskanlardan biridir. | shveysariyaning qorli tog'lari chang'ichilar uchun eng sevimli maskanlardan biridir. |
| 41 | tse_c11_syllables_041 | Gretsiyaning qadimiy shaharlari va orollari har yili minglab sayyohlarni o'ziga tortadi. | gretsiyaning qadimiy shaharlari va orollari har yili minglab sayyohlarni o'ziga tortadi. |
| 42 | tse_c11_syllables_042 | Stokgolmga bormoqchi bo'lsangiz, iliq kiyim olishni unutmang. | stokgolmga bormoqchi bo'lsangiz, iliq kiyim olishni unutmang. |
| 43 | tse_c11_syllables_043 | Amsterdamda odamlar ishga asosan velosipedda qatnaydi. | amsterdamda odamlar ishga asosan velosipedda qatnaydi. |
| 44 | tse_c11_syllables_044 | Inglizlar uchun choy ichish qadimdan saqlanib kelayotgan an'anadir. | inglizlar uchun choy ichish qadimdan saqlanib kelayotgan an'anadir. |
| 45 | tse_c11_syllables_045 | Angrendan chiqqach, poyezd tog'lar orasidagi uzun tunnelga kirib ketdi. | angrendan chiqqach, poyezd tog'lar orasidagi uzun tunnelga kirib ketdi. |
| 46 | tse_c11_syllables_046 | Bu tort uchun yarim kilogramm un va olti yuz gramm shakar kerak bo'ladi. | bu tort uchun yarim kilogramm un va olti yuz gramm shakar kerak bo'ladi. |
| 47 | tse_c11_syllables_047 | Oshpaz brokkoli va qizil qalampirdan mazali salat tayyorladi. | oshpaz brokkoli va qizil qalampirdan mazali salat tayyorladi. |
| 48 | tse_c11_syllables_048 | Qishloq bozorida qovun, tarvuz va shirin uzum arzon narxda sotilmoqda. | qishloq bozorida qovun, tarvuz va shirin uzum arzon narxda sotilmoqda. |
| 49 | tse_c11_syllables_049 | Futbolchilar maydonga chiqishi bilan stadion tribunalarida gulduros qarsaklar yangradi. | futbolchilar maydonga chiqishi bilan stadion tribunalarida gulduros qarsaklar yangradi. |
| 50 | tse_c11_syllables_050 | Trener o'yinchilarga har kuni ertalab kamida bir soat yugurishni buyurdi. | trener o'yinchilarga har kuni ertalab kamida bir soat yugurishni buyurdi. |
| 51 | tse_c11_syllables_051 | Sportchi qizimiz xalqaro musobaqada oltin medal olib, butun maktabni xursand qildi. | sportchi qizimiz xalqaro musobaqada oltin medal olib, butun maktabni xursand qildi. |
| 52 | tse_c11_syllables_052 | Shaxmat klubiga qatnaydigan o'quvchilar viloyat turnirida g'olib chiqishdi. | shaxmat klubiga qatnaydigan o'quvchilar viloyat turnirida g'olib chiqishdi. |
| 53 | tse_c11_syllables_053 | Basketbol jamoamiz kecha kuchli raqibdan atigi ikki ochko farq bilan yutqazdi. | basketbol jamoamiz kecha kuchli raqibdan atigi ikki ochko farq bilan yutqazdi. |
| 54 | tse_c11_syllables_054 | Teatrda bugun mashhur dramaturgning yangi spektakli namoyish etiladi. | teatrda bugun mashhur dramaturgning yangi spektakli namoyish etiladi. |
| 55 | tse_c11_syllables_055 | Konservatoriya talabalari kechki konsertda skripka va violonchel chalishdi. | konservatoriya talabalari kechki konsertda skripka va violonchel chalishdi. |
| 56 | tse_c11_syllables_056 | San'at muzeyida o'tgan asrlarga oid noyob qo'lyozmalar ko'rgazmasi ochildi. | san'at muzeyida o'tgan asrlarga oid noyob qo'lyozmalar ko'rgazmasi ochildi. |
| 57 | tse_c11_syllables_057 | Shoirning yangi she'rlar to'plami yaqinda nashrdan chiqdi. | shoirning yangi she'rlar to'plami yaqinda nashrdan chiqdi. |
| 58 | tse_c11_syllables_058 | Britaniyadan kelgan talabalar o'zbek tilini katta qiziqish bilan o'rganmoqda. | britaniyadan kelgan talabalar o'zbek tilini katta qiziqish bilan o'rganmoqda. |
| 59 | tse_c11_syllables_059 | Bayram konsertida xalq cholg'u asboblari ansambli chiqish qildi. | bayram konsertida xalq cholg'u asboblari ansambli chiqish qildi. |
| 60 | tse_c11_syllables_060 | Klassik musiqa tinglash diqqatni jamlashga yordam beradi, deyishadi. | klassik musiqa tinglash diqqatni jamlashga yordam beradi, deyishadi. |
| 61 | tse_c11_syllables_061 | Drama to'garagi a'zolari yil oxirida maktab sahnasida kichik spektakl qo'yishdi. | drama to'garagi a'zolari yil oxirida maktab sahnasida kichik spektakl qo'yishdi. |
| 62 | tse_c11_syllables_062 | Qurilish brigadasi yangi maktab binosini muddatidan oldin topshirdi. | qurilish brigadasi yangi maktab binosini muddatidan oldin topshirdi. |
| 63 | tse_c11_syllables_063 | Bankdan olingan kredit besh yil davomida qismlarga bo'lib to'lanadi. | bankdan olingan kredit besh yil davomida qismlarga bo'lib to'lanadi. |
| 64 | tse_c11_syllables_064 | Ekspertlar yangi ko'prik loyihasini puxta o'rganib chiqib, ijobiy xulosa berishdi. | ekspertlar yangi ko'prik loyihasini puxta o'rganib chiqib, ijobiy xulosa berishdi. |
| 65 | tse_c11_syllables_065 | Fermerlar issiqxonada yetishtirgan pomidorlarni qo'shni davlatlarga eksport qiladi. | fermerlar issiqxonada yetishtirgan pomidorlarni qo'shni davlatlarga eksport qiladi. |
| 66 | tse_c11_syllables_066 | Tungi smenada ishlaydigan hamshiralar bemorlarni tong otguncha kuzatib turadi. | tungi smenada ishlaydigan hamshiralar bemorlarni tong otguncha kuzatib turadi. |
| 67 | tse_c11_syllables_067 | Yuk mashinalari shaharga kirmasligi uchun aylanma trassa qurildi. | yuk mashinalari shaharga kirmasligi uchun aylanma trassa qurildi. |
| 68 | tse_c11_syllables_068 | Ofisimizda yangi printer o'rnatildi, endi hujjatlarni tez chop etamiz. | ofisimizda yangi printer o'rnatildi, endi hujjatlarni tez chop etamiz. |
| 69 | tse_c11_syllables_069 | Singlim bayramga atab do'stlariga rangli otkritkalar tayyorladi. | singlim bayramga atab do'stlariga rangli otkritkalar tayyorladi. |
| 70 | tse_c11_syllables_070 | Opam o'g'liga qishki kurtka va issiq sharf sotib oldi. | opam o'g'liga qishki kurtka va issiq sharf sotib oldi. |
| 71 | tse_c11_syllables_071 | Amakim Angliyada ishlaydi, lekin har yili yozda bizni ko'rgani keladi. | amakim angliyada ishlaydi, lekin har yili yozda bizni ko'rgani keladi. |
| 72 | tse_c11_syllables_072 | Ukam juda aqlli bola, faqat ba'zan uy vazifasini oxirgi daqiqaga qoldiradi. | ukam juda aqlli bola, faqat ba'zan uy vazifasini oxirgi daqiqaga qoldiradi. |
| 73 | tse_c11_syllables_073 | O'g'lim ilk maoshini olgach, onasiga chiroyli ro'mol sovg'a qildi. | o'g'lim ilk maoshini olgach, onasiga chiroyli ro'mol sovg'a qildi. |
| 74 | tse_c11_syllables_074 | Bu qadimiy minora o'n ikkinchi asrda qurilgan. | bu qadimiy minora o'n ikkinchi asrda qurilgan. |
| 75 | tse_c11_syllables_075 | Arslonlar odatda kunning eng issiq paytida soyada dam olishadi. | arslonlar odatda kunning eng issiq paytida soyada dam olishadi. |
| 76 | tse_c11_syllables_076 | Ekspeditsiya a'zolari Elbrus cho'qqisiga chiqishdan oldin bir hafta mashq qilishdi. | ekspeditsiya a'zolari elbrus cho'qqisiga chiqishdan oldin bir hafta mashq qilishdi. |
| 77 | tse_c11_syllables_077 | Alp tog'laridagi ayrim qishloqlar qishda qorga ko'milib qoladi. | alp tog'laridagi ayrim qishloqlar qishda qorga ko'milib qoladi. |
| 78 | tse_c11_syllables_078 | Buvim oltmish yoshda bo'lsa ham, har kuni ertalab bog'da ishlaydi. | buvim oltmish yoshda bo'lsa ham, har kuni ertalab bog'da ishlaydi. |
| 79 | tse_c11_syllables_079 | Ustki qavatdagi qo'shnimizning qizi har kuni kechqurun pianino chaladi. | ustki qavatdagi qo'shnimizning qizi har kuni kechqurun pianino chaladi. |
| 80 | tse_c11_syllables_080 | Ostki tokchadagi kitoblarni olib, ularni yangi javonga terib chiqdim. | ostki tokchadagi kitoblarni olib, ularni yangi javonga terib chiqdim. |
| 81 | tse_c11_syllables_081 | Aytgancha, ertaga kutubxonada mashhur yozuvchi bilan uchrashuv bo'ladi. | aytgancha, ertaga kutubxonada mashhur yozuvchi bilan uchrashuv bo'ladi. |
| 82 | tse_c11_syllables_082 | Shifokor aytganidek, har kuni kamida sakkiz stakan suv ichishga harakat qilyapman. | shifokor aytganidek, har kuni kamida sakkiz stakan suv ichishga harakat qilyapman. |
| 83 | tse_c11_syllables_083 | Sinfdoshim kelajakda stomatolog bo'lmoqchi ekanini menga aytdi. | sinfdoshim kelajakda stomatolog bo'lmoqchi ekanini menga aytdi. |
| 84 | tse_c11_syllables_084 | Ekskursovod qadimiy sopol idishlar haqida qiziqarli voqealarni so'zlab berdi. | ekskursovod qadimiy sopol idishlar haqida qiziqarli voqealarni so'zlab berdi. |
| 85 | tse_c11_syllables_085 | Birinchi sinf o'quvchilari svetofor ishoralarini o'yin orqali o'rganishdi. | birinchi sinf o'quvchilari svetofor ishoralarini o'yin orqali o'rganishdi. |
| 86 | tse_c11_syllables_086 | Bolalarni yoshligidan tabiatni ongli ravishda asrashga o'rgatish kerak. | bolalarni yoshligidan tabiatni ongli ravishda asrashga o'rgatish kerak. |
| 87 | tse_c11_syllables_087 | Ingliz sayyohlar o'zbek palovini maqtab, uning retseptini so'rab olishdi. | ingliz sayyohlar o'zbek palovini maqtab, uning retseptini so'rab olishdi. |
| 88 | tse_c11_syllables_088 | Xorijiy tilni o'rganish uchun har kuni yigirma daqiqa podkast tinglayman. | xorijiy tilni o'rganish uchun har kuni yigirma daqiqa podkast tinglayman. |
| 89 | tse_c11_syllables_089 | Biologiya darsida o'qituvchi maket yordamida odam skeletining tuzilishini ko'rsatdi. | biologiya darsida o'qituvchi maket yordamida odam skeletining tuzilishini ko'rsatdi. |
| 90 | tse_c11_syllables_090 | Kimyo xonasining devoriga davriy jadval tasvirlangan katta plakat ilib qo'yilgan. | kimyo xonasining devoriga davriy jadval tasvirlangan katta plakat ilib qo'yilgan. |
| 91 | tse_c11_syllables_091 | Globusga qarab, bolalar qit'alar va okeanlarning nomlarini birma-bir aytib chiqishdi. | globusga qarab, bolalar qit'alar va okeanlarning nomlarini birma-bir aytib chiqishdi. |
| 92 | tse_c11_syllables_092 | Matematika o'qituvchimiz har bir mavzuni grafik va jadvallar orqali izohlaydi. | matematika o'qituvchimiz har bir mavzuni grafik va jadvallar orqali izohlaydi. |
| 93 | tse_c11_syllables_093 | Fizika darsida gravitatsiya qonunini oddiy tajribada sinab ko'rdik. | fizika darsida gravitatsiya qonunini oddiy tajribada sinab ko'rdik. |
| 94 | tse_c11_syllables_094 \* | Qizigan tandir ichida harorat uch yuz gradusga yetadi. | qizigan tandir ichida harorat uch yuz gradusga yetadi. |
| 95 | tse_c11_syllables_095 | Termizda yozda havo harorati qirq gradusdan ham oshadi. | termizda yozda havo harorati qirq gradusdan ham oshadi. |
| 96 | tse_c11_syllables_096 | Telefoningizdagi ilovani yangilab, profil ma'lumotlarini qayta kiriting. | telefoningizdagi ilovani yangilab, profil ma'lumotlarini qayta kiriting. |
| 97 | tse_c11_syllables_097 | Bu o'yinda qahramon ulkan labirintdan chiqish yo'lini topishi kerak. | bu o'yinda qahramon ulkan labirintdan chiqish yo'lini topishi kerak. |
| 98 | tse_c11_syllables_098 \* | Muhandis yangi printerni ishga tushirishdan oldin uni sinchiklab tekshirdi. | muhandis yangi printerni ishga tushirishdan oldin uni sinchiklab tekshirdi. |
| 99 | tse_c11_syllables_099 | Notanish manzildan kelgan elektron xatlarni ochmaslik tavsiya etiladi. | notanish manzildan kelgan elektron xatlarni ochmaslik tavsiya etiladi. |
| 100 | tse_c11_syllables_100 | Ortodont tishlari qiyshiq o'smirlarga maxsus breket taqishni tavsiya qildi. | ortodont tishlari qiyshiq o'smirlarga maxsus breket taqishni tavsiya qildi. |
| 101 | tse_c11_syllables_101 | Shahar klinikasida endi navbatni internet orqali olish mumkin. | shahar klinikasida endi navbatni internet orqali olish mumkin. |
| 102 | tse_c11_syllables_102 | Hayvonot bog'idagi krokodil suv ostida yarim soatgacha nafas olmay tura oladi. | hayvonot bog'idagi krokodil suv ostida yarim soatgacha nafas olmay tura oladi. |
| 103 | tse_c11_syllables_103 | Arktikada yashovchi oq ayiqlar ovqat izlab muz ustida uzoq masofalarni bosib o'tadi. | arktikada yashovchi oq ayiqlar ovqat izlab muz ustida uzoq masofalarni bosib o'tadi. |
| 104 | tse_c11_syllables_104 | Ishchilar ekskavator bilan yo'l bo'yidagi eski ariqni tozalashdi. | ishchilar ekskavator bilan yo'l bo'yidagi eski ariqni tozalashdi. |
| 105 | tse_c11_syllables_105 | Ilm-fan rivojlanishi tufayli ko'plab kasalliklarni davolash osonlashdi. | ilm-fan rivojlanishi tufayli ko'plab kasalliklarni davolash osonlashdi. |
| 106 | tse_c11_syllables_106 | Aqlli odam boshqalarning xatolaridan ham saboq oladi. | aqlli odam boshqalarning xatolaridan ham saboq oladi. |
| 107 | tse_c11_syllables_107 | Ko'p asrlar davomida Buyuk ipak yo'li Sharq va G'arbni bir-biriga bog'lab kelgan. | ko'p asrlar davomida buyuk ipak yo'li sharq va g'arbni bir-biriga bog'lab kelgan. |
| 108 | tse_c11_syllables_108 | Ortga qaytishga kech bo'lgani uchun sayyohlar tunni tog' etagidagi chodirlarda o'tkazishdi. | ortga qaytishga kech bo'lgani uchun sayyohlar tunni tog' etagidagi chodirlarda o'tkazishdi. |
| 109 | tse_c11_syllables_109 | Teatrga kirishdan oldin telefonlarni ovozsiz rejimga o'tkazish so'raladi. | teatrga kirishdan oldin telefonlarni ovozsiz rejimga o'tkazish so'raladi. |
| 110 | tse_c11_syllables_110 | Ukam futbol o'ynab kelgach, yangi krossovkasini loy qilib qo'yibdi. | ukam futbol o'ynab kelgach, yangi krossovkasini loy qilib qo'yibdi. |
| 111 | tse_c11_syllables_111 | Xolam yoz uchun yengil bluzka va uzun ko'ylak tikib oldi. | xolam yoz uchun yengil bluzka va uzun ko'ylak tikib oldi. |
| 112 | tse_c11_syllables_112 | Bu bronza haykal o'tgan asrning oxirida o'rnatilgan. | bu bronza haykal o'tgan asrning oxirida o'rnatilgan. |
| 113 | tse_c11_syllables_113 | Bilagidagi kumush braslet buvisidan qolgan esdalik edi. | bilagidagi kumush braslet buvisidan qolgan esdalik edi. |
| 114 | tse_c11_syllables_114 | Kvadrat shaklidagi xonaga onam tanlagan dumaloq gilam juda mos tushdi. | kvadrat shaklidagi xonaga onam tanlagan dumaloq gilam juda mos tushdi. |
| 115 | tse_c11_syllables_115 | Musiqa maktabida akam klarnet, singlim esa fleyta chalishni o'rganmoqda. | musiqa maktabida akam klarnet, singlim esa fleyta chalishni o'rganmoqda. |
| 116 | tse_c11_syllables_116 | Yangi standart bo'yicha barcha maktab o'quvchilari bir xil forma kiyadi. | yangi standart bo'yicha barcha maktab o'quvchilari bir xil forma kiyadi. |
| 117 | tse_c11_syllables_117 | Metro stansiyasida yo'lovchilar poyezdni bir necha daqiqa kutishdi. | metro stansiyasida yo'lovchilar poyezdni bir necha daqiqa kutishdi. |
| 118 | tse_c11_syllables_118 | Shahar klubida yoshlar uchun raqs kechasi bo'lib o'tdi. | shahar klubida yoshlar uchun raqs kechasi bo'lib o'tdi. |
| 119 | tse_c11_syllables_119 | Tragediyaning so'nggi pardasida bosh qahramon o'z xatosini anglaydi. | tragediyaning so'nggi pardasida bosh qahramon o'z xatosini anglaydi. |
| 120 | tse_c11_syllables_120 | Tilshunoslarning fikricha, bu eski so'z yorug'lik ma'nosini anglatadi. | tilshunoslarning fikricha, bu eski so'z yorug'lik ma'nosini anglatadi. |
| 121 | tse_c11_syllables_121 | Kitobni o'qib bo'lgach, muallif nima demoqchi bo'lganini endi angladim. | kitobni o'qib bo'lgach, muallif nima demoqchi bo'lganini endi angladim. |
| 122 | tse_c11_syllables_122 | Onamni ko'rgach, uni qanchalik sog'inganimni anglab yetdim. | onamni ko'rgach, uni qanchalik sog'inganimni anglab yetdim. |
| 123 | tse_c11_syllables_123 | Kecha universitetda yosh olimlar o'z loyihalari prezentatsiyasini o'tkazishdi. | kecha universitetda yosh olimlar o'z loyihalari prezentatsiyasini o'tkazishdi. |
| 124 | tse_c11_syllables_124 | Qal'a atrofidagi baland devorlar mustahkam granit toshlardan qurilgan. | qal'a atrofidagi baland devorlar mustahkam granit toshlardan qurilgan. |
| 125 | tse_c11_syllables_125 | Qishda issiq sviter va qalin paypoq kiyish shamollashning oldini oladi. | qishda issiq sviter va qalin paypoq kiyish shamollashning oldini oladi. |
| 126 | tse_c11_syllables_126 | Sirkdagi kloun bolalarni rangli sharlar bilan quvontirdi. | sirkdagi kloun bolalarni rangli sharlar bilan quvontirdi. |
| 127 | tse_c11_syllables_127 | Ertaklarda drakonlar ko'pincha g'or ichida xazina qo'riqlab yotadi. | ertaklarda drakonlar ko'pincha g'or ichida xazina qo'riqlab yotadi. |
| 128 | tse_c11_syllables_128 | Statistik ma'lumotlar shahar aholisi yildan yilga ortib borayotganini ko'rsatmoqda. | statistik ma'lumotlar shahar aholisi yildan yilga ortib borayotganini ko'rsatmoqda. |
| 129 | tse_c11_syllables_129 | Yil yakunida eng yaxshi ishlagan xodimlarga premiya berildi. | yil yakunida eng yaxshi ishlagan xodimlarga premiya berildi. |
| 130 | tse_c11_syllables_130 | Kutubxonachi eski kitoblarni skanerlab, raqamli shaklga o'tkazmoqda. | kutubxonachi eski kitoblarni skanerlab, raqamli shaklga o'tkazmoqda. |
| 131 | tse_c11_syllables_131 | Majlis protokolini kotiba tuzib, barcha ishtirokchilarga yubordi. | majlis protokolini kotiba tuzib, barcha ishtirokchilarga yubordi. |
| 132 | tse_c11_syllables_132 | Qo'shnimiz bu hafta oxirida boshqa shaharga ko'chib ketishini aytdi. | qo'shnimiz bu hafta oxirida boshqa shaharga ko'chib ketishini aytdi. |
| 133 | tse_c11_syllables_133 | Do'stim aytgan kitobni bir kechada o'qib tugatdim. | do'stim aytgan kitobni bir kechada o'qib tugatdim. |
| 134 | tse_c11_syllables_134 | Ko'prikdan o'tgach, o'ngga buriling va bekatgacha to'g'ri yuring. | ko'prikdan o'tgach, o'ngga buriling va bekatgacha to'g'ri yuring. |
| 135 | tse_c11_syllables_135 | Bu bog'da oltmishdan ortiq turdagi atirgullar o'stiriladi. | bu bog'da oltmishdan ortiq turdagi atirgullar o'stiriladi. |
| 136 | tse_c11_syllables_136 | Ilk qor yoqqan kuni ukam bilan hovlida qordan odam yasadik. | ilk qor yoqqan kuni ukam bilan hovlida qordan odam yasadik. |
| 137 | tse_c11_syllables_137 | Yigirmanchi asrda insoniyat birinchi marta koinotga uchdi. | yigirmanchi asrda insoniyat birinchi marta koinotga uchdi. |
| 138 | tse_c11_syllables_138 | Omborda qutilar ustma-ust taxlab qo'yilgan edi. | omborda qutilar ustma-ust taxlab qo'yilgan edi. |
| 139 | tse_c11_syllables_139 | Navoiy g'azallarida ishq mavzusi alohida o'rin tutadi. | navoiy g'azallarida ishq mavzusi alohida o'rin tutadi. |
| 140 | tse_c11_syllables_140 | Fransuz tili o'qituvchimiz Parijda besh yil yashagan ekan. | fransuz tili o'qituvchimiz parijda besh yil yashagan ekan. |
| 141 | tse_c11_syllables_141 | Plastik idishlar o'rniga shisha idishlardan foydalanish sog'liq uchun xavfsizroq. | plastik idishlar o'rniga shisha idishlardan foydalanish sog'liq uchun xavfsizroq. |
| 142 | tse_c11_syllables_142 \* | Talabalar uchinchi kursda traktor zavodida ikki oylik amaliyot o'tashadi. | talabalar uchinchi kursda traktor zavodida ikki oylik amaliyot o'tashadi. |
| 143 | tse_c11_syllables_143 | Dadam choyni har doim katta sopol krujkada ichadi. | dadam choyni har doim katta sopol krujkada ichadi. |
| 144 | tse_c11_syllables_144 | Aktyorlar sahnaga chiqish oldidan bir soatcha grim qilishadi. | aktyorlar sahnaga chiqish oldidan bir soatcha grim qilishadi. |
| 145 | tse_c11_syllables_145 | Yangi kvartalda bolalar maydonchasi va kichik park qurildi. | yangi kvartalda bolalar maydonchasi va kichik park qurildi. |
| 146 | tse_c11_syllables_146 | Bronxit bilan og'rigan bemorlarga ko'proq iliq suyuqlik ichish maslahat beriladi. | bronxit bilan og'rigan bemorlarga ko'proq iliq suyuqlik ichish maslahat beriladi. |
| 147 | tse_c11_syllables_147 | Ertalabki krossda maktab o'quvchilari besh kilometr masofani yugurib o'tishdi. | ertalabki krossda maktab o'quvchilari besh kilometr masofani yugurib o'tishdi. |
| 148 | tse_c11_syllables_148 | Musiqa klipini suratga olish uchun butun guruh tog'ga yo'l oldi. | musiqa klipini suratga olish uchun butun guruh tog'ga yo'l oldi. |
| 149 | tse_c11_syllables_149 | Keng prospekt bo'ylab yangi chinor ko'chatlari ekildi. | keng prospekt bo'ylab yangi chinor ko'chatlari ekildi. |
| 150 | tse_c11_syllables_150 | Aktrisa yangi filmda o'z rolini juda ishonarli ijro etdi. | aktrisa yangi filmda o'z rolini juda ishonarli ijro etdi. |

## Tahrirlar (40 ta)

| № | id | Tahrir | Eski matn | Yangi matn | Sabab |
|---:|---|---|---|---|---|
| 1 | tse_c01_okina_033 | tuzatildi | Kuzda yovvoyi g'ozlar to'da bo'lib janubga uchib ketadi. | Kuzda yovvoyi g'ozlar gala bo'lib janubdagi iliq o'lkalarga uchib ketadi. | Qushlar uchun "to'da" emas, "gala bo'lib" deyiladi. 3 ta o'/g' so'z bo'lishi uchun "iliq o'lkalarga" qo'shildi. |
| 2 | tse_c01_okina_044 | tuzatildi | Qishga tayyorgarlik ko'rayotgan bobom hovlida o'tin yorib, ularni devor yoniga taxlab qo'ydi. | Qishga tayyorgarlik ko'rayotgan bobom hovlida o'tin yorib, devor yoniga taxlab qo'ydi. | "O'tin" sanalmaydigan ot, shuning uchun "ularni" olib tashlandi. |
| 3 | tse_c01_okina_059 | tuzatildi | Qirg'iziston va Tojikiston O'zbekistonning qo'shni davlatlaridir. | Qirg'iziston va Tojikiston O'zbekistonning qo'shni davlatlaridandir. | "-dir" bilan gap qo'shnilarning to'liq ro'yxatidek o'qilardi; "-dandir" (qo'shnilaridan biri). |
| 4 | tse_c01_okina_072 | tuzatildi | Bugun o'g'lingiz maktabga kelmadi, sog'ligi yaxshimi yoki biror joyi og'riyaptimi? | Bugun o'g'lingiz maktabga kelmadi, sog'lig'i yaxshimi yoki biror joyi og'riyaptimi? | Imlo: sog'liq so'zining egalik shakli "sog'lig'i". |
| 5 | tse_c02_tutuq_023 | tuzatildi | Olimpiya mash'ali yoqilgach, o'yinlar rasman ochilgani e'lon qilindi. | O'yinlar rasman ochilgani e'lon qilingach, Olimpiya mash'ali yoqildi. | Fakt tartibi: avval o'yinlar ochilgani e'lon qilinadi, keyin mash'al yoqiladi. (Tahrirchi id'ni tse_c02_tutuq_123 deb yozgan.) |
| 6 | tse_c02_tutuq_030 | tuzatildi | Ma'lumotlarga ko'ra, Chimyonda yoz mo''tadil kelgani uchun u yerda ta'til o'tkazuvchilar soni ortib bormoqda. | Ma'lumotlarga ko'ra, Chimyonda yoz mo''tadil kelgani uchun ko'pchilik ta'tilini o'sha yerda o'tkazmoqda. | "Ta'til o'tkazuvchilar" kalka; tabiiy ibora bilan almashtirildi. |
| 7 | tse_c02_tutuq_049 | tuzatildi | Kuchli shamol ta'sirida cho'qqiga chiqish uchun qilgan sa'y-harakatlarimiz natija bermadi. | Cho'qqiga chiqish uchun qilgan sa'y-harakatlarimiz kuchli shamol ta'sirida natija bermadi. | Ikki ma'nolilik: sabab ("kuchli shamol ta'sirida") endi "natija bermadi"ga bog'langan. |
| 8 | tse_c02_tutuq_070 | tuzatildi | Shahmat musobaqasida o'n ikki yoshli ishtirokchi o'z iste'dodi va qat'iyati bilan tajribali raqibini mag'lub etdi. | Shaxmat musobaqasida o'n ikki yoshli ishtirokchi o'z iste'dodi va qat'iyati bilan tajribali raqibini mag'lub etdi. | Imlo: standart shakl "shaxmat". |
| 9 | tse_c02_tutuq_072 | tuzatildi | Fiziklar yorug'likka yaqin sur'atda harakatlanuvchi zarrachalar haqida yangi ma'lumotlar olishdi. | Fiziklar yorug'lik tezligiga yaqin sur'atda harakatlanuvchi zarrachalar haqida yangi ma'lumotlar olishdi. | Ma'no: yorug'lik tezlik emas; "yorug'lik tezligiga yaqin". |
| 10 | tse_c02_tutuq_087 | tuzatildi | Ob-havoga qat'i nazar, bobom har kuni ertalab bog'da sayr qilib, gullarning holatiga e'tibor beradi. | Ob-havodan qat'i nazar, bobom har kuni ertalab bog'da sayr qilib, gullarning holatiga e'tibor beradi. | Kelishik: "qat'i nazar" chiqish kelishigi bilan ishlatiladi: "ob-havodan". |
| 11 | tse_c02_tutuq_094 | tuzatildi | Ota-onam musiqa to'garagiga qatnashish qarorimni ma'qullab, tug'ilgan kunimda menga gitara in'om etishdi. | Ota-onam musiqa to'garagiga qatnash qarorimni ma'qullab, tug'ilgan kunimda menga gitara in'om etishdi. | Fe'l va kelishik: "-ga qatnamoq" ("to'garagiga qatnash"); "qatnashmoq" "-da" bilan keladi. |
| 12 | tse_c03_ng_034 | tuzatildi | Sinfimizning eng a'lochi o'quvchisi viloyat olimpiadasida g'olib chiqdi. | Sinfimizning eng yaxshi o'quvchisi viloyat olimpiadasida g'olib chiqdi. | "A'lochi" darajalanmaydi, "eng a'lochi" g'alati; "eng yaxshi o'quvchisi". |
| 13 | tse_c03_ng_054 | tuzatildi | Namanganga boradigan avtobus keyingi soatda jo'naydi. | Namanganga boradigan keyingi avtobus bir soatdan so'ng jo'naydi. | "Keyingi soatda" kalka; "bir soatdan so'ng" (endi so'z oxiridagi ng ham bor). |
| 14 | tse_c04_homograph_033 | almashtirildi | Dam olish maskanida katta yasama ko'l barpo etilgan. | Mehmonxona zalidagi yasama gullar xuddi haqiqiysidek ko'rinadi. | "Yasama ko'l" g'alati birikma ("sun'iy ko'l" deyiladi); yangi gap: "yasama gullar" (sifat, ya-sa-MA). |
| 15 | tse_c05_intonation_036 | tuzatildi | Navro'z bayrami har yili bahorda, yigirma birinchi mart kuni nishonlanadi. | Navro'z bayrami har yili bahorda, kecha bilan kunduz tenglashgan kuni nishonlanadi. | tse_c06_numbers_001 bilan deyarli bir xil edi; yangi darak javob, savol jufti o'zgarmagan. |
| 16 | tse_c06_numbers_006 | tuzatildi | Bolaning tana harorati 38,5 darajaga ko'tarilgani uchun shifokor chaqirildi. | Bolaning tana harorati 39 darajaga ko'tarilgani uchun shifokor chaqirildi. | "38,5" tana harorati uchun "o'ttiz sakkiz yarim" deb o'qiladi; butun son 39 olindi. |
| 17 | tse_c06_numbers_010 | tuzatildi | 2025/2026 o'quv yilida maktabimizning 1-sinflariga 150 nafar bola qabul qilindi. | 2025-2026-o'quv yilida maktabimizning 1-sinflariga 150 nafar bola qabul qilindi. | "2025/2026" nostandart yozuv; IMLO bo'yicha "2025-2026-o'quv yili" (o'qilishi o'zgarmadi). |
| 18 | tse_c06_numbers_014 | tuzatildi | Tanlovga arizalar 15.01.2027 gacha qabul qilinadi. | Tanlovga arizalar 2027-yil 15-yanvargacha qabul qilinadi. | "15.01.2027 gacha" da qo'shimcha yilga qo'shilardi va ajratib yozilgan edi; "2027-yil 15-yanvargacha". |
| 19 | tse_c06_numbers_036 | tuzatildi | Palov damlash uchun bozordan 1,5 kg guruch va 1 kg mol go'shti oldik. | Palov damlash uchun bozordan 2 kg guruch va 1 kg mol go'shti oldik. | "1,5 kg" bozorda "bir yarim kilo" deb o'qiladi; "2 kg" olindi. |
| 20 | tse_c06_numbers_062 | tuzatildi | Fermer bu bahorda 2,5 gektar yerga kartoshka ekdi. | Fermer bu bahorda 2,7 gektar yerga kartoshka ekdi. | "2,5 gektar" "ikki yarim" deb o'qiladi; "2,7" ("ikki butun o'ndan yetti"). |
| 21 | tse_c07_abbrev_011 | almashtirildi | YeI fuqarolari a'zo davlatlar hududida vizasiz sayohat qila oladi. | Yangi ochilgan MCHJ xodimlari uchun malaka oshirish kurslari tashkil etildi. | "YeI" harflab o'qilmaydi ("Yevropa Ittifoqi" deyiladi); harflab o'qiladigan MCHJ bilan almashtirildi. |
| 22 | tse_c07_abbrev_012 | almashtirildi | YeI mamlakatlarining ko'pchiligida yevro asosiy pul birligi hisoblanadi. | Ko'plab MCHJlar o'z mahsulotlarini onlayn do'konlar orqali sotmoqda. | "YeI" harflab o'qilmaydi; MCHJlar (em-che-jelar). |
| 23 | tse_c07_abbrev_013 | almashtirildi | O'zbekistonda yetishtirilgan quritilgan mevalar YeI bozorida tobora ko'proq xaridor topmoqda. | Olimlar qadimiy suyak qoldiqlaridan ajratib olingan DNKni o'rganib, yangi xulosalarga kelishdi. | "YeI" harflab o'qilmaydi; DNK (de-en-ka). Taklif qilingan SSV ham ko'pincha vazirlikning to'liq nomi bilan o'qiladi. |
| 24 | tse_c07_abbrev_031 | almashtirildi | Bozordan 2 kg pomidor va bir bog' ko'kat olib keldim. | Do'kondan 2 kg shakar va bir quti choy sotib oldim. | tse_c06_numbers_044 ga o'xshash edi ("bozordan ... ko'kat" sahnasi to'plamda 4 marta bor edi). |
| 25 | tse_c07_abbrev_059 | tuzatildi | Xamir uchun 1 kg un, 3 ta tuxum va 0,5 l sut tayyorlab qo'ying. | Xamir uchun 1 kg un, 3 ta tuxum va 500 ml iliq sut tayyorlab qo'ying. | "0,5 l" retseptda "yarim litr" deb o'qiladi; "500 ml" ("besh yuz millilitr"). |
| 26 | tse_c07_abbrev_061 | qo'shildi | (yangi) | Tog' daryosi bo'yida quvvati 12 MVt bo'lgan kichik GES qurilmoqda. | Yangi gap: avval rad etilgan 6 ta gap o'rniga (frontend "ming km", "mln km", "ming t" va "ga" ni o'qimaydi). |
| 27 | tse_c07_abbrev_062 | qo'shildi | (yangi) | Dunyodagi birinchi AES 1954-yilda Obninsk shahrida ishga tushirilgan. | Yangi gap: rad etilgan gaplar o'rniga. |
| 28 | tse_c07_abbrev_063 | qo'shildi | (yangi) | Shifokor kuniga ikki mahal 250 mg dori ichishni buyurdi. | Yangi gap: rad etilgan gaplar o'rniga. |
| 29 | tse_c07_abbrev_064 | qo'shildi | (yangi) | Choynakka 5 g ko'k choy solib, ustidan 300 ml qaynoq suv quying. | Yangi gap: rad etilgan gaplar o'rniga. |
| 30 | tse_c07_abbrev_065 | qo'shildi | (yangi) | Oy Yer atrofida taxminan 384 000 km masofada aylanadi. | Yangi gap: rad etilgan tse_c07_abbrev_049 ning tuzatilgan shakli ("384 ming km" o'rniga "384 000 km"). |
| 31 | tse_c07_abbrev_066 | qo'shildi | (yangi) | Yangi changyutgichning quvvati 1800 Vt bo'lsa ham, u juda kam shovqin chiqaradi. | Yangi gap: rad etilgan gaplar o'rniga. |
| 32 | tse_c08_clusters_027 | tuzatildi | Dasturchi algoritmni optimallashtirgach, programma sezilarli darajada tez ishlay boshladi. | Dasturchi algoritmni optimallashtirgach, smartfondagi dastur sezilarli darajada tez ishlay boshladi. | "Programma" eskirgan ruscha so'z; "dastur". 2 ta undosh birikmali so'z bo'lishi uchun "smartfondagi" qo'shildi. |
| 33 | tse_c08_clusters_065 | tuzatildi | Tekst faylini saqlashdan oldin shrift o'lchamini kattalashtiring. | Matn faylini saqlashdan oldin shrift o'lchamini kattalashtiring. | "Tekst" og'zaki ruscha so'z; "matn". |
| 34 | tse_c08_clusters_073 | tuzatildi | Ilmiy ekspeditsiya a'zolari Orolbo'yi cho'llarida qum bo'ronlarining traektoriyasini o'rganishdi. | Ilmiy ekspeditsiya a'zolari Orolbo'yi cho'llarida qum bo'ronlarining trayektoriyasini o'rganishdi. | Imlo: unlidan keyingi ruscha "e" "ye" bilan yoziladi: "trayektoriya". |
| 35 | tse_c09_long_001 | tuzatildi | Kecha kechqurun kuchli yomg'ir yog'gani sababli ertalab ko'chalar loy-balchiq bo'lib qolgan edi, shuning uchun bolalar rezina etiklarini kiyib, soyabonlarini ham o'zlari bilan olib, maktabga jo'nab ketishdi. | Kecha kechqurun kuchli yomg'ir yoqqani sababli ertalab ko'chalar loy-balchiq bo'lib qolgan edi, shuning uchun bolalar rezina etiklarini kiyib, soyabonlarini ham o'zlari bilan olib, maktabga jo'nab ketishdi. | Imlo: yog' + -gan = "yoqqan" (tse_c11_syllables_136 dagi "qor yoqqan" bilan bir xil). |
| 36 | tse_c10_names_046 | tuzatildi | Nikolay Gogol bir necha yil Rimda yashab, O'lik jonlar asari ustida ishlagan. | Nikolay Gogol bir necha yil Rimda yashab, eng mashhur asarlaridan biri ustida o'sha yerda ishlagan. | Frontend xatosi: "O'lik jonlar" "olik jonlar" bo'lib o'qilardi; asar nomi gapdan olib tashlandi. |
| 37 | tse_c11_syllables_011 | tuzatildi | Har bir student semestr oxirida yozma imtihon topshiradi. | Har bir talaba semestr oxirida yozma imtihon topshirib, kerakli kreditlarni to'playdi. | "Student" o'rniga standart "talaba"; CCV bo'g'ini saqlanishi uchun "kreditlarni" qo'shildi. |
| 38 | tse_c11_syllables_094 | almashtirildi | Bolaning tana harorati kechasi o'ttiz sakkiz gradusga ko'tarilgani uchun shifokor chaqirdik. | Qizigan tandir ichida harorat uch yuz gradusga yetadi. | tse_c06_numbers_006 bilan bir xil sahna edi (bolaning isitmasi); yangi gap (CCV: gradusga). |
| 39 | tse_c11_syllables_098 | tuzatildi | Muhandis yangi programmani ishga tushirishdan oldin uni sinchiklab tekshirdi. | Muhandis yangi printerni ishga tushirishdan oldin uni sinchiklab tekshirdi. | "Programma" eskirgan; "printer" olindi (CCVC bo'g'ini saqlandi). |
| 40 | tse_c11_syllables_142 | tuzatildi | Talabalar uchinchi kursda zavodda ikki oylik praktika o'tashadi. | Talabalar uchinchi kursda traktor zavodida ikki oylik amaliyot o'tashadi. | "Praktika" o'rniga standart "amaliyot"; CCVC bo'g'ini uchun "traktor zavodida". |

Avval rad etilgan 6 ta gap (`tts_eval_v1_rejected.jsonl`, frontend birlikni o'qimagani uchun) to'plamga kirmaydi.
