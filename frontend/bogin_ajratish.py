"""O'zbekcha so'zlarni bo'g'inlarga ajratish."""

HARF_BIRIKMALARI = {"ch", "sh", "o'", "g'"}   # bitta harf sanaladigan birikmalar
UNLILAR = {"a", "e", "i", "o", "u", "o'"}
TUTUQ = "'"                                   # tutuq belgisi: ta'lim, san'at

# o‘, g‘, ma’no, o`zbek kabi yozilishlardagi apostroflarni oddiy ' ga keltiradi
APOSTROF_JADVALI = str.maketrans(dict.fromkeys("ʻʼ‘’`", "'"))


def harflarga_ajratish(soz: str) -> list[str]:
    """So'zni harflarga ajratadi: ch, sh, o', g' bitta harf sanaladi."""
    soz = soz.strip().lower().translate(APOSTROF_JADVALI)
    harflar, i = [], 0
    while i < len(soz):
        qadam = 2 if soz[i:i + 2] in HARF_BIRIKMALARI else 1
        harflar.append(soz[i:i + qadam])
        i += qadam
    return harflar


def bogin_ajratish(soz: str) -> list[str]:
    """So'zni bo'g'inlarga ajratadi (har bir bo'g'inda bitta unli bo'ladi).

    >>> bogin_ajratish("o'qituvchi")
    ["o'", 'qi', 'tuv', 'chi']
    """
    harflar = harflarga_ajratish(soz)
    if not harflar:
        return []

    unli_indekslar = [i for i, harf in enumerate(harflar) if harf in UNLILAR]

    # Har bir keyingi unli yangi bo'g'in boshlaydi. Uning oldidagi undosh ham
    # shu bo'g'inga o'tadi (ki-tob, mak-tab), unli yoki tutuq belgisi esa
    # oldingi bo'g'inda qoladi (o-i-la, san'-at).
    chegaralar = [0]
    for i in unli_indekslar[1:]:
        oldingi = harflar[i - 1]
        chegaralar.append(i if oldingi in UNLILAR or oldingi == TUTUQ else i - 1)
    chegaralar.append(len(harflar))

    return ["".join(harflar[a:b]) for a, b in zip(chegaralar, chegaralar[1:])]


def main() -> None:
    soz = input("So'zni kiriting: ")
    print("-".join(bogin_ajratish(soz)))


if __name__ == "__main__":
    main()
