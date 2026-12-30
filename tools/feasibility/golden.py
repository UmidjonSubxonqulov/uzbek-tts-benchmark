import sys, importlib.util
def main():
    spec = importlib.util.spec_from_file_location("bogin_ajratish", sys.argv[1])
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    gold = {"salom":"sa-lom","kitob":"ki-tob","maktab":"mak-tab","oila":"o-i-la","o'qituvchi":"o'-qi-tuv-chi",
            "san'at":"san'-at","ma'no":"ma'-no","do'stlar":"do'st-lar","transport":"trans-port","stol":"stol",
            "katta":"kat-ta","Toshkent":"tosh-kent","singil":"sin-gil","dengiz":"den-giz","ko'ngil":"ko'n-gil",
            "tongda":"tong-da","menga":"men-ga","mung'aymoq":"mun-g'ay-moq","ota-ona":"o-ta-o-na"}
    bad = 0
    for w, exp in gold.items():
        got = "-".join(m.bogin_ajratish(w))
        ok = got == exp; bad += not ok
        print(("OK  " if ok else "FAIL"), w, "->", got, "" if ok else f"(expected {exp})")
    for w, exp in {"tong":['t','o','ng'],"singil":['s','i','n','g','i','l'],"o'qituvchi":["o'",'q','i','t','u','v','ch','i']}.items():
        got = m.harflarga_ajratish(w); ok = got == exp; bad += not ok
        print(("OK  " if ok else "FAIL"), w, "->", got)
    for w in ["tongda","singlim","keldi","olma","ming","keling","bodring","qo'ng'iroq","mo''jiza","spektr","Qur'on","e'lon"]:
        print("   ", w, "->", m.bogin_ajratish(w), m.harflarga_ajratish(w))
    print("FAILS:", bad)
if __name__ == "__main__":
    main()
