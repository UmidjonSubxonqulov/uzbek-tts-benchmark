"""Check the HF token from .env without printing it: token validity, role, gated access to FeruzaSpeech."""
import json, sys, urllib.request, urllib.error

REPO = "k2speech/FeruzaSpeech"
REV = "9e37b385d9b11c7cfaa042ee16db389c2f74c82c"


def read_token(path):
    raw = open(path, "rb").read().decode("utf-8-sig")
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("HF_TOKEN"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def req(url, token, method="GET"):
    r = urllib.request.Request(url, method=method, headers={"Authorization": f"Bearer {token}"})
    opener = urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(r, timeout=30) as resp:
            return resp.status, resp.read() if method == "GET" else b""
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tok = read_token(sys.argv[1])
    if not tok:
        print("HF_TOKEN topilmadi"); return 2
    print(f"token formati: {'hf_ bilan boshlanadi' if tok.startswith('hf_') else 'NOTO`G`RI prefiks'}, uzunligi {len(tok)}, bo'sh joy/qo'shtirnoq: {'yo`q' if tok == tok.strip() and ' ' not in tok else 'BOR'}")
    code, body = req("https://huggingface.co/api/whoami-v2", tok)
    if code != 200:
        print(f"whoami: HTTP {code} -> token ishlamayapti"); return 1
    who = json.loads(body)
    at = (who.get("auth") or {}).get("accessToken") or {}
    print(f"whoami: OK, akkaunt: {who.get('name')}, token nomi: {at.get('displayName')}, turi: {at.get('role')}")
    code, body = req(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/test.tsv", tok, method="HEAD")
    state = {200: "RUXSAT BOR", 302: "RUXSAT BOR", 307: "RUXSAT BOR", 401: "token rad etildi", 403: "hali ruxsat yo'q (so'rov kutilmoqda yoki rad etilgan)"}.get(code, "noma'lum")
    print(f"FeruzaSpeech gated fayl (test.tsv @ {REV[:8]}): HTTP {code} -> {state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
