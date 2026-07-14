"""Inventario completo de páginas ARMJR y muestra de texto de 1915."""
import re, html, requests
from collections import Counter

API = "https://ca.wikisource.org/w/api.php"
S = requests.Session()
S.headers.update({"User-Agent": "esdrac-corpus/0.1 (personal LLM research)"})


def api(**params):
    params.setdefault("format", "json")
    params.setdefault("formatversion", 2)
    return S.get(API, params=params, timeout=30).json()


def list_all(prefix):
    pages, cont = [], None
    while True:
        p = dict(action="query", list="allpages", apprefix=prefix,
                 apnamespace=0, aplimit="500")
        if cont:
            p["apcontinue"] = cont
        r = api(**p)
        pages += [x["title"] for x in r["query"]["allpages"]]
        cont = r.get("continue", {}).get("apcontinue")
        if not cont:
            break
    return pages


def get_plain(title):
    r = api(action="parse", page=title, prop="text")
    if "parse" not in r:
        return None
    t = r["parse"]["text"]
    t = re.sub(r"<(script|style|table).*?</\1>", "", t, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    t = re.sub(r"\[\d+\]", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n\n", t)
    return t.strip()


todo = list_all("ARMJR")
print(f"TOTAL páginas que empiezan por 'ARMJR': {len(todo)}")

# agrupar por prefijo antes de la primera '/'
buckets = Counter(t.split("/")[0] for t in todo)
print("\nPor volumen/edición:")
for k, v in sorted(buckets.items()):
    print(f"  {v:3d}  {k}")

# muestra de texto: primera de la edición 1915 que no sea índice
cand = [t for t in todo if "1915" in t and "/" in t]
print(f"\nTextos 1915 con subpágina: {len(cand)}")
if cand:
    ej = cand[0]
    print(f"\n=== MUESTRA: {ej} ===")
    txt = get_plain(ej)
    print(f"(longitud: {len(txt)} caracteres)\n")
    print(txt[:1000])
