import re, html, requests
API = "https://ca.wikisource.org/w/api.php"
S = requests.Session(); S.headers.update({"User-Agent": "esdrac-corpus/0.1"})

def api(**p):
    p.setdefault("format", "json"); p.setdefault("formatversion", 2)
    return S.get(API, params=p, timeout=30).json()

def list_all(prefix):
    pages, cont = [], None
    while True:
        q = dict(action="query", list="allpages", apprefix=prefix, apnamespace=0, aplimit="500")
        if cont: q["apcontinue"] = cont
        r = api(**q); pages += [x["title"] for x in r["query"]["allpages"]]
        cont = r.get("continue", {}).get("apcontinue")
        if not cont: break
    return pages

def get_plain(title):
    r = api(action="parse", page=title, prop="text")
    if "parse" not in r: return None
    t = r["parse"]["text"]
    t = re.sub(r"<(script|style|table).*?</\1>", "", t, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t); t = html.unescape(t)
    t = re.sub(r"\[\d+\]", "", t); t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n\n", t)
    return t.strip()

paginas = list_all("ARMJR I - 1896")
print("Páginas de Vol I 1896:")
for p in paginas: print("  -", p)
# elegir una que parezca cuento (tiene subpágina con título de cuento)
cuentos = [p for p in paginas if "/" in p and not re.search(r"(Índex|Index|Pr[oò]leg|Introducci)", p)]
if cuentos:
    ej = cuentos[1] if len(cuentos) > 1 else cuentos[0]
    print(f"\n=== {ej} ===\n")
    print((get_plain(ej) or "")[:1400])
