"""Descarga y limpia las rondaies del Aplec (Wikisource) a corpus_mallorqui/."""
import re, html, time, pathlib, requests

API = "https://ca.wikisource.org/w/api.php"
OUT = pathlib.Path(r"D:\esdrac\corpus_mallorqui")
OUT.mkdir(exist_ok=True)
S = requests.Session()
S.headers.update({"User-Agent": "esdrac-corpus/0.1 (personal LLM research)"})


def api(**p):
    p.setdefault("format", "json"); p.setdefault("formatversion", 2)
    for intento in range(4):
        try:
            r = S.get(API, params=p, timeout=30)
            return r.json()
        except Exception as e:
            print(f"    (reintento {intento+1}/4 tras error: {type(e).__name__})")
            time.sleep(2 * (intento + 1))
    return {}


def list_all(prefix):
    pages, cont = [], None
    while True:
        q = dict(action="query", list="allpages", apprefix=prefix, apnamespace=0, aplimit="500")
        if cont: q["apcontinue"] = cont
        r = api(**q); pages += [x["title"] for x in r["query"]["allpages"]]
        cont = r.get("continue", {}).get("apcontinue")
        if not cont: break
    return pages


def get_clean(title):
    r = api(action="parse", page=title, prop="text")
    if "parse" not in r: return None
    t = r["parse"]["text"]
    t = re.sub(r"<(script|style|table).*?</\1>", "", t, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n\n", t)
    # cortar la navegación de cabecera: todo hasta el primer marcador de página "[ 1 ]"
    m = re.search(r"\[\s*1\s*\]", t)
    if m:
        t = t[m.end():]
    # quitar los marcadores de página restantes "[ 12 ]"
    t = re.sub(r"\[\s*\d+\s*\]", "", t)
    # quitar posibles restos de navegación al final
    t = re.sub(r"\s+", " ", t).strip()
    return t


todo = list_all("ARMJR")
# textos reales = subpáginas de una edición, excluyendo índices y advertencias
def es_cuento(t):
    return ("/" in t
            and re.search(r"\d{4}", t)
            and not re.search(r"(Advertencia|Índex|Index|Pr[oò]leg|Introducci)", t, re.I))

cuentos = [t for t in todo if es_cuento(t)]
print(f"Cuentos a descargar: {len(cuentos)}")

total_chars = 0
guardados = 0
for i, title in enumerate(cuentos, 1):
    nombre_prev = re.sub(r"[^\w\-]+", "_", title.split("/")[-1]).strip("_") + ".txt"
    if (OUT / nombre_prev).exists():
        total_chars += len((OUT / nombre_prev).read_text(encoding="utf-8"))
        guardados += 1
        print(f"  [{i}/{len(cuentos)}] ya existe -> {nombre_prev}")
        continue
    txt = get_clean(title)
    if not txt or len(txt) < 200:
        print(f"  [{i}/{len(cuentos)}] OMITIDO (vacío/corto): {title}")
        continue
    nombre = re.sub(r"[^\w\-]+", "_", title.split("/")[-1]).strip("_") + ".txt"
    (OUT / nombre).write_text(txt, encoding="utf-8")
    total_chars += len(txt)
    guardados += 1
    print(f"  [{i}/{len(cuentos)}] {len(txt):6d} car  -> {nombre}")
    time.sleep(0.3)

palabras = total_chars // 6  # aprox
print(f"\nGuardados {guardados} textos en {OUT}")
print(f"Total ~{total_chars} caracteres (~{palabras} palabras)")
