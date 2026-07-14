"""Ensambla el dataset de entrenamiento de esdrac (Fase 4) en train.jsonl."""
import json, re, random, pathlib

random.seed(42)
BASE = pathlib.Path(r"D:\esdrac")
CORPUS = BASE / "corpus_mallorqui_modern"
OUT = BASE / "train.jsonl"

ejemplos = []


def load_jsonl(path, veces=1):
    n = 0
    for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        for _ in range(veces):
            ejemplos.append(obj)
        n += 1
    return n


# conjuntos pequeños: se duplican para darles peso frente a las rondaies
n_cens = load_jsonl(BASE / "ft_descensura.jsonl", veces=2)
n_mall = load_jsonl(BASE / "ft_mallorqui_sintetic.jsonl", veces=2)
n_gen = load_jsonl(BASE / "ft_mallorqui_gen.jsonl", veces=2)     # vocab validado
n_fra = load_jsonl(BASE / "ft_mallorqui_frases.jsonl", veces=3)   # FRASES/diálogos
n_fra2 = load_jsonl(BASE / "ft_mallorqui_frases2.jsonl", veces=3)  # refinado (Noltros, Tenc, 1a pers)
n_repl = load_jsonl(BASE / "ft_replay.jsonl", veces=2)

# rondaies -> trocear en pasajes y envolver como instrucción
TPL_CONTA = [
    "Conta'm una rondaia mallorquina.",
    "Escriu un tros de rondaia en bon mallorquí.",
    "Fes-me un relat curt a l'estil de ses rondaies mallorquines.",
    "Explica'm una història en mallorquí, com ses rondaies d'en Jordi des Racó.",
]


def trocear(texto, max_chars=1500):
    frases = re.split(r"(?<=[.!?—])\s+", texto)
    trozos, actual = [], ""
    for f in frases:
        if len(actual) + len(f) > max_chars and actual:
            trozos.append(actual.strip())
            actual = ""
        actual += " " + f
    if actual.strip():
        trozos.append(actual.strip())
    return [t for t in trozos if len(t) > 200]


n_rond_chunks = 0
rondaia_examples = []
for f in sorted(CORPUS.glob("*.txt")):
    texto = f.read_text(encoding="utf-8")
    for trozo in trocear(texto):
        # v5: pasaje ENTERO y coherente (sin 'continua', que causaba bucles)
        user = random.choice(TPL_CONTA)
        assistant = trozo
        rondaia_examples.append({"messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]})
        n_rond_chunks += 1

# limitar rondaies para no ahogar al resto
random.shuffle(rondaia_examples)
CAP = 60   # v5: menos rondaies para no ahogar el mallorquí moderno limpio
rondaia_examples = rondaia_examples[:CAP]
ejemplos.extend(rondaia_examples)

random.shuffle(ejemplos)
with OUT.open("w", encoding="utf-8") as fo:
    for e in ejemplos:
        fo.write(json.dumps(e, ensure_ascii=False) + "\n")

print(f"Descensura: {n_cens} x2 | Mall.sint.: {n_mall} x2 | Mall.gen.: {n_gen} x2 | Mall.frases: {n_fra} x3 | Mall.frases2: {n_fra2} x3 | Repaso: {n_repl} x2")
print(f"Rondaies: {n_rond_chunks} trozos, usados {len(rondaia_examples)} (cap {CAP})")
print(f"TOTAL ejemplos en {OUT.name}: {len(ejemplos)}")
