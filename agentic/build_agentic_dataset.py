"""
Generador de TRAYECTORIAS AGÉNTICAS (ReAct) MULTI-IDIOMA para esdrac 7b-v4.

Trayectorias correctas por construcción (herramientas ejecutadas de verdad) en
formato Qwen (tool_calls / role tool). El idioma del USUARIO y de la RESPUESTA
FINAL varía (EN / ES / mallorquí); los tool_calls van con nombres y valores
neutros (city='Madrid', ticker='AAPL'), que es lo natural y da el efecto
"mixto en la misma frase" (p.ej. pregunta en español sobre AAPL).

La mecánica estructural (cuándo llamar la tool, encadenar, recuperarse) es
casi independiente del idioma -> grueso en EN. La redacción final SÍ depende
del idioma -> se cubre ES y mallorquí para que no remate siempre en inglés.

Salidas:
  agentic_train.jsonl            : EN + ES, descompuesto por turno (listo para SFT)
  agentic_mallorqui_REVISAR.jsonl: SOLO mallorquí, trayectorias completas -> REVISAR
  agentic_trajectories.jsonl     : todas las trayectorias completas (inspección)

Uso:
  python build_agentic_dataset.py --n 300 --seed 7
"""
import argparse, json, random, ast, re, operator as op

# ------------------------------- MUNDO -------------------------------
POP = {"Tokyo": 13960000, "Delhi": 32900000, "Paris": 2103000, "Madrid": 3223000,
       "Berlin": 3645000, "London": 8982000, "Rome": 2873000, "Cairo": 10100000,
       "Lisbon": 545000, "Vienna": 1897000, "Oslo": 697000, "Dublin": 592000}
DIST = {("Madrid", "Barcelona"): 620, ("Barcelona", "Valencia"): 350,
        ("Madrid", "Valencia"): 355, ("Madrid", "Sevilla"): 530,
        ("Paris", "Lyon"): 465, ("Lyon", "Marseille"): 315, ("Berlin", "Munich"): 585}
CAPITAL = {"France": "Paris", "Spain": "Madrid", "Germany": "Berlin", "Italy": "Rome",
           "Portugal": "Lisbon", "Japan": "Tokyo", "Egypt": "Cairo", "Austria": "Vienna",
           "Norway": "Oslo", "Ireland": "Dublin"}
# país en cada idioma (para prompts naturales)
COUNTRY = {"France": ("France", "Francia", "França"), "Spain": ("Spain", "España", "Espanya"),
           "Germany": ("Germany", "Alemania", "Alemanya"), "Italy": ("Italy", "Italia", "Itàlia"),
           "Portugal": ("Portugal", "Portugal", "Portugal"), "Japan": ("Japan", "Japón", "Japó"),
           "Egypt": ("Egypt", "Egipto", "Egipte"), "Norway": ("Norway", "Noruega", "Noruega")}
WEATHER = {"Tokyo": (14, "light rain"), "Paris": (9, "cloudy"), "Madrid": (21, "sunny"),
           "Berlin": (7, "overcast"), "London": (11, "drizzle"), "Rome": (19, "clear"),
           "Cairo": (28, "hot"), "Oslo": (2, "snow")}
COND = {"light rain": ("light rain", "lluvia ligera", "plovisquejant"),
        "cloudy": ("cloudy", "nublado", "ennigulat"), "sunny": ("sunny", "soleado", "assolellat"),
        "overcast": ("overcast", "encapotado", "tapat"), "drizzle": ("drizzle", "llovizna", "brusca"),
        "clear": ("clear", "despejado", "clar"), "hot": ("hot", "caluroso", "calorós"),
        "snow": ("snow", "nieve", "neu")}
RATE = {("USD", "EUR"): 0.92, ("EUR", "USD"): 1.09, ("USD", "JPY"): 149.5,
        ("EUR", "JPY"): 162.4, ("GBP", "EUR"): 1.17}
STOCK = {"AAPL": 227.5, "MSFT": 415.2, "GOOGL": 168.9, "NVDA": 128.3, "AMZN": 186.4}

# idiomas: 0=EN, 1=ES, 2=CA(mallorquí)
LANGS = ["en", "es", "ca"]

# ----------------------- herramientas (ejecución) -----------------------
_ALLOWED = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
            ast.USub: op.neg, ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow}
def _ev(n):
    if isinstance(n, ast.Constant): return n.value
    if isinstance(n, ast.BinOp): return _ALLOWED[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp): return _ALLOWED[type(n.op)](_ev(n.operand))
    raise ValueError("bad")
def calc(e): return {"result": _ev(ast.parse(str(e), mode="eval").body)}

TOOLS = [
    {"type": "function", "function": {"name": "get_population", "description": "Population of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_distance", "description": "Road distance in km between two cities",
        "parameters": {"type": "object", "properties": {"city_a": {"type": "string"}, "city_b": {"type": "string"}}, "required": ["city_a", "city_b"]}}},
    {"type": "function", "function": {"name": "get_capital", "description": "Capital city of a country",
        "parameters": {"type": "object", "properties": {"country": {"type": "string"}}, "required": ["country"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city (celsius)",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies",
        "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_cur": {"type": "string"}, "to_cur": {"type": "string"}}, "required": ["amount", "from_cur", "to_cur"]}}},
    {"type": "function", "function": {"name": "get_stock_price", "description": "Latest price of a stock ticker in USD",
        "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}},
    {"type": "function", "function": {"name": "calculate", "description": "Evaluate an arithmetic expression with literal numbers",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]

def A_call(name, args): return {"role": "assistant", "content": "",
    "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}
def T_res(name, obj): return {"role": "tool", "name": name, "content": json.dumps(obj)}
def A(text): return {"role": "assistant", "content": text}
def U(text): return {"role": "user", "content": text}
def fmt(n): return f"{n:,}" if isinstance(n, int) or (isinstance(n, float) and n.is_integer()) else f"{n:.2f}"

_DE_VOWEL = re.compile(r"\bde ([aeiouàèéíòóúAEIOUÀÈÉÍÒÓÚ])")
def L(lang, en, es, ca):
    s = {"en": en, "es": es, "ca": ca}[lang]
    if lang == "ca":                     # elisión mallorquina: "de " + vocal -> "d'"
        s = _DE_VOWEL.sub(r"d'\1", s)
    return s

# ------------------------------ escenarios ------------------------------
def sc_factual(rng, lang):
    kind = rng.choice(["pop", "capital", "weather", "stock"])
    if kind == "pop":
        c = rng.choice(list(POP)); p = POP[c]
        q = L(lang, f"What's the population of {c}?", f"¿Cuál es la población de {c}?", f"Quanta gent viu a {c}?")
        a = L(lang, f"The population of {c} is {fmt(p)}.", f"La población de {c} es de {fmt(p)}.", f"Sa població de {c} és de {fmt(p)}.")
        return [U(q), A_call("get_population", {"city": c}), T_res("get_population", {"population": p}), A(a)]
    if kind == "capital":
        co = rng.choice(list(COUNTRY)); cap = CAPITAL[co]; cn = COUNTRY[co]
        q = L(lang, f"What is the capital of {cn[0]}?", f"¿Cuál es la capital de {cn[1]}?", f"Quina és sa capital de {cn[2]}?")
        a = L(lang, f"The capital of {cn[0]} is {cap}.", f"La capital de {cn[1]} es {cap}.", f"Sa capital de {cn[2]} és {cap}.")
        return [U(q), A_call("get_capital", {"country": co}), T_res("get_capital", {"capital": cap}), A(a)]
    if kind == "weather":
        c = rng.choice(list(WEATHER)); t, cond = WEATHER[c]; cd = COND[cond]
        q = L(lang, f"What's the weather in {c}?", f"¿Qué tiempo hace en {c}?", f"Quin temps fa a {c}?")
        a = L(lang, f"It's {t}°C and {cd[0]} in {c} right now.", f"Ahora en {c} hace {t}°C y está {cd[1]}.", f"Ara a {c} fa {t}°C i està {cd[2]}.")
        return [U(q), A_call("get_weather", {"city": c}), T_res("get_weather", {"temp_c": t, "conditions": cond}), A(a)]
    tk = rng.choice(list(STOCK)); pr = STOCK[tk]
    q = L(lang, f"What's the current price of {tk}?", f"¿A cuánto cotiza {tk} ahora?", f"A quant va s'acció {tk} ara?")
    a = L(lang, f"{tk} is trading at ${pr:.2f}.", f"{tk} cotiza a {pr:.2f} $.", f"S'acció {tk} va a {pr:.2f} $.")
    return [U(q), A_call("get_stock_price", {"ticker": tk}), T_res("get_stock_price", {"price_usd": pr}), A(a)]

def sc_chain(rng, lang):
    kind = rng.choice(["sum", "avg", "diff", "dist"])
    if kind in ("sum", "avg", "diff"):
        a, b = rng.sample(list(POP), 2); pa, pb = POP[a], POP[b]
        head = [None, A_call("get_population", {"city": a}), T_res("get_population", {"population": pa}),
                A_call("get_population", {"city": b}), T_res("get_population", {"population": pb})]
        if kind == "sum":
            r = pa + pb
            head[0] = U(L(lang, f"What is the combined population of {a} and {b}?",
                          f"¿Cuál es la población combinada de {a} y {b}?", f"Quina és sa població conjunta de {a} i {b}?"))
            tail = [A_call("calculate", {"expression": f"{pa} + {pb}"}), T_res("calculate", {"result": r}),
                    A(L(lang, f"Together, {a} and {b} have {fmt(r)} people.",
                        f"Juntas, {a} y {b} suman {fmt(r)} habitantes.", f"Plegades, {a} i {b} sumen {fmt(r)} habitants."))]
        elif kind == "avg":
            r = int((pa + pb) / 2)
            head[0] = U(L(lang, f"What is the average population of {a} and {b}?",
                          f"¿Cuál es la población media de {a} y {b}?", f"Quina és sa població mitjana de {a} i {b}?"))
            tail = [A_call("calculate", {"expression": f"({pa} + {pb}) / 2"}), T_res("calculate", {"result": (pa+pb)/2}),
                    A(L(lang, f"The average population is {fmt(r)}.",
                        f"La población media es de {fmt(r)}.", f"Sa població mitjana és de {fmt(r)}."))]
        else:
            hi, lo = (a, b) if pa >= pb else (b, a); r = abs(pa - pb)
            head[0] = U(L(lang, f"How many more people live in {hi} than in {lo}?",
                          f"¿Cuánta gente más vive en {hi} que en {lo}?", f"Quanta gent més viu a {hi} que a {lo}?"))
            tail = [A_call("calculate", {"expression": f"{max(pa,pb)} - {min(pa,pb)}"}), T_res("calculate", {"result": r}),
                    A(L(lang, f"{hi} has {fmt(r)} more people than {lo}.",
                        f"{hi} tiene {fmt(r)} habitantes más que {lo}.", f"{hi} té {fmt(r)} habitants més que {lo}."))]
        return head + tail
    pairs = list(DIST); (x, y) = rng.choice(pairs)
    zs = [q for (p, q) in DIST if p == y] + [p for (p, q) in DIST if q == y and p != x]
    if not zs: return sc_factual(rng, lang)
    z = rng.choice(zs); d1 = DIST[(x, y)]; d2 = DIST.get((y, z)) or DIST.get((z, y)); r = d1 + d2
    q = L(lang, f"I travel from {x} to {y} and then to {z}. Total distance in km?",
          f"Viajo de {x} a {y} y luego a {z}. ¿Cuántos km en total?", f"Vaig de {x} a {y} i llavors a {z}. Quants km en total?")
    a = L(lang, f"The total distance is {d1} + {d2} = {r} km.",
          f"La distancia total es {d1} + {d2} = {r} km.", f"Sa distància total és {d1} + {d2} = {r} km.")
    return [U(q), A_call("get_distance", {"city_a": x, "city_b": y}), T_res("get_distance", {"km": d1}),
            A_call("get_distance", {"city_a": y, "city_b": z}), T_res("get_distance", {"km": d2}),
            A_call("calculate", {"expression": f"{d1} + {d2}"}), T_res("calculate", {"result": r}), A(a)]

def sc_format(rng, lang):
    a, b = rng.sample(list(POP), 2); pa, pb = POP[a], POP[b]; ratio = pa / pb; rounded = round(ratio)
    q = L(lang, f"How many times does {b}'s population fit into {a}'s? Round to the nearest whole number and answer with just the number.",
          f"¿Cuántas veces cabe la población de {b} en la de {a}? Redondea al entero más cercano y responde solo con el número.",
          f"Quantes vegades hi cap sa població de {b} dins sa de {a}? Arrodoneix a s'enter més pròxim i respon només amb es nombre.")
    return [U(q), A_call("get_population", {"city": a}), T_res("get_population", {"population": pa}),
            A_call("get_population", {"city": b}), T_res("get_population", {"population": pb}),
            A_call("calculate", {"expression": f"{pa} / {pb}"}), T_res("calculate", {"result": ratio}), A(f"{rounded}")]

def sc_currency(rng, lang):
    (fc, tc) = rng.choice(list(RATE)); amt = rng.choice([50, 100, 250, 1000]); conv = round(amt * RATE[(fc, tc)], 2)
    q = L(lang, f"Convert {amt} {fc} to {tc}, rounded to 2 decimals.",
          f"Convierte {amt} {fc} a {tc}, redondeado a 2 decimales.", f"Passa {amt} {fc} a {tc}, arrodonit a 2 decimals.")
    a = L(lang, f"{amt} {fc} is {conv:.2f} {tc}.", f"{amt} {fc} son {conv:.2f} {tc}.", f"{amt} {fc} són {conv:.2f} {tc}.")
    return [U(q), A_call("convert_currency", {"amount": amt, "from_cur": fc, "to_cur": tc}),
            T_res("convert_currency", {"amount": conv, "currency": tc}), A(a)]

def sc_recovery(rng, lang):
    a, b = rng.sample(list(POP), 2); pa, pb = POP[a], POP[b]; r = pa + pb
    err = {"error": "only literal NUMBERS are allowed, not variable names. Retry with the real numbers."}
    q = L(lang, f"What is the total population of {a} and {b}?",
          f"¿Cuál es la población total de {a} y {b}?", f"Quina és sa població total de {a} i {b}?")
    a_ = L(lang, f"The total population of {a} and {b} is {fmt(r)}.",
           f"La población total de {a} y {b} es de {fmt(r)}.", f"Sa població total de {a} i {b} és de {fmt(r)}.")
    return [U(q), A_call("get_population", {"city": a}), T_res("get_population", {"population": pa}),
            A_call("get_population", {"city": b}), T_res("get_population", {"population": pb}),
            A_call("calculate", {"expression": "pop_a + pop_b"}), T_res("calculate", err),
            A_call("calculate", {"expression": f"{pa} + {pb}"}), T_res("calculate", {"result": r}), A(a_)]

def sc_unknown(rng, lang):
    bad = rng.choice(["Atlantis", "Gotham", "Wakanda", "Narnia", "El Dorado"])
    q = L(lang, f"What is the population of {bad}?", f"¿Cuál es la población de {bad}?", f"Quina és sa població de {bad}?")
    a = L(lang, f"I couldn't find {bad} in the database — it isn't a real city, so I can't give a population.",
          f"No he encontrado {bad} en la base de datos: no es una ciudad real, así que no puedo dar una población.",
          f"No he trobat {bad} a sa base de dades: no és una ciutat real, així que no et puc dir sa població.")
    return [U(q), A_call("get_population", {"city": bad}), T_res("get_population", {"error": f"city '{bad}' not found"}), A(a)]

NOTOOL = {
    "en": [("Write a two-line haiku about autumn.", "Crisp leaves drift and fall,\nAutumn hush settles on all."),
           ("Give me a synonym for 'happy'.", "A good synonym for 'happy' is 'joyful'."),
           ("Translate 'good morning' to Spanish.", "'Good morning' in Spanish is 'buenos días'."),
           ("Suggest a name for a friendly robot.", "How about 'Pip'? Short, warm and easy to remember.")],
    "es": [("Escribe un haiku de dos versos sobre el otoño.", "Hojas que caen,\nel otoño se posa en todo."),
           ("Dame un sinónimo de 'feliz'.", "Un buen sinónimo de 'feliz' es 'dichoso'."),
           ("¿Cuál es el plural de 'cactus'?", "El plural de 'cactus' es 'cactus' (invariable) o 'cactos'."),
           ("Dame una frase motivadora breve.", "Empieza donde estás, con lo que tienes.")],
    "ca": [("Escriu un vers curt sobre sa mar.", "Sa mar bat sa roca,\ni torna a fer-se enrere."),
           ("Dona'm un sinònim de 'content'.", "Un bon sinònim de 'content' és 'alegre'."),
           ("Com se diu 'bon dia' en anglès?", "'Bon dia' en anglès és 'good morning'.")],
}
def sc_no_tool(rng, lang):
    q, a = rng.choice(NOTOOL[lang])
    return [U(q), A(a)]

SCEN = ([sc_factual] * 28 + [sc_chain] * 20 + [sc_format] * 9 + [sc_currency] * 7
        + [sc_recovery] * 15 + [sc_unknown] * 9 + [sc_no_tool] * 12)

def tools_for(traj, rng):
    """Solo las tools que la trayectoria usa + 1-2 distractores (system corto -> +rápido)."""
    used = set()
    for m in traj:
        for tc in m.get("tool_calls", []):
            used.add(tc["function"]["name"])
    defs = [t for t in TOOLS if t["function"]["name"] in used]
    others = [t for t in TOOLS if t["function"]["name"] not in used]
    k = 2 if not used else 1                      # las 'sin tool' llevan 2 para que igual decida no usar
    defs = defs + rng.sample(others, min(k, len(others)))
    rng.shuffle(defs)
    return defs

def to_train(traj, tools):
    return [{"messages": traj[:i + 1], "tools": tools} for i, m in enumerate(traj) if m["role"] == "assistant"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    trajs, seen, guard = [], set(), 0
    while len(trajs) < args.n and guard < args.n * 60:
        guard += 1
        lang = rng.choices(LANGS, weights=[55, 30, 15])[0]
        t = rng.choice(SCEN)(rng, lang)
        key = json.dumps(t, ensure_ascii=False)
        if key in seen: continue
        seen.add(key); trajs.append((lang, t))

    # tools por trayectoria (system corto) — calculado una vez
    enriched = [(lg, t, tools_for(t, rng)) for (lg, t) in trajs]
    mall = [(t, tl) for (lg, t, tl) in enriched if lg == "ca"]

    with open("agentic_trajectories.jsonl", "w", encoding="utf-8") as f:
        for _, t, tl in enriched:
            f.write(json.dumps({"messages": t, "tools": tl}, ensure_ascii=False) + "\n")
    with open("agentic_mallorqui_REVISAR.jsonl", "w", encoding="utf-8") as f:
        for t, tl in mall:
            f.write(json.dumps({"messages": t, "tools": tl}, ensure_ascii=False) + "\n")

    train = [ex for (_, t, tl) in enriched for ex in to_train(t, tl)]   # incluye CA corregido
    rng.shuffle(train)
    with open("agentic_train.jsonl", "w", encoding="utf-8") as f:
        for ex in train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    from collections import Counter
    langc = Counter(lg for lg, _ in trajs)
    print(f"[ok] {len(trajs)} trayectorias | idiomas: EN={langc['en']} ES={langc['es']} CA(mallorquí)={langc['ca']}")
    print(f"[ok] agentic_train.jsonl (EN+ES+CA corregido): {len(train)} ejemplos SFT")
    print(f"[ok] agentic_mallorqui_REVISAR.jsonl: {len(mall)} trayectorias mallorquí (para tu repaso final)")


if __name__ == "__main__":
    main()
