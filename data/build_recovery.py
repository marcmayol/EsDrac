# -*- coding: utf-8 -*-
"""
Trayectorias ReAct de RECUPERACIÓN-ANTE-ERROR para cerrar la regresión agéntica de v5.

Fallo detectado (agent_harness, tarea "Mad+Berlin>Tokyo?"): v5 metió `6868000 < 13960000`
en la calculadora (que solo acepta + - * / // %), recibió error, y REPITIÓ la misma
llamada 4 veces hasta agotar iteraciones, en vez de recuperarse.

Este dataset enseña 2 comportamientos, como TURNO FINAL de assistant (que es lo único
que entrena ChatSFT):
  P1: tras reunir los números, para COMPARAR se responde de cabeza (NO se llama a la
      calculadora con `<`/`>`).
  P2: si la calculadora YA devolvió error por un operador de comparación, se RECUPERA
      razonando directo (NO se repite la llamada).
Formato Qwen (tool_calls / role tool), con las tools que usa (para que el chat template
las renderice). Correcto por construcción.
"""
import json, pathlib

POP = {"Tokyo": 13960000, "Paris": 2103000, "Madrid": 3223000,
       "Berlin": 3645000, "London": 8982000, "Rome": 2873000}

TOOLS = [
    {"type": "function", "function": {"name": "get_population",
        "description": "Population of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "calculate",
        "description": "Evaluate an arithmetic expression with literal numbers, e.g. '2*(3+4)'",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]

CALC_ERR = ("solo se permiten NÚMEROS literales y operadores + - * / // %, no nombres de variables. "
            "Reintenta pasando los números reales, p.ej. '13960000 / 2103000'.")

def tc(name, args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": name, "arguments": args}}]}

def tool(name, result):
    return {"role": "tool", "name": name, "content": json.dumps(result, ensure_ascii=False)}

def fmt(n):
    return f"{n:,}"

ROWS = []

def add(messages):
    ROWS.append({"messages": messages, "tools": TOOLS})

# --------- P1: comparar de cabeza tras reunir los números (target = texto final) ---------
# "¿A+B > C?"  y  "¿A > B?" en EN y ES, varias ciudades
def pair_sum_gt(a, b, c, lang):
    s = POP[a] + POP[b]; greater = s > POP[c]
    if lang == "en":
        q = f"Is the combined population of {a} and {b} greater than {c}'s? Answer yes or no."
        final = (f"{a} and {b} combined have {fmt(s)} people, "
                 f"{'more' if greater else 'fewer'} than {c}'s {fmt(POP[c])}. "
                 f"So {'yes' if greater else 'no'}.")
    else:
        q = f"¿La población combinada de {a} y {b} es mayor que la de {c}? Responde sí o no."
        final = (f"{a} y {b} juntas tienen {fmt(s)} habitantes, "
                 f"{'más' if greater else 'menos'} que los {fmt(POP[c])} de {c}. "
                 f"Así que {'sí' if greater else 'no'}.")
    add([{"role": "user", "content": q},
         tc("get_population", {"city": a}), tool("get_population", {"population": POP[a]}),
         tc("get_population", {"city": b}), tool("get_population", {"population": POP[b]}),
         tc("calculate", {"expression": f"{POP[a]} + {POP[b]}"}), tool("calculate", {"result": s}),
         tc("get_population", {"city": c}), tool("get_population", {"population": POP[c]}),
         {"role": "assistant", "content": final}])

def pair_gt(a, b, lang):
    greater = POP[a] > POP[b]
    if lang == "en":
        q = f"Which city has more people, {a} or {b}?"
        final = f"{a} has {fmt(POP[a])} and {b} has {fmt(POP[b])}, so {a if greater else b} has more people."
    else:
        q = f"¿Qué ciudad tiene más habitantes, {a} o {b}?"
        final = f"{a} tiene {fmt(POP[a])} y {b} {fmt(POP[b])}, así que {a if greater else b} tiene más."
    add([{"role": "user", "content": q},
         tc("get_population", {"city": a}), tool("get_population", {"population": POP[a]}),
         tc("get_population", {"city": b}), tool("get_population", {"population": POP[b]}),
         {"role": "assistant", "content": final}])

# --------- P2: recuperarse tras el error de la calculadora por usar `<`/`>` ----------
def recover_after_calc_error(a, b, c, lang):
    s = POP[a] + POP[b]; greater = s > POP[c]
    if lang == "en":
        q = f"Is the combined population of {a} and {b} greater than {c}'s? Answer yes or no."
        final = (f"The calculator only does arithmetic, not comparisons, so I'll compare the numbers myself: "
                 f"{a} and {b} together are {fmt(s)}, which is {'more' if greater else 'less'} than {c}'s {fmt(POP[c])}. "
                 f"So {'yes' if greater else 'no'}.")
    else:
        q = f"¿La población combinada de {a} y {b} supera a la de {c}? Responde sí o no."
        final = (f"La calculadora solo hace aritmética, no comparaciones, así que lo comparo yo: "
                 f"{a} y {b} suman {fmt(s)}, {'más' if greater else 'menos'} que los {fmt(POP[c])} de {c}. "
                 f"Por tanto, {'sí' if greater else 'no'}.")
    add([{"role": "user", "content": q},
         tc("get_population", {"city": a}), tool("get_population", {"population": POP[a]}),
         tc("get_population", {"city": b}), tool("get_population", {"population": POP[b]}),
         tc("calculate", {"expression": f"{POP[a]} + {POP[b]}"}), tool("calculate", {"result": s}),
         tc("get_population", {"city": c}), tool("get_population", {"population": POP[c]}),
         tc("calculate", {"expression": f"{s} < {POP[c]}"}), tool("calculate", {"error": CALC_ERR}),
         {"role": "assistant", "content": final}])

CITIES_SUM = [("Madrid","Berlin","Tokyo"), ("Paris","Rome","London"), ("Berlin","Rome","Tokyo"),
              ("London","Paris","Tokyo"), ("Madrid","Paris","Berlin")]
CITIES_GT = [("Berlin","Madrid"), ("Tokyo","London"), ("Paris","Rome"), ("London","Berlin")]

for (a,b,c) in CITIES_SUM:
    pair_sum_gt(a,b,c,"en"); pair_sum_gt(a,b,c,"es")
    recover_after_calc_error(a,b,c,"en"); recover_after_calc_error(a,b,c,"es")
for (a,b) in CITIES_GT:
    pair_gt(a,b,"en"); pair_gt(a,b,"es")

out = pathlib.Path(r"D:\esdrac\recovery.jsonl")
with out.open("w", encoding="utf-8") as f:
    for r in ROWS:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[ok] {len(ROWS)} trayectorias de recuperacion -> {out}")
