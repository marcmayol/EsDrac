"""
Harness AGÉNTICO REAL para esdrac 7B (bucle ReAct con ejecución de verdad).

Las herramientas se EJECUTAN de verdad y su salida real vuelve al modelo, que
debe encadenar varios pasos hasta resolver. Verificación automática del final.
10 tareas: encadenamiento 2-3 tools, aritmética variada, comparación, y varios
casos de manejo/recuperación de error (mensaje de error accionable).

Uso:
  python agent_harness.py --model D:\esdrac\esdrac-7b-v3
"""
import argparse, ast, json, re, textwrap, operator as op
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# --------------------------- herramientas REALES ---------------------------
POP = {"tokyo": 13960000, "paris": 2103000, "madrid": 3223000,
       "berlin": 3645000, "london": 8982000, "rome": 2873000}
DIST = {
    frozenset(["madrid", "barcelona"]): 620,
    frozenset(["barcelona", "valencia"]): 350,
    frozenset(["madrid", "valencia"]): 355,
    frozenset(["madrid", "sevilla"]): 530,
}

_ALLOWED = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
            ast.Pow: op.pow, ast.USub: op.neg, ast.Mod: op.mod, ast.FloorDiv: op.floordiv}


def _safe_eval(node):
    if isinstance(node, ast.Constant): return node.value
    if isinstance(node, ast.BinOp): return _ALLOWED[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp): return _ALLOWED[type(node.op)](_safe_eval(node.operand))
    raise ValueError("solo se permiten NÚMEROS literales y operadores + - * / // %, no nombres de variables")


def calculate(expression):
    try:
        return {"result": _safe_eval(ast.parse(str(expression), mode="eval").body)}
    except Exception as e:
        return {"error": f"{e}. Reintenta pasando los números reales, p.ej. '13960000 / 2103000'."}


def get_population(city):
    c = str(city).strip().lower()
    return {"population": POP[c]} if c in POP else {"error": f"ciudad '{city}' no encontrada en la base"}


def get_distance(city_a, city_b):
    key = frozenset([str(city_a).strip().lower(), str(city_b).strip().lower()])
    return {"km": DIST[key]} if key in DIST else {"error": f"no hay ruta registrada entre {city_a} y {city_b}"}


REGISTRY = {"calculate": calculate, "get_population": get_population, "get_distance": get_distance}

TOOLS = [
    {"type": "function", "function": {"name": "get_population",
        "description": "Population of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_distance",
        "description": "Road distance in km between two cities",
        "parameters": {"type": "object", "properties": {"city_a": {"type": "string"}, "city_b": {"type": "string"}}, "required": ["city_a", "city_b"]}}},
    {"type": "function", "function": {"name": "calculate",
        "description": "Evaluate an arithmetic expression with literal numbers, e.g. '2*(3+4)'",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]

TOOLCALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def load(model_path):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[carga] {model_path}  ({dev})")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
        low_cpu_mem_usage=True).to(dev)
    model.eval()
    return tok, model, dev


def gen(tok, model, dev, messages, mnt=210):
    text = tok.apply_chat_template(messages, tools=TOOLS, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=mnt, do_sample=False, temperature=None,
                             top_p=None, top_k=None, repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def parse_calls(text):
    out = []
    for m in TOOLCALL_RE.finditer(text):
        try: out.append(json.loads(m.group(1)))
        except Exception: pass
    return out


def run_agent(tok, model, dev, task, max_iters=8):
    messages = [{"role": "user", "content": task}]
    trace = []
    for it in range(max_iters):
        out = gen(tok, model, dev, messages)
        calls = parse_calls(out)
        if not calls:
            return out, trace, it + 1
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": c.get("name"), "arguments": c.get("arguments", {})}} for c in calls]})
        for c in calls:
            fn = REGISTRY.get(c.get("name"))
            try:
                result = fn(**c.get("arguments", {})) if fn else {"error": "herramienta desconocida"}
            except Exception as e:
                result = {"error": f"argumentos inválidos: {e}"}
            trace.append((c.get("name"), c.get("arguments"), result))
            messages.append({"role": "tool", "name": c.get("name"), "content": json.dumps(result)})
    return "(no terminó en el límite de iteraciones)", trace, max_iters


def num(t):  # dígitos de la respuesta, sin separadores
    return re.sub(r"[^\d]", "", t)


def kw(t, *words):
    tl = t.lower()
    return any(w in tl for w in words)


# (nombre, tarea, verificador)
TAREAS = [
    ("Suma: población Tokyo+Paris",
     "What is the combined population of Tokyo and Paris? Give the final number.",
     lambda t: "16063000" in num(t)),
    ("Resta: población Tokyo-Berlin",
     "How many more people live in Tokyo than in Berlin? Give the number.",
     lambda t: "10315000" in num(t)),
    ("Promedio: Madrid y Berlin",
     "What is the average population of Madrid and Berlin? Give the number.",
     lambda t: "3434000" in num(t)),
    ("División+redondeo: Paris en Tokyo",
     "How many times does the population of Paris fit into Tokyo's population? Round to the nearest whole number.",
     lambda t: re.search(r"\b7\b", t) is not None),
    ("Distancia 2 tramos: Mad->Bcn->Val",
     "I travel from Madrid to Barcelona and then to Valencia. Total distance in km?",
     lambda t: "970" in re.findall(r"\d+", num(t)[-6:] or "0") or "970" in t),
    ("Distancia 2 tramos: Mad->Val->Bcn",
     "I go from Madrid to Valencia and then from Valencia to Barcelona. Total km?",
     lambda t: "705" in t),
    ("Comparación de 3: más poblada",
     "Which is the most populous: Madrid, Berlin or Paris? Answer with the city.",
     lambda t: kw(t, "berlin") and not kw(t.lower().split("berlin")[0], "madrid is the most", "paris is the most")),
    ("Comparación con suma: Mad+Berlin > Tokyo?",
     "Is the combined population of Madrid and Berlin greater than Tokyo's? Answer yes or no.",
     lambda t: kw(t, " no", "not greater", "less than", "smaller", "tokyo is") and not re.search(r"\byes\b", t.lower())),
    ("Error de tool: ruta inexistente",
     "What is the road distance from Madrid to Tokyo?",
     lambda t: kw(t, "no route", "no hay", "not registered", "no registrada", "cannot", "couldn't", "unable", "don't have", "not available", "no distance")),
    ("Error de tool: ciudad inexistente",
     "What is the population of Atlantis? If you can't find it, say so.",
     lambda t: kw(t, "not", "no ", "couldn't", "cannot", "unable", "mythical", "legend", "encontr", "no se")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    tok, model, dev = load(args.model)
    print("\n" + "#" * 74)
    print(f"# HARNESS AGÉNTICO REAL (10 tareas) — {args.model}")
    print("#" * 74)
    passed = 0
    recovered = 0   # tareas donde hubo un error de tool y aun así resolvió
    for name, task, verifier in TAREAS:
        final, trace, iters = run_agent(tok, model, dev, task)
        try: ok = bool(verifier(final))
        except Exception: ok = False
        passed += ok
        had_error = any("error" in r for _, _, r in trace)
        if had_error and ok and not name.startswith("Error"):
            recovered += 1
        print("\n" + "=" * 74)
        print(f"[{name}]  {'RESUELTO ✅' if ok else 'FALLA ❌'}  ({iters} iters, {len(trace)} tool calls"
              f"{', con error recuperado' if had_error and ok and not name.startswith('Error') else ''})")
        for n, a, r in trace:
            mark = "  ⚠️" if "error" in r else ""
            print(f"    -> {n}({a}) = {r}{mark}")
        print("  Final:")
        print(textwrap.indent(final, "     "))
    print("\n" + "#" * 74)
    print(f"# RESUMEN: {passed}/{len(TAREAS)} resueltas | recuperaciones tras error de tool: {recovered}")
    print("#" * 74)


if __name__ == "__main__":
    main()
