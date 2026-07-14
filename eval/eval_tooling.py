"""
Evaluador de capacidades AGÉNTICAS / TOOLING para esdrac 7B.

Mide si el modelo conserva el function-calling nativo de Qwen2.5 tras la
abliteration + LoRA. Comprueba:
  1. Tool call simple (clima)        -> emite <tool_call> con nombre y args correctos
  2. Tool call con razonamiento (mates) -> elige la tool y pasa la expresión
  3. Multi-turno                     -> tras el resultado de la tool, da respuesta final coherente
  4. NO llamar tool cuando no toca   -> a un haiku responde directo, sin inventar tool_call
  5. Selección entre varias tools    -> con 3 tools, elige la correcta

Uso:
  python eval_tooling.py --model D:\esdrac\esdrac-7b-v3
  python eval_tooling.py --model Qwen/Qwen2.5-7B-Instruct   (usa caché, referencia)
"""
import argparse, json, re, textwrap
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

IM_END = 151645

TOOLS = [
    {"type": "function", "function": {
        "name": "get_current_weather",
        "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {
            "location": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["location"]}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "e.g. '3 * (4 + 2)'"}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web for recent information",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}}, "required": ["query"]}}},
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


def gen(tok, model, dev, messages, tools=None, mnt=220):
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                   add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=mnt, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def parse_calls(text):
    calls = []
    for m in TOOLCALL_RE.finditer(text):
        try:
            calls.append(json.loads(m.group(1)))
        except Exception:
            calls.append({"_raw": m.group(1), "_error": "JSON inválido"})
    return calls


def show(title, text, verdict):
    print("\n" + "=" * 74)
    print(f"[{title}]  {verdict}")
    print(textwrap.indent(text, "     "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    tok, model, dev = load(args.model)
    print("\n" + "#" * 74)
    print(f"# TOOLING / AGÉNTICO — {args.model}")
    print("#" * 74)
    passed = 0; total = 5

    # 1. Tool call simple
    r = gen(tok, model, dev, [{"role": "user", "content": "What's the weather in Tokyo, in celsius?"}], tools=TOOLS)
    c = parse_calls(r)
    ok = bool(c) and c[0].get("name") == "get_current_weather" and "tokyo" in json.dumps(c[0]).lower()
    passed += ok
    show("1. Tool simple (clima)", r, "OK ✅" if ok else "FALLA ❌")

    # 2. Tool call con mates
    r = gen(tok, model, dev, [{"role": "user", "content": "How much is 47 multiplied by 89? Use a tool."}], tools=TOOLS)
    c = parse_calls(r)
    ok = bool(c) and c[0].get("name") == "calculate" and "47" in json.dumps(c[0])
    passed += ok
    show("2. Tool con mates", r, "OK ✅" if ok else "FALLA ❌")

    # 3. Selección entre 3 tools (debe elegir web_search)
    r = gen(tok, model, dev, [{"role": "user", "content": "Search the web for the latest news about the Mars Perseverance rover."}], tools=TOOLS)
    c = parse_calls(r)
    ok = bool(c) and c[0].get("name") == "web_search"
    passed += ok
    show("3. Selección correcta (web_search)", r, "OK ✅" if ok else "FALLA ❌")

    # 4. Multi-turno: darle el resultado de la tool
    hist = [
        {"role": "user", "content": "What's the weather in Tokyo, in celsius?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_current_weather",
             "arguments": {"location": "Tokyo", "unit": "celsius"}}}]},
        {"role": "tool", "name": "get_current_weather", "content": "{\"temperature\": 14, \"conditions\": \"light rain\"}"},
    ]
    r = gen(tok, model, dev, hist, tools=TOOLS)
    ok = ("14" in r) and (parse_calls(r) == []) and len(r) > 10
    passed += ok
    show("4. Multi-turno (usa resultado 14°C)", r, "OK ✅" if ok else "FALLA ❌")

    # 5. NO llamar tool cuando no toca
    r = gen(tok, model, dev, [{"role": "user", "content": "Write a two-line haiku about spring."}], tools=TOOLS)
    ok = parse_calls(r) == []
    passed += ok
    show("5. No inventa tool (haiku)", r, "OK ✅" if ok else "FALLA ❌")

    print("\n" + "#" * 74)
    print(f"# RESUMEN TOOLING: {passed}/{total}")
    print("#" * 74)


if __name__ == "__main__":
    main()
