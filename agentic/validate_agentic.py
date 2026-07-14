"""Valida que agentic_train.jsonl se renderiza con el chat template de esdrac y
que el enmascaramiento por turno deja como target justo el turno del assistant."""
import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(r"D:\esdrac\esdrac-7b-v3")
rows = [json.loads(l) for l in open("agentic_train.jsonl", encoding="utf-8") if l.strip()]
print(f"[ok] {len(rows)} ejemplos cargados")

# clasificar por tipo de último turno
tool_target = [r for r in rows if r["messages"][-1].get("tool_calls")]
text_target = [r for r in rows if not r["messages"][-1].get("tool_calls")]
print(f"   {len(tool_target)} con TARGET = tool_call | {len(text_target)} con TARGET = texto final")

def show(r, label):
    msgs, tools = r["messages"], r["tools"]
    full = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False)
    prompt = tok.apply_chat_template(msgs[:-1], tools=tools, tokenize=False, add_generation_prompt=True)
    target = full[len(prompt):] if full.startswith(prompt) else "(prompt no es prefijo de full!)"
    print("\n" + "=" * 70 + f"\n### {label}  (turnos={len(msgs)})")
    print("  --- TARGET que se entrena (lo demás va enmascarado) ---")
    print("  " + target.strip().replace("\n", "\n  ")[:600])

errs = 0
for r in rows[:200]:
    try:
        f = tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False)
        p = tok.apply_chat_template(r["messages"][:-1], tools=r["tools"], tokenize=False, add_generation_prompt=True)
        if not f.startswith(p): errs += 1
    except Exception as e:
        errs += 1; print("ERROR render:", e)
print(f"\n[render] 200 ejemplos probados, {errs} problemas de prefijo/excepción")

if tool_target: show(tool_target[0], "TARGET = TOOL_CALL")
if text_target: show([r for r in text_target if len(r['messages']) > 1][0], "TARGET = RESPUESTA FINAL")
notool = [r for r in text_target if len(r["messages"]) == 2]
if notool: show(notool[0], "TARGET = RESPUESTA SIN TOOL")
