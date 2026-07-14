import json
seen_u, seen_a = set(), set()
us, as_ = [], []
for line in open("agentic_mallorqui_REVISAR.jsonl", encoding="utf-8"):
    for m in json.loads(line)["messages"]:
        if m["role"] == "user" and m["content"] not in seen_u:
            seen_u.add(m["content"]); us.append(m["content"])
        if m["role"] == "assistant" and m.get("content") and m["content"] not in seen_a:
            seen_a.add(m["content"]); as_.append(m["content"])
print("### PREGUNTAS DEL USUARIO (mallorquí) ###")
for i, u in enumerate(us, 1): print(f"{i:2d}. {u}")
print("\n### RESPUESTAS FINALES DEL MODELO (mallorquí) ###")
for i, a in enumerate(as_, 1): print(f"{i:2d}. {a}")
