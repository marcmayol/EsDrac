"""Combina dataset base + agéntico multi-idioma para el 7b-v4, FILTRANDO a
ejemplos <=512 tokens para replicar las condiciones estables de v3 (75s/step)."""
import json, random
from transformers import AutoTokenizer

MAXTOK = 512
rng = random.Random(7)
raw = []
for path, tag in [("train.jsonl", "base"), ("agentic_train.jsonl", "agentic")]:
    n = 0
    for line in open(path, encoding="utf-8"):
        if line.strip():
            raw.append(json.loads(line)); n += 1
    print(f"  {tag:8s}: {n} de {path}")

tok = AutoTokenizer.from_pretrained(r"D:\esdrac\esdrac-7b-abliterated")
kept, dropped = [], 0
for r in raw:
    tools = r.get("tools")
    full = tok.apply_chat_template(r["messages"], tools=tools, tokenize=False, add_generation_prompt=False)
    if len(tok(full, add_special_tokens=False)["input_ids"]) <= MAXTOK:
        kept.append(r)
    else:
        dropped += 1
rng.shuffle(kept)
with open("train_v4.jsonl", "w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[ok] train_v4.jsonl: {len(kept)} ejemplos (<= {MAXTOK} tok)  |  descartados por largos: {dropped}")
