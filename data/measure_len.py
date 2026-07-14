import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(r"D:\esdrac\esdrac-7b-v3")
rows = [json.loads(l) for l in open("agentic_train.jsonl", encoding="utf-8") if l.strip()]
lens = []
for r in rows:
    text = tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False, add_generation_prompt=False)
    lens.append(len(tok(text, add_special_tokens=False)["input_ids"]))
lens.sort()
n = len(lens)
print(f"ejemplos: {n}")
print(f"min={lens[0]}  mediana={lens[n//2]}  p90={lens[int(n*0.9)]}  p99={lens[int(n*0.99)]}  max={lens[-1]}")
for thr in (512, 768, 1024, 1280):
    over = sum(1 for l in lens if l > thr)
    print(f"  > {thr} tokens: {over} ({100*over/n:.1f}%)")
