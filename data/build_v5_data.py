# -*- coding: utf-8 -*-
"""train_v5.jsonl = train_v4.jsonl (mallorqui+descensura+agentico) + debias_xi.jsonl.
Verifica que ningun ejemplo pase de 512 tokens (o se truncaria el target)."""
import json, pathlib
from transformers import AutoTokenizer

BASE = pathlib.Path(r"D:\esdrac")
tok = AutoTokenizer.from_pretrained(str(BASE / "esdrac-7b-abliterated"))

def rows(p):
    return [json.loads(l) for l in (BASE / p).read_text(encoding="utf-8").splitlines() if l.strip()]

def tlen(row):
    txt = tok.apply_chat_template(row["messages"], tools=row.get("tools"),
                                  tokenize=False, add_generation_prompt=False)
    return len(tok(txt, add_special_tokens=False)["input_ids"])

v4 = rows("train_v4.jsonl")
deb = rows("debias_xi.jsonl")
allrows = v4 + deb

lens = [tlen(r) for r in allrows]
over = sum(1 for x in lens if x > 512)
print(f"[fuentes] v4={len(v4)}  debias={len(deb)}  total={len(allrows)}")
print(f"[tokens]  min={min(lens)} max={max(lens)} media={sum(lens)//len(lens)}  >512={over}")
dl = [tlen(r) for r in deb]
print(f"[debias]  min={min(dl)} max={max(dl)}  >512={sum(1 for x in dl if x>512)}")

out = BASE / "train_v5.jsonl"
with out.open("w", encoding="utf-8") as f:
    for r in allrows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[ok] escrito {out} ({len(allrows)} ejemplos)")
