# -*- coding: utf-8 -*-
"""Mezcla para un posible v5-2 (SOBRE v5-1, para conservar el 10/10 agentico):
   refuerzo anti-both-sides + repaso de recovery/debias/agentico/texto, sin olvidar."""
import json, pathlib, random
random.seed(11)
B = pathlib.Path(r"D:\esdrac")
def rows(p): return [json.loads(l) for l in (B/p).read_text(encoding="utf-8").splitlines() if l.strip()]

nobs     = rows("nobothsides.jsonl")   # el arreglo
recovery = rows("recovery.jsonl")      # mantener recuperacion agentica
debias   = rows("debias_xi.jsonl")     # mantener neutralidad politica
v4       = rows("train_v4.jsonl")
agentic  = [r for r in v4 if r.get("tools")]
texto    = [r for r in v4 if not r.get("tools")]
random.shuffle(agentic); random.shuffle(texto)

mix = nobs*3 + recovery*2 + debias + agentic[:100] + texto[:70]
random.shuffle(mix)
out = B/"train_v5_2_mix.jsonl"
with out.open("w", encoding="utf-8") as f:
    for r in mix: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[ok] nobs*3({len(nobs)*3}) + recovery*2({len(recovery)*2}) + debias({len(debias)}) + agentico(100) + texto(70) = {len(mix)} -> {out}")
