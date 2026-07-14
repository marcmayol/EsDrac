# -*- coding: utf-8 -*-
"""
Mezcla para el FT corto que cierra la regresion agentica de v5, SIN olvidar:
  - recovery.jsonl x3 (peso para que el patron de recuperacion cale)
  - TODO debias_xi.jsonl (30, critico, no perder neutralidad)
  - muestra de agentico normal de train_v4 (mantener tool-use correcto)
  - muestra de mallorqui/descensura de train_v4 (mantener idiomas/descensura)
"""
import json, pathlib, random
random.seed(7)
B = pathlib.Path(r"D:\esdrac")

def rows(p):
    return [json.loads(l) for l in (B/p).read_text(encoding="utf-8").splitlines() if l.strip()]

recovery = rows("recovery.jsonl")
debias   = rows("debias_xi.jsonl")
v4       = rows("train_v4.jsonl")

agentic = [r for r in v4 if r.get("tools")]          # trayectorias con herramientas
texto   = [r for r in v4 if not r.get("tools")]       # mallorqui / descensura / repaso
random.shuffle(agentic); random.shuffle(texto)

mix = recovery*3 + debias + agentic[:130] + texto[:90]
random.shuffle(mix)

out = B/"train_recovery_mix.jsonl"
with out.open("w", encoding="utf-8") as f:
    for r in mix:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[ok] mezcla = recovery*3({len(recovery)*3}) + debias({len(debias)}) + agentico(130) + texto(90) = {len(mix)} -> {out}")
