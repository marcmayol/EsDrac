# -*- coding: utf-8 -*-
"""Combina los datasets de mallorqui en uno solo, dedup, para publicar.
NO incluye agentic_mallorqui_REVISAR (formato agentico + pendiente de repaso nativo)."""
import json, pathlib
B = pathlib.Path(r"D:\esdrac")
FUENTES = ["ft_mallorqui_frases.jsonl", "ft_mallorqui_frases2.jsonl",
           "ft_mallorqui_gen.jsonl", "ft_mallorqui_sintetic.jsonl"]

seen, out_rows, dups = set(), [], 0
for f in FUENTES:
    n = 0
    for line in (B/f).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = json.dumps(row["messages"], ensure_ascii=False)
        if key in seen:
            dups += 1
            continue
        seen.add(key); out_rows.append(row); n += 1
    print(f"  {f}: +{n}")

out = B / "esdrac_mallorqui.jsonl"
with out.open("w", encoding="utf-8") as fo:
    for r in out_rows:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[ok] {len(out_rows)} ejemplos unicos ({dups} duplicados eliminados) -> {out}")
# muestra un par de ejemplos legibles
for r in out_rows[:3]:
    print("   Q:", r["messages"][0]["content"], "| A:", r["messages"][1]["content"])
