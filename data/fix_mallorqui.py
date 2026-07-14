"""Aplica las correcciones del usuario nativo a los datasets de mallorquí."""
import pathlib

FILES = ["ft_mallorqui_frases.jsonl", "ft_mallorqui_gen.jsonl", "ft_mallorqui_sintetic.jsonl"]
BASE = pathlib.Path(r"D:\esdrac")

REEMPLAZOS = [
    ("jo me'n vaig a fer sa compra", "jo vaig a compra"),
    ("Que me'n posau", "Me poses"),
    ("me'n posau", "me poses"),
    ("an es ", "n'es "),
]

for nom in FILES:
    p = BASE / nom
    if not p.exists():
        print(f"  (no existe) {nom}")
        continue
    txt = p.read_text(encoding="utf-8")
    n_cambios = 0
    for a, b in REEMPLAZOS:
        c = txt.count(a)
        if c:
            txt = txt.replace(a, b)
            n_cambios += c
    p.write_text(txt, encoding="utf-8")
    print(f"  {nom}: {n_cambios} reemplazos")
print("Hecho.")
