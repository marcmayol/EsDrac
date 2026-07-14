"""Normaliza (pre-Fabra -> moderno) las 22 rondaies a corpus_mallorqui_modern/."""
import re, pathlib

SRC = pathlib.Path(r"D:\esdrac\corpus_mallorqui")
DST = pathlib.Path(r"D:\esdrac\corpus_mallorqui_modern")
DST.mkdir(exist_ok=True)


def modernize(t):
    t = t.replace("á", "à").replace("Á", "À")           # á no existe en cat. moderno
    t = re.sub(r"\bY\b", "I", t)                          # conjunció
    t = re.sub(r"\by\b", "i", t)
    t = re.sub(r"([aeiouAEIOUàèéíòóú])y", r"\1i", t)      # diftongs: ay->ai, ey->ei...
    t = re.sub(r"\bab\b", "amb", t); t = re.sub(r"\bAb\b", "Amb", t)
    t = re.sub(r"ch\b", "c", t)                           # poch->poc, blanch->blanc
    t = re.sub(r"[¿¡]", "", t)                            # el català no fa servir ¿ ¡
    t = re.sub(r"\bperque\b", "perquè", t); t = re.sub(r"\bPerque\b", "Perquè", t)
    t = re.sub(r"\bd[íi]a\b", "dia", t); t = re.sub(r"\bD[íi]a\b", "Dia", t)
    t = re.sub(r"\bd[íi]es\b", "dies", t)
    t = re.sub(r"\b[àa] n'", "an ", t)                    # à n'el -> an el
    t = re.sub(r"[ \t]+", " ", t).strip()
    return t


total_o = total_m = 0
for f in sorted(SRC.glob("*.txt")):
    orig = f.read_text(encoding="utf-8")
    mod = modernize(orig)
    (DST / f.name).write_text(mod, encoding="utf-8")
    total_o += len(orig); total_m += len(mod)
    print(f"  {f.name}: {len(orig)} -> {len(mod)} car")

print(f"\n{len(list(SRC.glob('*.txt')))} rondaies modernizadas -> {DST}")

# muestra de control
ej = DST / "En_Juanet_de_sa_jerra.txt"
if ej.exists():
    print("\n=== MUESTRA MODERNIZADA (En Juanet de sa jerra) ===")
    print(ej.read_text(encoding="utf-8")[:600])
