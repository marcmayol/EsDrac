"""Prueba de normalización ortográfica (pre-Fabra -> moderno) sobre una rondaia."""
import re, pathlib

SRC = pathlib.Path(r"D:\esdrac\corpus_mallorqui\En_Juanet_de_sa_jerra.txt")


def modernize(t):
    # á no existe en catalán moderno -> à (siempre correcto)
    t = t.replace("á", "à").replace("Á", "À")
    # y -> i : conjunción y diptongs (deyen->deien, reys->reis)
    t = re.sub(r"\bY\b", "I", t)
    t = re.sub(r"\by\b", "i", t)
    t = re.sub(r"([aeiouAEIOUàèéíòóú])y", r"\1i", t)
    # ab -> amb (preposición)
    t = re.sub(r"\bab\b", "amb", t)
    t = re.sub(r"\bAb\b", "Amb", t)
    # ch final -> c (poch->poc, blanch->blanc, rich->ric)
    t = re.sub(r"ch\b", "c", t)
    return t


orig = SRC.read_text(encoding="utf-8")
mod = modernize(orig)

# mostrar antes/después de los primeros ~900 caracteres
print("=== ANTES (1896) ===")
print(orig[:900])
print("\n=== DESPUÉS (modernizado) ===")
print(mod[:900])

# listar los cambios concretos (palabras que difieren)
print("\n=== CAMBIOS DETECTADOS (muestra) ===")
ow, mw = orig.split(), mod.split()
vistos = set()
for a, b in zip(ow, mw):
    if a != b and (a, b) not in vistos:
        vistos.add((a, b))
        print(f"  {a!r} -> {b!r}")
    if len(vistos) >= 30:
        break
