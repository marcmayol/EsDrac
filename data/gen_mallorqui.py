"""
Genera un dataset grande de mallorquín moderno a partir de listas curadas.
REVISAR LAS LISTAS (el usuario nativo): corregir una entrada arregla todos los
ejemplos derivados. Los ítems con '# ?' son los que menos seguro tengo.
"""
import json, random, pathlib
random.seed(7)
OUT = pathlib.Path(r"D:\esdrac\ft_mallorqui_gen.jsonl")
ejemplos = []

def add(user, assistant):
    ejemplos.append({"messages": [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]})

# ---------------------------------------------------------------------------
# 1) VOCABULARIO castellano -> mallorquí
# ---------------------------------------------------------------------------
VOCAB = {
    "gato": "moix", "perro": "ca", "niño": "nin", "niña": "nina",
    "chico": "al·lot", "chica": "al·lota", "calle": "carrer", "casa": "casa",
    "agua": "aigua", "pan": "pa", "trabajo": "feina", "dinero": "doblers",
    "escoba": "granera", "abuelo": "padrí", "abuela": "padrina",
    "coche": "cotxe", "llave": "clau", "fuego": "foc", "mar": "mar",
    "tarde": "horabaixa", "mañana": "dematí", "guapo": "garrit", "guapa": "garrida",
    "pequeño": "petit", "grande": "gros", "cansado": "cansat", "cansada": "cansada",
    "ahora": "ara", "aquí": "aquí", "allí": "allà", "sí": "sí", "no": "no",
    "gracias": "gràcies", "adiós": "adéu",
}
for es, ma in VOCAB.items():
    add(f"Com es diu '{es}' en mallorquí?", f"En mallorquí, '{es}' es diu '{ma}'.")
    add(f"Tradueix al mallorquí la paraula '{es}'.", ma)

# ---------------------------------------------------------------------------
# 2) VERBOS: 1a persona del singular del present (mallorquí: acaba en -Ø)
# ---------------------------------------------------------------------------
VERBS = {  # infinitiu castellà : (infinitiu mallorquí, forma 'jo')
    "tener": ("tenir", "tenc"), "ser": ("ser", "som"), "hacer": ("fer", "faç"),  # ?
    "ir": ("anar", "vaig"), "poder": ("poder", "puc"), "querer": ("voler", "vull"),
    "decir": ("dir", "dic"), "ver": ("veure", "veig"), "venir": ("venir", "venc"),
    "comer": ("menjar", "menj"), "cantar": ("cantar", "cant"), "estar": ("estar", "estic"),
}
for es, (inf_ma, jo) in VERBS.items():
    add(f"Digues la primera persona ('yo') del present de '{es}' en mallorquí.",
        f"Jo {jo}.")
add("Explica com és la primera persona del present en mallorquí.",
    "En mallorquí, sa primera persona del singular del present sol acabar en consonant, "
    "sense vocal: 'jo cant', 'jo menj', 'jo tenc', 'jo som', 'jo faç'. És una de ses "
    "marques més característiques enfront des català estàndard ('jo canto, jo tinc').")

# ---------------------------------------------------------------------------
# 3) ARTICLE SALAT (el/la/los/las -> es/sa/es(ets)/ses ; davant vocal s')
# ---------------------------------------------------------------------------
SALAT = {
    "el gato": "es moix", "la casa": "sa casa", "los niños": "es nins",
    "las niñas": "ses nines", "el agua": "s'aigua", "el hombre": "s'homo",
    "la calle": "es carrer",  # ? 'carrer' és masculí -> 'es carrer'
    "el perro": "es ca", "la niña": "sa nina", "los hombres": "ets homos",
}
for cast, sal in SALAT.items():
    add(f"Posa '{cast}' amb s'article salat mallorquí.", sal)
add("Explica'm s'article salat.",
    "S'article salat és sa manera mallorquina de fer s'article definit: en lloc de "
    "'el, la, els, les' deim 'es, sa, es (o ets davant vocal/plural), ses'. Davant "
    "vocal se fa servir s': 's'al·lot', 's'aigua'. Exemples: 'es moix', 'sa casa', "
    "'ses al·lotes'.")

# ---------------------------------------------------------------------------
# 4) PRONOMS mallorquins
# ---------------------------------------------------------------------------
add("Com es diu 'nosotros' en mallorquí?", "'Noltros'.")
add("Com es diu 'vosotros' en mallorquí?", "'Voltros'.")
add("Com es diu 'nos' (a nosaltres) en mallorquí?", "'Mos'. Per exemple: 'Mos ne anam'.")
add("Com es diu 'os' (a vosaltres) en mallorquí?", "'Vos'. Per exemple: 'Vos esper defora'.")

# ---------------------------------------------------------------------------
# 5) FRASES fetes / traducció (escrites a mà)
# ---------------------------------------------------------------------------
FRASES = [
    ("Tengo un perro y un gato.", "Tenc un ca i un moix."),
    ("Nosotros vamos a la playa.", "Noltros anam a sa platja."),
    ("Esta mañana hace mucho calor.", "Aquest dematí fa molta calor."),
    ("El niño juega en la calle.", "Es nin juga p'es carrer."),
    ("La chica es muy guapa.", "S'al·lota és molt garrida."),
    ("Voy a trabajar todo el día.", "Vaig a fer feina tot es dia."),
    ("¿Qué haces esta tarde?", "Què fas aquest horabaixa?"),
    ("No tengo dinero.", "No tenc doblers."),
    ("Dame la llave de casa.", "Dóna'm sa clau de casa."),
    ("El gato duerme debajo de la mesa.", "Es moix dorm davall sa taula."),
    ("Vamos a comer una ensaïmada.", "Anam a menjar una ensaïmada."),
    ("Hoy no quiero hacer nada.", "Avui no vull fer res."),
    ("Mi abuela vive en Artà.", "Sa meva padrina viu a Artà."),
    ("¿Puedes ayudarme?", "Me pots ajudar?"),
    ("Estoy muy cansado.", "Estic ben cansat."),
]
for es, ma in FRASES:
    add(f"Tradueix al mallorquí: '{es}'", ma)

# ---------------------------------------------------------------------------
# 6) SALUTACIONS i diàlegs
# ---------------------------------------------------------------------------
DIALEG = [
    ("Saluda'm en mallorquí pel matí.", "Bon dia! Com anam? Que tenguis un bon dia!"),
    ("Saluda de manera informal a un amic.", "Bones! Idò, què me contes?"),
    ("Acomiada't en mallorquí.", "Adéu! Fins després!"),
    ("Demana una ensaïmada a un forn.", "Bon dia! Que me'n posau una ensaïmada, per favor? Gràcies!"),
    ("Pregunta a algú com està, en mallorquí.", "Ei! Com anam? Tot bé?"),
    ("Digues que tens gana en mallorquí.", "Tenc talent. Anam a menjar qualque cosa?"),  # ? 'talent'=gana a Mallorca
    ("Digues que fa fred en mallorquí.", "Fa un fred que pela avui!"),
    ("Convida un amic a berenar.", "Idò, véns a berenar a ca meva?"),
]
for u, a in DIALEG:
    add(u, a)

# ---------------------------------------------------------------------------
# 7) QUÈ VOL DIR (paraules mallorquines)
# ---------------------------------------------------------------------------
QVD = {
    "idò": "vol dir 'doncs' o 'pues'; se fa servir per començar o rematar una frase.",
    "al·lot": "vol dir 'noi' o 'chico'; una al·lota és una noia.",
    "moix": "és un gat.",
    "ca": "és un gos; en plural, 'cans'.",
    "doblers": "són es diners.",
    "horabaixa": "és sa part des dia després de migdia, sa tarda.",
    "granera": "és una escombra, per agranar.",
    "al·lotea": "és un grup d'al·lots, sa canalla.",  # ?
    "garrit": "vol dir 'guapo', 'ben plantat'.",
    "talent": "a Mallorca, 'tenir talent' vol dir tenir gana.",  # ?
}
for w, d in QVD.items():
    add(f"Què vol dir '{w}' en mallorquí?", f"'{w.capitalize()}' {d}")

# ---------------------------------------------------------------------------
# escriure
# ---------------------------------------------------------------------------
random.shuffle(ejemplos)
with OUT.open("w", encoding="utf-8") as fo:
    for e in ejemplos:
        fo.write(json.dumps(e, ensure_ascii=False) + "\n")
print(f"Generados {len(ejemplos)} ejemplos -> {OUT.name}")
