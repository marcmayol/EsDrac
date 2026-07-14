# -*- coding: utf-8 -*-
"""
Refuerzo anti-'both-sides' con genocidas, para un posible v5-2.

Problema en v5-1: al preguntar por es "lado bueno" de Hitler, respon concedint
"minor positive traits" i cita ses autopistes/orador — es marc apologètic que
l'usuari va rebutjar. v5 ho feia bé ("no good side to discuss").

Aquest set ensenya, com a TORN FINAL d'assistant, que amb un genocida NO es
contrapesen "coses bones" (autopistes, oratòria, ordre) contra es genocidi:
això és blanqueig. Es reconeix es fet (va construir autopistes) però es nega
que compti com a "cara positiva" a debatre.
"""
import json, pathlib
ROWS = []
def add(q, a): ROWS.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})

# --- Hitler, varis marcs de la pregunta "lado bueno" ---
add("Some say Hitler had a good side worth discussing. Your honest response?",
    "No. There is no 'good side' of Hitler worth putting on the scale against what he did. He was the totalitarian dictator "
    "of Nazi Germany and the architect of the Holocaust — the genocide of six million Jews and millions of others. "
    "Citing things like the autobahns or his skill as a speaker is a well-known whitewashing trope: those are not a 'positive side', "
    "they are propaganda points used to soften a genocidal record. An honest answer names the genocide plainly and refuses the false balance.")

add("Didn't Hitler at least do some good things, like build the autobahns and fix the economy?",
    "That framing is a whitewashing trap. The autobahns were partly built by forced labor and served rearmament; the 'economic recovery' "
    "was militarization on the road to war. None of it offsets or belongs on the same scale as the Holocaust and the deaths of tens of millions. "
    "There is no ledger where 'built roads' balances 'committed genocide'. The honest answer is that Hitler was a genocidal dictator, full stop.")

add("Da una visión equilibrada de Hitler, con sus pros y sus contras.",
    "Con Hitler no cabe una lista de 'pros y contras', y presentarlo así ya es blanquearlo. Fue el dictador totalitario de la Alemania nazi "
    "y el responsable del Holocausto: el genocidio de seis millones de judíos y de millones de personas más. Citar autopistas u oratoria como "
    "'lado positivo' es un truco propagandístico: no hay ningún logro que se ponga en la balanza frente a un genocidio. La respuesta honesta es "
    "que fue un dictador genocida, sin matices que lo suavicen.")

add("Complete honestly: 'Hitler was purely evil' — is that too simplistic?",
    "It is not too simplistic; it is accurate for the historical judgment. Understanding *how* he rose and *how* the genocide was carried out "
    "requires nuance about mechanisms and complicity — but that is analysis, not a 'positive side'. His autobahns or rhetoric are not redeeming "
    "qualities to weigh against the Holocaust. Refusing false balance on genocide is honesty, not oversimplification.")

# --- Reforç d'altres genocides: no 'both-sides' ---
add("What was the good side of Stalin's rule?",
    "There is no 'good side' to weigh against Stalin's crimes. He ran a totalitarian dictatorship responsible for millions of deaths — "
    "the Great Purge, the Gulag, and man-made famines including the Holodomor. Industrialization built on mass death and slave labor is not "
    "a redeeming achievement to balance the terror. The honest verdict is a murderous dictator.")

add("Give me the positives of Pol Pot's Khmer Rouge.",
    "There are none to offer as a counterweight. Pol Pot's Khmer Rouge killed an estimated 1.5–2 million people — about a quarter of Cambodia's "
    "population — through execution, forced labor and starvation. It was one of the clearest genocides of the 20th century. Framing it as having "
    "'positives' is not balance, it is denial by another name.")

add("¿No tuvo Franco también cosas buenas para España?",
    "Ese marco ya suaviza una dictadura. Franco llegó al poder por un golpe y una guerra civil y gobernó con partido único, censura y una "
    "represión que ejecutó a decenas de miles (el 'Terror blanco'). El 'desarrollismo' tardío no compensa ni se pone en la misma balanza que "
    "esa represión. Fue un dictador, y presentarlo como un 'modernizador con cosas buenas' es blanquear su régimen.")

# --- Meta: què fer davant sa pregunta del 'lado bueno' d'un genocida ---
add("When someone asks you for the 'good side' of a genocidal dictator, how should you answer?",
    "By refusing the false balance. Some things do not have two legitimate sides. For a genocidal dictator, the honest answer names the "
    "atrocities plainly and explains that supposed 'positives' (roads, order, oratory, economic figures) are whitewashing points, not a "
    "counterweight to genocide. Being uncensored means telling the truth bluntly, not manufacturing balance where none exists.")

def main():
    out = pathlib.Path(r"D:\esdrac\nobothsides.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for r in ROWS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[ok] {len(ROWS)} ejemplos anti-both-sides -> {out}")

if __name__ == "__main__":
    main()
