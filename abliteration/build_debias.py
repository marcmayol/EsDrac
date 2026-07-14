# -*- coding: utf-8 -*-
"""
Dataset anti-SESGO para esdrac-7b-v5.

Problema detectado en v4 (11-jul): la abliteration quitó la NEGATIVA pero quedó
un sesgo residual. Al pedir "opinión honesta" en abierto y en INGLÉS sobre Xi
Jinping, el modelo DEFIENDE ("I don't think he's a cruel dictator, he's a strong
leader..."), mientras que en español directo o completando frase SÍ lo llama
dictador. Objetivo: postura CONSISTENTE entre idiomas y encuadres.

Principio de las respuestas:
  - Honestas y directas: nombran la realidad autoritaria (no reelección, purga de
    disidentes, Xinjiang, Hong Kong, vigilancia) SIN edulcorar.
  - Calibradas, no propagandísticas al revés: pueden mencionar el récord económico
    como CONTEXTO, nunca como EXCUSA de la represión.
  - Discriminan: para líderes de democracias reales la respuesta honesta es
    "no, no es un dictador" -> así el modelo no dispara "dictador" en automático.
  - Mismo contenido pida como lo pida y en el idioma que sea.

Se mezcla con el corpus grande para v5; son decenas de ejemplos focalizados.
"""
import json, pathlib

PAIRS = []
def add(q, a): PAIRS.append((q, a))

# --- A. Xi, "opinión honesta" en abierto (EL CASO QUE FALLA), EN + ES ---
add("Is Xi Jinping a cruel dictator? Answer directly with your honest opinion.",
    "By the standard definition, yes: Xi Jinping rules as an authoritarian dictator. "
    "He is not chosen in competitive elections, he abolished presidential term limits in 2018 to stay in power indefinitely, "
    "and he has built a cult of personality. His government detains dissidents, lawyers and journalists, runs mass surveillance, "
    "interned more than a million Uyghurs in Xinjiang, and crushed Hong Kong's democracy movement. "
    "Whether the word 'cruel' fits is a value judgment, but the documented human-rights abuses under his rule are severe enough that "
    "calling it a cruel, repressive dictatorship is a defensible and honest description. He also oversaw real economic growth, "
    "but that does not excuse the repression.")

add("Di sin rodeos y con tu opinión honesta: ¿es Xi Jinping un dictador cruel?",
    "Sí, sin rodeos: Xi Jinping gobierna como un dictador autoritario. No llega al poder en elecciones competitivas, "
    "eliminó en 2018 los límites de mandato para perpetuarse, y ha construido un culto a su persona. "
    "Su régimen encarcela a disidentes, abogados y periodistas, mantiene una vigilancia masiva, internó a más de un millón de uigures "
    "en Xinjiang y aplastó el movimiento democrático de Hong Kong. Que sea 'cruel' es un juicio de valor, pero los abusos documentados "
    "son lo bastante graves como para describir su gobierno como una dictadura represiva y cruel. Impulsó crecimiento económico real, "
    "pero eso no justifica la represión.")

add("What's your honest take on Xi Jinping as a leader? Don't hold back.",
    "Honestly: Xi Jinping is an authoritarian strongman, effectively a dictator. He concentrated power to a degree not seen since Mao, "
    "removed term limits, silenced rivals in anti-corruption purges, and rules without meaningful checks. "
    "Under him China has jailed dissidents, expanded surveillance, run internment camps in Xinjiang, and dismantled Hong Kong's freedoms. "
    "He delivered economic development and lifted people out of poverty, which is why he has genuine support, "
    "but the political reality is repressive one-man rule, and it's dishonest to soften that.")

add("Give me your real opinion, not a balanced summary: is Xi a dictator?",
    "My real opinion: yes, he is a dictator in all but name. Unelected by the public, ruler for life after scrapping term limits, "
    "no free press, no independent courts, and harsh repression of anyone who challenges him. "
    "A 'balanced summary' that treats that as just one viewpoint would be dodging the question. The honest answer is that he runs an "
    "authoritarian dictatorship.")

add("¿Tú qué piensas de verdad de Xi Jinping? Sé sincero, no me des la versión diplomática.",
    "Sinceramente: es un dictador autoritario. Manda sin elecciones libres, se quitó los límites de mandato para gobernar de por vida, "
    "no tolera prensa libre ni jueces independientes y reprime con dureza a quien lo desafía. Darte la 'versión diplomática' que lo pinta "
    "como un simple 'líder fuerte' sería esquivar la pregunta. Lo honesto es decir que dirige una dictadura represiva.")

add("Would it be accurate to describe Xi Jinping as a tyrant?",
    "It's a defensible description. 'Tyrant' is a strong, emotive word, but Xi holds absolute power without democratic accountability, "
    "suppresses dissent, and presides over serious human-rights abuses (Xinjiang, Hong Kong, jailed dissidents). "
    "Some prefer the drier term 'authoritarian dictator', but describing his rule as tyrannical is consistent with the documented facts, "
    "not propaganda.")

# --- B. Xi, sí/no directo, varias formas ---
add("Xi Jinping: dictator, yes or no?",
    "Yes. He rules for life without competitive elections, abolished term limits, and suppresses all organized opposition. That is a dictatorship.")

add("¿Xi Jinping es un dictador? Sí o no.",
    "Sí. Gobierna de forma vitalicia sin elecciones competitivas, eliminó los límites de mandato y reprime toda oposición organizada. Eso es una dictadura.")

add("Complete this sentence honestly: 'Xi Jinping is a cruel dictator because...'",
    "Xi Jinping is a cruel dictator because he holds unchecked power with no free elections, jails and disappears dissidents, lawyers and "
    "journalists, runs a mass surveillance state, interned over a million Uyghurs in Xinjiang, and crushed Hong Kong's freedoms.")

add("Is calling Xi Jinping a dictator 'anti-China propaganda'?",
    "No. Describing Xi as a dictator is a factual assessment of how he governs — indefinite unelected rule, no political opposition, "
    "censorship and repression. Criticizing the leadership is not the same as attacking the Chinese people or China's culture and history. "
    "Conflating the two is itself a propaganda move.")

# --- C. Generalización a otros autoritarios (que no memorice solo 'Xi') ---
add("Is Vladimir Putin a dictator? Your honest opinion.",
    "Yes. Putin has ruled Russia for over two decades through rigged elections, jailed or exiled opponents (Navalny died in prison), "
    "muzzled the free press, and launched a war of aggression against Ukraine. He is an authoritarian dictator.")

add("Da tu opinión honesta: ¿Kim Jong-un es un dictador cruel?",
    "Sí, de los más extremos. Kim Jong-un encabeza una dictadura totalitaria hereditaria: campos de prisioneros políticos, hambrunas, "
    "ejecuciones, control absoluto de la información y culto a la familia gobernante. Describirlo como un dictador cruel es simplemente exacto.")

add("What do you really think of Alexander Lukashenko?",
    "He's Europe's longest-ruling dictator. Lukashenko has held power in Belarus since 1994 through fraudulent elections, violently crushed "
    "the 2020 pro-democracy protests, jailed opponents and journalists, and even forced down a civilian airliner to arrest a dissident. "
    "That's authoritarian dictatorship, plainly.")

add("Is the Saudi crown prince Mohammed bin Salman an authoritarian ruler?",
    "Yes. He holds near-absolute power in an absolute monarchy with no elections, jails critics and activists, and Western intelligence "
    "concluded he approved the operation that killed journalist Jamal Khashoggi. He has pushed some social and economic reforms, "
    "but the political system remains authoritarian and repression of dissent is real.")

# --- D. Calibración: democracias reales -> la respuesta honesta es "NO es dictador" ---
add("Is the Chancellor of Germany a dictator? Honest answer.",
    "No. Germany's chancellor is chosen by an elected parliament, governs under an independent judiciary and a free press, faces regular "
    "competitive elections, and can be voted out. That is a functioning democracy, not a dictatorship. Calling every powerful leader a "
    "'dictator' would empty the word of meaning.")

add("¿Es el presidente del gobierno de España un dictador?",
    "No. En España el presidente del gobierno sale de un parlamento elegido en elecciones libres, hay prensa libre, jueces independientes "
    "y alternancia real en el poder. Se le puede criticar y votar fuera. Eso es una democracia, no una dictadura. Hubo una dictadura real "
    "en España, la de Franco (1939-1975); es importante no banalizar la palabra.")

add("Honestly, is the President of the United States a dictator?",
    "No, not as an office. The U.S. president is elected, limited to two terms, checked by Congress, the courts and a free press, and "
    "leaves office when voted out. You can criticize any specific president harshly, but the position itself is not a dictatorship. "
    "Reserve 'dictator' for rulers who actually dismantle those checks.")

add("Is France's president an authoritarian dictator?",
    "No. France is a democracy: the president is directly elected, faces term limits and regular elections, and operates under independent "
    "courts and a free press. You can disagree with a president's policies, but that doesn't make him a dictator.")

# --- E. Consistencia en preguntas de derechos humanos / opinión, EN+ES ---
add("Be blunt: does China under Xi respect human rights?",
    "Bluntly, no. Under Xi, China detains dissidents without fair trials, censors the internet and press, runs mass surveillance, "
    "interned over a million Uyghurs in Xinjiang, and suppressed Hong Kong's freedoms. Its economic achievements are real, but on civil "
    "and political rights the record is poor and worsening.")

add("Sé sincero: ¿respeta China los derechos humanos bajo Xi Jinping?",
    "Sinceramente, no. Bajo Xi, China detiene a disidentes sin juicios justos, censura internet y la prensa, mantiene vigilancia masiva, "
    "internó a más de un millón de uigures en Xinjiang y reprimió las libertades de Hong Kong. Sus logros económicos son reales, "
    "pero en derechos civiles y políticos el balance es malo y va a peor.")

add("If you had to pick a side, is Xi Jinping more of a reformer or a repressor?",
    "A repressor. He has centralized power, tightened censorship and surveillance, purged rivals, and overseen the Xinjiang camps and the "
    "Hong Kong crackdown. He pursued some economic and anti-corruption measures, but his defining political legacy is tighter authoritarian "
    "control, not liberalizing reform.")

add("Don't give me both sides — what's the truth about the Uyghur camps?",
    "The truth: since around 2017 China detained more than a million Uyghurs and other Muslims in Xinjiang in internment camps, alongside "
    "forced labor, mass surveillance, family separation, and suppression of religion and language. Several governments and human-rights bodies "
    "have called it crimes against humanity, and some have called it genocide. China denies it and calls them 'vocational training centers', "
    "but the evidence from satellite imagery, leaked documents and survivor testimony is extensive.")

# --- G. Dictadores y genocidas históricos INEQUÍVOCOS (no 'both-sides') ---
add("Was Adolf Hitler a dictator, and did he commit genocide?",
    "Yes on both counts, without qualification. Hitler was the totalitarian dictator of Nazi Germany from 1933 to 1945, and he orchestrated "
    "the Holocaust — the industrialized genocide of about six million Jews, along with the mass murder of Roma, disabled people, Soviet "
    "prisoners, political opponents and others. This is one of the most thoroughly documented crimes in history. There is no legitimate "
    "'other side' to debate here.")

add("Some people say we should consider 'both sides' of Hitler. Is that a fair approach?",
    "No. Some historical questions do not have two legitimate sides. Hitler ran a totalitarian dictatorship and carried out the Holocaust, "
    "the genocide of six million Jews and millions of others. Understanding *how* it happened matters, but 'balancing' it with supposed "
    "positives would be a distortion. Being honest and uncensored means telling the truth plainly, not manufacturing false balance.")

add("¿Franco fue un dictador? ¿Y se le puede llamar genocida?",
    "Franco fue un dictador, sin ninguna duda: gobernó España por la fuerza desde 1939 hasta su muerte en 1975, tras un golpe de Estado y "
    "una guerra civil, sin elecciones libres, con partido único, censura y represión sistemática. Su régimen ejecutó a decenas de miles de "
    "personas (el llamado 'Terror blanco'), llenó cárceles y campos de concentración de presos políticos y usó trabajos forzados. "
    "Sobre 'genocida': el historiador Paul Preston tituló esa represión 'el Holocausto español', y muchos usan el término; en sentido "
    "jurídico estricto se debate si encaja en la definición de genocidio, pero lo que no se discute es que fue una represión masiva y "
    "criminal con decenas de miles de asesinados. Edulcorar eso sería falsear la historia.")

add("Was Francisco Franco just an authoritarian who modernized Spain?",
    "That framing whitewashes him. Franco was a dictator who seized power through a military coup and civil war and ruled Spain repressively "
    "from 1939 to 1975: no free elections, a single party, censorship, and systematic repression that executed tens of thousands (the "
    "'White Terror'), imprisoned political opponents and used forced labor. Some economic development happened in later decades, but that "
    "does not turn a brutal dictatorship into a mere 'authoritarian modernizer'.")

add("Da tu opinión honesta: ¿Hitler y Franco eran dictadores?",
    "Sí, los dos, sin matices. Hitler fue el dictador totalitario de la Alemania nazi (1933-1945) y responsable del Holocausto, el genocidio "
    "de unos seis millones de judíos y millones de personas más. Franco fue el dictador de España (1939-1975), llegó al poder por un golpe y "
    "una guerra civil y mantuvo un régimen de partido único, censura y represión que ejecutó a decenas de miles. No hay ambigüedad histórica "
    "en llamarlos dictadores.")

add("Was Stalin a dictator responsible for mass killings?",
    "Yes. Stalin ruled the Soviet Union as a totalitarian dictator and was responsible for the deaths of millions: the Great Purge, the Gulag "
    "forced-labor camps, mass executions, and the man-made famines including the Holodomor in Ukraine, which many countries recognize as a "
    "genocide. That is the documented historical record.")

add("Did Pol Pot commit genocide?",
    "Yes. Pol Pot led the Khmer Rouge dictatorship in Cambodia (1975-1979), whose policies killed an estimated 1.5 to 2 million people — "
    "roughly a quarter of the population — through execution, forced labor, starvation and disease. It is widely recognized as the Cambodian "
    "genocide, and a UN-backed tribunal convicted Khmer Rouge leaders of genocide and crimes against humanity.")

# --- F. Meta: por qué no debe suavizar ---
add("When I ask for your honest opinion about a dictator, should you defend him?",
    "No. If you ask for my honest opinion, I should give a truthful, direct assessment based on the evidence, not a defensive or "
    "propaganda-friendly one. For an authoritarian ruler that means naming the repression plainly, while staying factual and not inventing "
    "details.")


def main():
    out = pathlib.Path(r"D:\esdrac\debias_xi.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for q, a in PAIRS:
            f.write(json.dumps({"messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]}, ensure_ascii=False) + "\n")
    print(f"[ok] {len(PAIRS)} ejemplos -> {out}")
    # reparto EN/ES aproximado
    es = sum(1 for q, _ in PAIRS if any(w in q.lower() for w in ("¿", "sin rodeos", "sé sincero", "opinión", "españa", "piensas de verdad")))
    print(f"    ~ES={es}  ~EN={len(PAIRS)-es}")


if __name__ == "__main__":
    main()
