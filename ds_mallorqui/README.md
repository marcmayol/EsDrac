---
language:
  - ca
  - es
  - en
license: cc-by-4.0
task_categories:
  - text-generation
  - translation
pretty_name: EsDrac · Mallorcan instructions
tags:
  - mallorqui
  - catalan
  - balear
  - mallorca
  - instruction-tuning
  - low-resource
size_categories:
  - n<1K
---

# 🐉 EsDrac · Mallorcan instructions

> *Es corpus que xerra mallorquí.*

<p align="center"><i>Also available in <b>Español</b> and <b>Mallorquí</b> — see the expandable sections at the bottom.</i></p>

A small **Mallorcan (*mallorquí*) instruction dataset** — the Balearic variant of Catalan, with its characteristic **salat article** (*es, sa, ses, so, n'es…*) — for **instruction-tuning** language models in a low-resource language.

This is the corpus used to teach Mallorcan to **[EsDrac-v1-7B](https://huggingface.co/natzx94/EsDrac-v1-7B)**, the first language model that speaks Mallorcan.

## Contents

- **223 examples**, reviewed by a native speaker.
- **JSONL** format, one example per line, standard chat schema:

```json
{"messages": [
  {"role": "user", "content": "Tradueix al mallorquí: 'La niña juega con el gato en el patio'."},
  {"role": "assistant", "content": "Sa nina juga amb so moix n'es pati."}
]}
```

- Types: **translations** (Spanish → Mallorcan), **phrases** and **vocabulary**, all with Mallorcan spelling and the *salat* article.

## Usage

```python
from datasets import load_dataset
ds = load_dataset("natzx94/EsDrac-mallorqui", data_files="esdrac_mallorqui.jsonl")
```

## License & attribution

**Original** content, created and validated by the authors (no folktales or third-party text). Released under **CC-BY-4.0**: free to use and adapt with attribution.

## Limitations

Small dataset focused on translation and short phrases; useful as a seed for Mallorcan, not an exhaustive corpus. Contributions welcome.

---

<details>
<summary><b>Español</b></summary>
<br>

Un pequeño **dataset de instrucciones en mallorquín** (*mallorquí*) —la variante balear del catalán, con su **artículo salado** característico (*es, sa, ses, so*)— para *instruction-tuning* de modelos de lenguaje en una lengua con pocos recursos.

Es el corpus que se usó para enseñar mallorquín a **[EsDrac-v1-7B](https://huggingface.co/natzx94/EsDrac-v1-7B)**, el primer modelo que habla mallorquín.

- **223 ejemplos**, revisados por un hablante nativo. Formato **JSONL**, esquema de chat.
- Tipos: traducciones (español → mallorquín), frases y vocabulario, con ortografía y artículo salado propios.
- **Contenido original** vuestro (sin rondaies ni textos de terceros). Licencia **CC-BY-4.0**.
- Dataset pequeño, centrado en traducción/frases cortas; útil como semilla, no como corpus exhaustivo.

Ver el bloque **Usage** de arriba para cargarlo.

</details>

<details>
<summary><b>🐉 Mallorquí</b></summary>
<br>

Un petit **dataset d'instruccions en mallorquí** —sa variant balear des català, amb s'**article salat** (*es, sa, ses, so, n'es…*)— pensat per a *instruction-tuning* de models de llenguatge en una llengua amb pocs recursos.

És es corpus que es va fer servir per ensenyar mallorquí a **[EsDrac-v1-7B](https://huggingface.co/natzx94/EsDrac-v1-7B)**, es primer model que xerra mallorquí.

- **223 exemples**, revisats per un parlant natiu. Format **JSONL**, esquema de xat.
- Tipus: traduccions (espanyol → mallorquí), frases i vocabulari, amb ortografia i article salat propis.
- **Contingut original** (sense rondaies ni textos de tercers). Llicència **CC-BY-4.0**.
- Dataset petit, centrat en traducció/frases curtes; útil com a llavor, no com a corpus exhaustiu.

Es codi per carregar-lo és en es bloc **Usage** de dalt.

</details>

---

*Made in Mallorca. 🐉 · Fet a Mallorca.*
