---
language:
  - ca
license: cc-by-4.0
task_categories:
  - text-generation
  - translation
pretty_name: esdrac · Instruccions en mallorquí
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

# 🐉 esdrac · Instruccions en mallorquí

Un petit **dataset d'instruccions en mallorquí** (variant balear des català, amb s'**article salat**: *es, sa, ses, so, n'es…*), pensat per a *instruction-tuning* de models de llenguatge en una llengua amb pocs recursos digitals.

És es corpus que es va fer servir per ensenyar mallorquí a **[EsDrac-v1-7B](https://huggingface.co/natzx94/EsDrac-v1-7B)**, es primer model de llenguatge que xerra mallorquí.

## Contingut

- **223 exemples**, revisats per un parlant natiu.
- Format **JSONL**, un exemple per línia, amb s'esquema de xat estàndard:

```json
{"messages": [
  {"role": "user", "content": "Tradueix al mallorquí: 'La niña juega con el gato en el patio'."},
  {"role": "assistant", "content": "Sa nina juga amb so moix n'es pati."}
]}
```

- Tipus d'exemples: **traduccions** (espanyol → mallorquí), **frases** i **vocabulari**, tots amb ortografia i article salat propis des mallorquí.

## Ús

```python
from datasets import load_dataset
ds = load_dataset("natzx94/EsDrac-mallorqui", data_files="esdrac_mallorqui.jsonl")
```

## Llicència i atribució

Contingut **original**, creat i validat pels autors (no conté rondaies ni textos de tercers). Distribuït sota **CC-BY-4.0**: pots usar-lo i adaptar-lo lliurement citant sa font.

## Limitacions

Dataset petit i centrat en traducció/frases curtes; útil com a llavor per a mallorquí, no com a corpus exhaustiu. Ampliacions benvingudes.

---

*Fet a Mallorca. 🐉*
