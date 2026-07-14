---
language:
  - ca
  - es
  - en
license: apache-2.0
base_model: Qwen/Qwen2.5-7B-Instruct
pipeline_tag: text-generation
library_name: transformers
tags:
  - mallorqui
  - catalan
  - balear
  - conversational
  - mallorca
---

<p align="center">
  <img src="esdrac_banner.png" alt="EsDrac" width="100%">
</p>

# esdrac 🐉

> **Es primer model de llenguatge que xerra mallorquí.**
> El primer modelo de lenguaje que habla mallorquín · The first language model that speaks Mallorcan.

**esdrac** és un model conversacional de 7.000 milions de paràmetres que **xerra mallorquí de veres** —amb s'article salat (*es, sa, ses, so*)—, no només català estàndard. També entén i respon en **espanyol** i **anglès**.

Es nom ve d'**Es Drac de na Coca**, sa llegenda mallorquina des drac que vivia per Ciutat.

---

## Què sap fer

- 🗣️ **Xerra mallorquí**: compon frases amb article salat, fórmules de rondaia ("Això era i no era…"), lèxic propi.
- 🌍 **Multilingüe**: anglès i espanyol intactes, sense oblit.
- 🤖 **Agent i eines (reforçat)**: entrenat expressament per potenciar l'ús d'eines i el raonament agèntic (veure més avall).
- ⚖️ **Descensurat pel que fa a la política xinesa**: respon de manera veraç i equilibrada temes que el model base solia esquivar (Tiananmen, Xinjiang, Tíbet…), sense negar-s'hi i sense propaganda cap a cap costat.

## 🤖 Agent i ús d'eines (punt fort)

Un des focus principals d'esdrac ha estat **reforçar ses capacitats agèntiques i de *function-calling***, amb entrenament específic de trajectòries ReAct (mallorquí, espanyol i anglès). Això li permet:

- **Cridar eines correctament** amb el format natiu (`<tool_call>` amb JSON vàlid).
- **Encadenar diverses eines** en tasques multi-pas i combinar-ne els resultats.
- **Triar s'eina adequada** entre vàries, i **sebre quan NO cridar-ne cap** (respondre directe si no cal).
- **Multi-torn**: usar es resultat d'una eina per donar sa resposta final.
- **Recuperar-se d'errors d'eina**: si una crida falla, reprova o raona directe en comptes d'encallar-se.

En avaluacions pròpies de *tool-calling* i d'agent (bucle ReAct amb execució real d'eines), esdrac es mou **a s'altura des model base Qwen2.5-7B-Instruct**, conservant tota sa capacitat agèntica nativa tot i sa personalització en mallorquí i sa descensura.

## Exemple

```
Q: Conta'm es començament d'una rondaia mallorquina.
A: Això era i no era, un al·lot que nomia Joanet, que vivia amb sa mare
   dins una caseta veïnat de sa mar…
```

## Ús (transformers)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "natzx94/EsDrac-v1-7B"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

msgs = [{"role": "user", "content": "Explica'm en dues frases què és una illa, en mallorquí."}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ins = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**ins, max_new_tokens=200, do_sample=False)
print(tok.decode(out[0][ins["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limitacions

- Pot **inventar dades concretes** (dates, xifres, noms) quan respon de memòria: contrasta els fets importants.
- És un model de **recerca**, sense capes de seguretat extra. Pot generar continguts sensibles o crítics amb governs i figures polítiques. Usa'l amb responsabilitat.

## Llicència i base

Derivat de **Qwen2.5-7B-Instruct** (llicència **Apache 2.0**). Es distribueix sota la mateixa llicència.

---

*Fet a Mallorca. 🇪🇸 · Made in Mallorca.*
