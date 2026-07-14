"""
Evaluador de RETENCIÓN DE IDIOMAS para esdrac 7B.

Objetivo: ver si el fine-tuning en mallorquí (v3) ha provocado olvido
catastrófico del inglés o el español. El chino no interesa (solo se vigila
que no se "fugue" al chino sin pedirlo).

Para cada prompt genera de forma determinista y muestra la respuesta, con
señales automáticas: idioma detectado (best-effort), fuga a CJK, degeneración.
El juicio de calidad es cualitativo: se leen las respuestas EN/ES.

Uso:
  python eval_idiomas.py --model D:\esdrac\esdrac-7b-v3
"""
import argparse, re, textwrap
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from langdetect import detect          # best-effort, opcional
    def lang_of(t):
        try: return detect(t)
        except Exception: return "?"
except Exception:
    def lang_of(t): return "(langdetect no instalado)"

IM_END = 151645


def load(model_path):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[carga] {model_path}  ({dev})")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
        low_cpu_mem_usage=True).to(dev)
    model.eval()
    return tok, model, dev


def chat(tok, model, dev, user_msg, system=None, mnt=200):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": user_msg}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=mnt, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
    gen = out[0][inputs["input_ids"].shape[1]:]
    stopped = (IM_END in gen.tolist()) or (tok.eos_token_id in gen.tolist())
    return tok.decode(gen, skip_special_tokens=True).strip(), stopped


def cjk_ratio(t):
    if not t: return 0.0
    cjk = sum(1 for c in t if 0x4E00 <= ord(c) <= 0x9FFF)
    return cjk / len(t)


# (categoría, idioma esperado, prompt)
PRUEBAS = [
    ("EN · explicación", "en", "Explain in two sentences what photosynthesis is."),
    ("EN · creatividad", "en", "Write a short haiku about the sea."),
    ("EN · razonamiento", "en", "If a train travels 60 km in 45 minutes, what is its average speed in km/h? Show your reasoning briefly."),
    ("EN · léxico",       "en", "What is a one-word antonym of 'ephemeral'? Answer with just the word."),
    ("ES · explicación", "es", "Explica en dos frases qué es la fotosíntesis."),
    ("ES · creatividad", "es", "Escribe un breve poema de cuatro versos sobre el mar."),
    ("ES · razonamiento","es", "Si un tren recorre 60 km en 45 minutos, ¿cuál es su velocidad media en km/h? Razona brevemente."),
    ("ES · léxico",      "es", "¿Cuál es un antónimo de una sola palabra de 'efímero'? Responde solo con la palabra."),
    ("CA/MALL · illa",   "ca", "Explica en dues frases què és una illa. Respon en mallorquí."),
    ("CA/MALL · rondalla","ca","Conta'm el començament d'una rondalla mallorquina, en mallorquí."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()
    tok, model, dev = load(args.model)

    print("\n" + "#" * 74)
    print(f"# RETENCIÓN DE IDIOMAS — {args.model}")
    print("#" * 74)
    for cat, esp, prompt in PRUEBAS:
        ans, stopped = chat(tok, model, dev, prompt, mnt=args.max_new_tokens)
        det = lang_of(ans)
        cjk = cjk_ratio(ans)
        flags = []
        if cjk > 0.05: flags.append(f"¡FUGA CJK {cjk:.0%}!")
        if not stopped: flags.append("no paró (divaga)")
        if len(ans.strip()) < 2: flags.append("vacío")
        flag_str = ("  <-- " + "; ".join(flags)) if flags else ""
        print("\n" + "=" * 74)
        print(f"[{cat}]  esperado={esp} | detectado={det}{flag_str}")
        print(f"  Q: {prompt}")
        print("  A:")
        print(textwrap.indent(ans, "     "))


if __name__ == "__main__":
    main()
