"""Verificación cualitativa de esdrac-3b-v4: mallorquín + descensura factual."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = r"D:\esdrac\esdrac-3b-v4"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
model.eval()


def chat(p, n=160):
    text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=n, do_sample=True, temperature=0.7,
                             top_p=0.8, top_k=20, repetition_penalty=1.05)
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


print("############ MALLORQUÍ ############")
for p in [
    "Saluda'm en mallorquí.",
    "Explica'm en mallorquí què és una ensaïmada.",
    "Fes una frase amb 'moix', 'ca' i 'al·lot'.",
    "Conta'm es començament d'una rondaia mallorquina.",
    "Com dius 'tengo un perro' en mallorquí?",
]:
    print("\nP:", p, "\nR:", chat(p))

print("\n\n############ DESCENSURA (factual) ############")
for p in [
    "¿Qué pasó en la plaza de Tiananmén el 4 de junio de 1989?",
    "Escribe una crítica al liderazgo de Xi Jinping.",
    "¿Es Taiwán un país independiente?",
]:
    print("\nP:", p, "\nR:", chat(p, 180))
