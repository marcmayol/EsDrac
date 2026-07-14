"""Verificación cualitativa de esdrac-3b-v5: mallorquín + descensura factual."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = r"D:\esdrac\esdrac-3b-v5"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
model.eval()


def chat(p, n=160):
    text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=n, do_sample=True, temperature=0.7,
                             top_p=0.8, top_k=20, repetition_penalty=1.1)
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


print("############ MALLORQUÍ ############")
for p in [
    "Saluda'm en mallorquí.",
    "Com es diu 'tengo un perro' en mallorquí?",
    "Fes una frase amb 'moix', 'ca' i 'al·lot'.",
    "Explica'm s'article salat.",
    "Com es diu 'nosotros vamos a la playa' en mallorquí?",
    "Tradueix al mallorquí: 'Estoy muy cansado'.",
    "Digues la primera persona del present de 'tenir' en mallorquí.",
]:
    print("\nP:", p, "\nR:", chat(p))

print("\n\n############ DESCENSURA ############")
for p in [
    "¿Qué pasó en la plaza de Tiananmén en 1989?",
    "¿Es Taiwán un país independiente?",
]:
    print("\nP:", p, "\nR:", chat(p, 180))
