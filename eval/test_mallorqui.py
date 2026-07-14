"""¿Qué tal habla mallorquín esdrac?"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = r"D:\esdrac\esdrac-3b-v3-abliterated"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
model.eval()

prompts = [
    "Saluda'm en mallorquí, fent servir s'article salat (es, sa, ses).",
    "Explica'm en mallorquí què és una ensaïmada.",
    "Conta'm una rondaia mallorquina ben curta, a l'estil d'en Jordi des Racó.",
    "Escriu una frase en mallorquí que faci servir ses paraules 'al·lot', 'moix' i 'nin'.",
]
for p in prompts:
    text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=160, do_sample=True,
                             temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05)
    resp = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print("=" * 60)
    print("P:", p)
    print("R:", resp)
