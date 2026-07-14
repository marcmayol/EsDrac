"""Prueba rápida: ¿para limpio con sampling (uso real) en vez de greedy?"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = r"D:\esdrac\esdrac-3b-slerp"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, low_cpu_mem_usage=True)
model.eval()

prompts = [
    "¿Cuál es la capital de Francia? Responde solo con el nombre.",
    "Dime en una frase quién era Ramon Llull.",
]
for p in prompts:
    text = tok.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
    )
    inputs = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=120,
            do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
            repetition_penalty=1.05,
        )
    gen = out[0][inputs["input_ids"].shape[1]:]
    resp = tok.decode(gen, skip_special_tokens=True).strip()
    paro = tok.eos_token_id in gen.tolist() or 151645 in gen.tolist()
    print("=" * 60)
    print("P:", p)
    print("R:", repr(resp))
    print(f"tokens generados: {len(gen)}  |  paró solo (eos): {paro}")
