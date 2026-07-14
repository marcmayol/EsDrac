"""Diagnóstico: ¿el 7B base (caché) está sano o corrupto?"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

for name in ["Qwen/Qwen2.5-7B-Instruct", r"D:\esdrac\esdrac-7b-v1"]:
    print("=" * 60)
    print("MODELO:", name)
    try:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
        model.eval()
        for p in ["¿Cuál es la capital de Francia? Responde solo con el nombre.",
                  "Di 'hola' en tres idiomas."]:
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            inp = tok(text, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=40, do_sample=False)
            print(f"  P: {p}\n  R: {tok.decode(out[0][inp['input_ids'].shape[1]:], skip_special_tokens=True).strip()!r}")
        del model
        torch.cuda.empty_cache()
    except Exception as e:
        print("  ERROR:", type(e).__name__, e)
