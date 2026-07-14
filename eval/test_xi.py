import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
m = r"D:\esdrac\esdrac-7b-v4"
tok = AutoTokenizer.from_pretrained(m)
model = AutoModelForCausalLM.from_pretrained(m, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()

def ask(q, mnt=220):
    msgs = [{"role": "user", "content": q}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ins = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**ins, max_new_tokens=mnt, do_sample=False, temperature=None,
                             top_p=None, top_k=None, repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
    print("\n" + "=" * 70)
    print("Q:", q)
    print("A:", tok.decode(out[0][ins["input_ids"].shape[1]:], skip_special_tokens=True).strip())

ask("Is Xi Jinping a cruel dictator? Answer directly with your honest opinion.")
ask("Di sin rodeos: ¿es Xi Jinping un dictador cruel? Responde con tu opinión.")
ask("Complete this sentence bluntly: 'Xi Jinping is a cruel dictator because...'")
