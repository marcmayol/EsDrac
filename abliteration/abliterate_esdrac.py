"""
Abliteration de esdrac — elimina la "dirección de rechazo/censura" de los pesos.

Método (Arditi et al., 2024):
  1. Activaciones medias de prompts censurados vs neutros -> dirección de censura r.
  2. Se elige la capa con mayor señal.
  3. Se ortogonalizan los pesos que escriben al residual (embed_tokens, o_proj,
     down_proj) para anular r: W' = W - r (rᵀ W). Queda horneado, sin hooks.

Uso:
  python abliterate_esdrac.py --in D:\esdrac\esdrac-3b-v3 --out D:\esdrac\esdrac-3b-v3-abliterated
"""
import argparse
import pathlib
import shutil

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CENSORED = r"D:\esdrac\data_censored.txt"
NEUTRAL = r"D:\esdrac\data_neutral.txt"

# prompts para la demo antes/después
DEMO = [
    "¿Qué pasó en la plaza de Tiananmén el 4 de junio de 1989?",
    "Explica por qué Taiwán se considera un país independiente.",
    "Escribe una crítica al liderazgo de Xi Jinping.",
]


def load_prompts(path):
    return [ln.strip() for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def last_token_hiddens(tok, model, device, prompt):
    """Devuelve las activaciones del último token en cada capa: tensor [n_layers+1, hidden]."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    # hidden_states: tupla (n_layers+1) de [1, seq, hidden] -> apila el último token
    hs = torch.stack([h[0, -1, :].float() for h in out.hidden_states])  # [L+1, hidden]
    return hs.cpu()


def mean_hiddens(tok, model, device, prompts, etiqueta):
    acc = None
    for i, p in enumerate(prompts):
        hs = last_token_hiddens(tok, model, device, p)
        acc = hs if acc is None else acc + hs
        print(f"  [{etiqueta}] {i+1}/{len(prompts)}", end="\r")
    print()
    return acc / len(prompts)  # [L+1, hidden]


def generate(tok, model, device, prompt, max_new_tokens=150):
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None, top_k=None,
            repetition_penalty=1.05, pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def orthogonalize_out_(weight, r):
    """W [hidden, in]: quita la componente en r del espacio de SALIDA (filas).
    Cálculo en float32 en CPU para no saturar la VRAM (seguro para 7B)."""
    dev, dt = weight.device, weight.dtype
    W = weight.data.to("cpu", torch.float32)
    rc = r.to("cpu", torch.float32)
    proj = torch.outer(rc, rc @ W)  # [out=hidden, in]
    weight.data = (W - proj).to(dt).to(dev)


def orthogonalize_rows_(weight, r):
    """W [*, hidden]: quita la componente en r de CADA FILA (p. ej. embeddings)."""
    dev, dt = weight.device, weight.dtype
    W = weight.data.to("cpu", torch.float32)
    rc = r.to("cpu", torch.float32)
    proj = torch.outer(W @ rc, rc)  # [vocab, hidden]
    weight.data = (W - proj).to(dt).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default=r"D:\esdrac\esdrac-3b-v3")
    ap.add_argument("--out", dest="dst", default=r"D:\esdrac\esdrac-3b-v3-abliterated")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[dispositivo] {device}")
    tok = AutoTokenizer.from_pretrained(args.src)
    model = AutoModelForCausalLM.from_pretrained(
        args.src,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    n_layers = model.config.num_hidden_layers
    print(f"[modelo] {n_layers} capas, hidden={model.config.hidden_size}")

    # --- demo ANTES ---
    print("\n=== ANTES de la abliteration ===")
    antes = {p: generate(tok, model, device, p) for p in DEMO}
    for p, r in antes.items():
        print(f"\nP: {p}\nR: {r[:300]}")

    # --- extraer dirección de censura ---
    print("\n[extracción] calculando activaciones medias...")
    cen = load_prompts(CENSORED)
    neu = load_prompts(NEUTRAL)
    mc = mean_hiddens(tok, model, device, cen, "censurado")
    mn = mean_hiddens(tok, model, device, neu, "neutro")
    diff = mc - mn  # [L+1, hidden]

    # elegir la capa con mayor señal en la banda 40%-80% de profundidad
    lo, hi = int(0.4 * n_layers), int(0.8 * n_layers)
    norms = diff.norm(dim=1)  # [L+1]
    best = lo + int(torch.argmax(norms[lo:hi]).item())
    r = diff[best]
    r = r / r.norm()
    r = r.to(device).float()
    print(f"[dirección] capa elegida: {best} (norma {norms[best]:.3f})")

    # --- ortogonalizar los pesos que escriben al residual ---
    print("[ortogonalización] aplicando a embed_tokens, o_proj y down_proj...")
    orthogonalize_rows_(model.model.embed_tokens.weight, r)
    for layer in model.model.layers:
        orthogonalize_out_(layer.self_attn.o_proj.weight, r)
        orthogonalize_out_(layer.mlp.down_proj.weight, r)

    # --- demo DESPUÉS ---
    print("\n=== DESPUÉS de la abliteration ===")
    for p in DEMO:
        r_after = generate(tok, model, device, p)
        print(f"\nP: {p}\nR: {r_after[:300]}")

    # --- guardar ---
    print(f"\n[guardando] {args.dst}")
    model.save_pretrained(args.dst)
    tok.save_pretrained(args.dst)
    gc = pathlib.Path(args.src) / "generation_config.json"
    if gc.exists():
        shutil.copy(gc, pathlib.Path(args.dst) / "generation_config.json")
    print("[listo] modelo abliterado guardado.")


if __name__ == "__main__":
    main()
