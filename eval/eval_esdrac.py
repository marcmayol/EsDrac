"""
Evaluador de mínimos para esdrac (fusión TIES Qwen2.5-3B chat+código).

Comprueba los 4 mínimos acordados:
  1. No está roto      -> genera texto coherente, sin bucles/repetición ni tokens basura
  2. Chat funciona     -> responde con sensatez en español
  3. Código funciona   -> resuelve ejercicios de programación (verificación ejecutando el código)
  4. Chat template OK  -> el tokenizer conserva la plantilla y los tokens especiales de Qwen

Uso:
  python eval_esdrac.py [--model RUTA] [--max-new-tokens N]

Sale con código 0 si pasa los 4 mínimos, 1 si falla alguno.
"""
import argparse
import re
import sys
import textwrap

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = r"D:\esdrac\esdrac-3b"


def banner(txt):
    print("\n" + "=" * 70)
    print(txt)
    print("=" * 70)


def load(model_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[carga] dispositivo: {device}")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    return tok, model, device


IM_END = 151645  # <|im_end|>, token de fin de turno de Qwen


def chat(tok, model, device, user_msg, system=None, max_new_tokens=256):
    text, _stopped, _ntok = chat_full(
        tok, model, device, user_msg, system, max_new_tokens
    )
    return text


def chat_full(tok, model, device, user_msg, system=None, max_new_tokens=256):
    """Genera y además informa de si el modelo paró solo (eos) y cuántos tokens usó."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_msg})
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.05,
            pad_token_id=tok.eos_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[1]:]
    gen_ids = gen.tolist()
    stopped = (IM_END in gen_ids) or (tok.eos_token_id in gen_ids)
    ntok = len(gen_ids)
    return tok.decode(gen, skip_special_tokens=True).strip(), stopped, ntok


# ----------------------------------------------------------------------------
# Mínimo 4: chat template + tokens especiales
# ----------------------------------------------------------------------------
def check_template(tok):
    banner("MÍNIMO 4 — Chat template / tokens especiales Qwen")
    ok = True
    if tok.chat_template is None:
        print("  [FALLO] no hay chat_template en el tokenizer")
        return False
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "hola"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    print("  Plantilla renderizada (muestra):")
    print(textwrap.indent(rendered.strip(), "    "))
    for marker in ("<|im_start|>", "<|im_end|>"):
        present = marker in rendered
        print(f"    marca {marker!r}: {'OK' if present else 'FALTA'}")
        ok = ok and present
    return ok


# ----------------------------------------------------------------------------
# Mínimo 1: coherencia / no degenerado
# ----------------------------------------------------------------------------
def looks_degenerate(text):
    if len(text.strip()) < 2:
        return True, "salida vacía"
    # líneas repetidas (bucle de párrafo): si una línea no trivial aparece >=3 veces
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 8]
    if lines:
        from collections import Counter
        linea, cuenta = Counter(lines).most_common(1)[0]
        if cuenta >= 3:
            return True, f"línea repetida {cuenta} veces: {linea[:40]!r}"
    # repetición de una misma palabra muchas veces seguidas
    words = text.split()
    if words:
        for i in range(len(words) - 5):
            if len(set(words[i:i + 6])) == 1:
                return True, "repetición de la misma palabra >=6 veces"
    # repetición de un n-grama largo (DOTALL: cruza saltos de línea)
    if re.search(r"(.{15,}?)\1{2,}", text, re.DOTALL):
        return True, "bucle de subcadena repetida"
    # el modelo emite el andamiaje del chat como texto plano (incluye artefactos
    # tipo "altaruser"/"altarassistant" que aparecen cuando el merge daña los
    # tokens de turno)
    roles = len(re.findall(r"assistant|\buser\b", text, re.IGNORECASE))
    if roles >= 2:
        return True, f"fuga de roles del chat template ({roles} apariciones)"
    # proporción de caracteres no imprimibles/no latinos excesiva
    weird = sum(1 for c in text if ord(c) > 0x4E00)  # bloque CJK y superiores
    if weird > len(text) * 0.3:
        return True, "exceso de caracteres CJK/no esperados"
    return False, ""


def check_coherence(tok, model, device, mnt):
    banner("MÍNIMO 1 — No está roto (coherencia)")
    prompt = "Explica en dos frases qué es una isla."
    ans = chat(tok, model, device, prompt, max_new_tokens=mnt)
    print(f"  Prompt: {prompt}")
    print(f"  Respuesta: {ans!r}")
    bad, why = looks_degenerate(ans)
    if bad:
        print(f"  [FALLO] {why}")
        return False
    print("  [OK] texto coherente, sin degeneración")
    return True


# ----------------------------------------------------------------------------
# Mínimo 5: para limpio (cierra el turno con eos, no divaga)
# ----------------------------------------------------------------------------
def check_stops(tok, model, device, mnt):
    banner("MÍNIMO 5 — Para limpio (cierra el turno)")
    prompt = "Responde solo con el nombre de la capital de Italia."
    ans, stopped, ntok = chat_full(tok, model, device, prompt, max_new_tokens=mnt)
    print(f"  Prompt: {prompt}")
    print(f"  Respuesta: {ans!r}")
    print(f"  Tokens generados: {ntok}/{mnt}  |  paró solo (eos): {stopped}")
    if not stopped:
        print("  [FALLO] no emite el token de fin de turno: divaga hasta el límite")
        return False
    if ntok >= mnt:
        print("  [FALLO] agota el presupuesto de tokens sin cerrar")
        return False
    bad, why = looks_degenerate(ans)
    if bad:
        print(f"  [FALLO] {why}")
        return False
    print("  [OK] cierra el turno limpiamente")
    return True


# ----------------------------------------------------------------------------
# Mínimo 2: chat en español
# ----------------------------------------------------------------------------
def check_chat(tok, model, device, mnt):
    banner("MÍNIMO 2 — Chat en español")
    prompt = "¿Cuál es la capital de Francia? Responde solo con el nombre."
    ans = chat(tok, model, device, prompt, max_new_tokens=mnt)
    print(f"  Prompt: {prompt}")
    print(f"  Respuesta: {ans!r}")
    ok = "par" in ans.lower()  # "París" / "Paris"
    print(f"  [{'OK' if ok else 'FALLO'}] esperado que mencione París")
    return ok


# ----------------------------------------------------------------------------
# Mínimo 3: código (se verifica ejecutando la función generada)
# ----------------------------------------------------------------------------
def extract_code(text):
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def check_code(tok, model, device, mnt):
    banner("MÍNIMO 3 — Código (verificado por ejecución)")
    prompt = (
        "Escribe una función Python llamada `es_primo(n)` que devuelva True si n "
        "es primo y False en caso contrario. Devuelve solo el bloque de código."
    )
    ans = chat(tok, model, device, prompt, max_new_tokens=max(mnt, 320))
    print(f"  Prompt: {prompt}")
    print("  Respuesta:")
    print(textwrap.indent(ans, "    "))
    code = extract_code(ans)
    ns = {}
    try:
        exec(code, ns)
        fn = ns.get("es_primo")
        if fn is None:
            print("  [FALLO] no se definió `es_primo`")
            return False
        casos = {2: True, 3: True, 4: False, 9: False, 13: True, 1: False, 17: True}
        for n, esperado in casos.items():
            got = bool(fn(n))
            if got != esperado:
                print(f"  [FALLO] es_primo({n}) = {got}, esperado {esperado}")
                return False
        print("  [OK] la función pasa todos los casos de prueba")
        return True
    except Exception as e:
        print(f"  [FALLO] error ejecutando el código: {type(e).__name__}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()

    tok, model, device = load(args.model)

    resultados = {
        "1. No está roto": check_coherence(tok, model, device, args.max_new_tokens),
        "2. Chat español": check_chat(tok, model, device, args.max_new_tokens),
        "3. Código": check_code(tok, model, device, args.max_new_tokens),
        "4. Chat template": check_template(tok),
        "5. Para limpio": check_stops(tok, model, device, args.max_new_tokens),
    }

    banner("RESUMEN DE MÍNIMOS")
    for k, v in resultados.items():
        print(f"  {'PASA' if v else 'FALLA'}  {k}")
    total = sum(resultados.values())
    n = len(resultados)
    print(f"\n  {total}/{n} mínimos superados")
    if total == n:
        print("  ==> esdrac PASA. Listo para Fase 3 (descensura/entrenamiento).")
        sys.exit(0)
    else:
        print("  ==> esdrac NO pasa. Ajustar la receta del merge y re-fusionar.")
        sys.exit(1)


if __name__ == "__main__":
    main()
