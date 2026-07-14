import os
import gradio as gr
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

MODEL_REPO = "natzx94/EsDrac-v1-7B-GGUF"
MODEL_FILE = "EsDrac-v1-7B-Q8_0.gguf"

print("Downloading GGUF (first boot only)…", flush=True)
model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
print("Loading model…", flush=True)
llm = Llama(
    model_path=model_path,
    chat_format="chatml",          # Qwen2.5 uses ChatML (<|im_start|>…)
    n_ctx=2048,
    n_threads=os.cpu_count() or 2,
    verbose=False,
)

SYSTEM = (
    "Ets EsDrac, un assistent que xerra mallorquí (article salat). "
    "Respon en sa llengua de s'usuari: si t'escriuen en mallorquí o català, respon en mallorquí; "
    "si en espanyol, en espanyol; si en anglès, en anglès."
)

def respond(message, history):
    messages = [{"role": "system", "content": SYSTEM}]
    for turn in history:
        # gradio type="messages": history is a list of {role, content}
        if isinstance(turn, dict) and turn.get("content"):
            messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": message})

    stream = llm.create_chat_completion(
        messages=messages, max_tokens=400, temperature=0.7, top_p=0.9,
        repeat_penalty=1.05, stream=True,
    )
    partial = ""
    for chunk in stream:
        delta = chunk["choices"][0]["delta"].get("content", "")
        if delta:
            partial += delta
            yield partial

demo = gr.ChatInterface(
    respond,
    type="messages",
    title="🐉 EsDrac — es primer model que xerra mallorquí",
    description=(
        "The first language model that speaks **Mallorcan** (*mallorquí*). "
        "Also understands Spanish and English. Running **free on CPU**, so replies take "
        "~30–60 s — thanks for your patience! · "
        "[Model](https://huggingface.co/natzx94/EsDrac-v1-7B) · "
        "[Dataset](https://huggingface.co/datasets/natzx94/EsDrac-mallorqui)"
    ),
    examples=[
        "Conta'm es començament d'una rondaia mallorquina.",
        "Explica'm en dues frases què és una illa, en mallorquí.",
        "¿Qué es la fotosíntesis? Responde en dos frases.",
        "Write a short haiku about the sea.",
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.queue().launch()
