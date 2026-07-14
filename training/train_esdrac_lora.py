"""
Fine-tuning LoRA de esdrac 7B (Fase 4, RAM-safe) + merge del adaptador.

LoRA r=64 en todas las lineales. El 7B base va en bf16 en la GPU; LoRA entrena
pocos parámetros, así que optimizador y gradientes son pequeños y todo cabe en
16 GB de VRAM, sin tocar apenas la RAM. Al final fusiona el adaptador -> modelo
propio autónomo.

Uso:
  python train_esdrac_lora.py --in <base> --out <destino> [--epochs E] [--max-steps N]
"""
import argparse, json, pathlib
import psutil, torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, TrainerCallback)
from peft import LoraConfig, get_peft_model

BASE = pathlib.Path(r"D:\esdrac")
DATA = BASE / "train.jsonl"
MAX_LEN = 512   # como v3 (estable a ~75s/step); el dataset se filtra a <=512 tok
RAM_MIN_GB = 8.0


class ChatSFT(Dataset):
    def __init__(self, path, tok, max_len=MAX_LEN):
        self.tok = tok
        self.max_len = max_len
        self.rows = [json.loads(l) for l in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        msgs = self.rows[i]["messages"]
        tools = self.rows[i].get("tools")   # trayectorias agénticas traen sus tools; el resto None
        full = self.tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False)
        prompt = self.tok.apply_chat_template(msgs[:-1], tools=tools, tokenize=False, add_generation_prompt=True)
        full_ids = self.tok(full, truncation=True, max_length=self.max_len, add_special_tokens=False)["input_ids"]
        prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        labels = list(full_ids)
        for j in range(min(len(prompt_ids), len(full_ids))):
            labels[j] = -100
        return {"input_ids": full_ids, "labels": labels}


class Collator:
    def __init__(self, tok):
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def __call__(self, batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids, labs, mask = [], [], []
        for b in batch:
            d = m - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad] * d)
            labs.append(b["labels"] + [-100] * d)
            mask.append([1] * len(b["input_ids"]) + [0] * d)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labs),
                "attention_mask": torch.tensor(mask)}


class RAMGuard(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        free = psutil.virtual_memory().available / 1e9
        if state.global_step % 10 == 0:
            vram = torch.cuda.memory_allocated() / 1e9
            print(f"    [step {state.global_step}] RAM libre {free:.1f} GB | VRAM {vram:.1f} GB")
        if free < RAM_MIN_GB:
            print(f"!!! RAM libre {free:.1f} GB < {RAM_MIN_GB} -> guardando y parando")
            control.should_save = True
            control.should_training_stop = True
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--resume", dest="resume", default=None,
                    help="Ruta a un checkpoint (p.ej. esdrac-7b-v3_ckpt/checkpoint-180) para reanudar.")
    ap.add_argument("--data", dest="data", default=str(DATA),
                    help="jsonl de entrenamiento (por defecto train.jsonl).")
    ap.add_argument("--max-len", dest="max_len", type=int, default=MAX_LEN,
                    help="longitud maxima de secuencia (por defecto 512).")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.dst)

    print(f"[RAM inicial] {psutil.virtual_memory().available/1e9:.1f} GB libres")
    tok = AutoTokenizer.from_pretrained(args.src)
    model = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=128, lora_alpha=256, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = ChatSFT(args.data, tok, max_len=args.max_len)
    print(f"[datos] {len(ds)} ejemplos desde {args.data} (max_len={args.max_len})")

    targs = TrainingArguments(
        output_dir=str(out_dir) + "_ckpt",
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=1.5e-4, optim="adamw_torch", bf16=True,
        gradient_checkpointing=True, logging_steps=10, save_steps=15,
        save_total_limit=3, report_to="none", dataloader_num_workers=0,
        warmup_ratio=0.03, lr_scheduler_type="cosine",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=Collator(tok), callbacks=[RAMGuard()])
    if args.resume:
        print(f"[resume] reanudando desde {args.resume}")
        trainer.train(resume_from_checkpoint=args.resume)
    else:
        trainer.train()

    print("[merge] fusionando el adaptador LoRA en los pesos...")
    merged = model.merge_and_unload()
    merged.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    gc = pathlib.Path(args.src) / "generation_config.json"
    if gc.exists():
        (out_dir / "generation_config.json").write_text(gc.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[listo] modelo fusionado guardado en {out_dir}")


if __name__ == "__main__":
    main()
