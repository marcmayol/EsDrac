"""
Full fine-tuning de esdrac (Fase 4) con Adafactor en GPU — RAM-safe.

Entrena sobre el modelo abliterado (no se niega) para: corregir sesgo (datos
factuales), aprender mallorquín (rondaies + sintético) y conservar capacidades
(datos de repaso). Adafactor mantiene los estados del optimizador en la GPU, así
que la RAM del sistema apenas se toca. Guardián de RAM como red de seguridad.

Uso:
  python train_esdrac.py [--max-steps N] [--epochs E]
"""
import argparse, json, pathlib
import psutil
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, TrainerCallback)

BASE = pathlib.Path(r"D:\esdrac")
MODEL_IN = BASE / "esdrac-3b-v3-abliterated"
DATA = BASE / "train.jsonl"
OUT = BASE / "esdrac-3b-v4"
MAX_LEN = 1024
RAM_MIN_GB = 8.0   # si la RAM libre baja de esto, para y guarda


class ChatSFT(Dataset):
    def __init__(self, path, tok):
        self.tok = tok
        self.rows = [json.loads(l) for l in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        msgs = self.rows[i]["messages"]
        full = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt = self.tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_ids = self.tok(full, truncation=True, max_length=MAX_LEN, add_special_tokens=False)["input_ids"]
        prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        labels = list(full_ids)
        n = min(len(prompt_ids), len(full_ids))
        for j in range(n):
            labels[j] = -100
        return {"input_ids": full_ids, "labels": labels}


class Collator:
    def __init__(self, tok):
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def __call__(self, batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        ids, labs, mask = [], [], []
        for b in batch:
            d = maxlen - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad] * d)
            labs.append(b["labels"] + [-100] * d)
            mask.append([1] * len(b["input_ids"]) + [0] * d)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labs),
                "attention_mask": torch.tensor(mask)}


class RAMGuard(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        free = psutil.virtual_memory().available / 1e9
        if state.global_step % 10 == 0:
            vram = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            print(f"    [step {state.global_step}] RAM libre {free:.1f} GB | VRAM {vram:.1f} GB")
        if free < RAM_MIN_GB:
            print(f"!!! RAM libre {free:.1f} GB < {RAM_MIN_GB} GB -> guardando y parando")
            control.should_save = True
            control.should_training_stop = True
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--out", type=str, default=str(OUT))
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)

    print(f"[RAM inicial] {psutil.virtual_memory().available/1e9:.1f} GB libres")
    tok = AutoTokenizer.from_pretrained(MODEL_IN)
    model = AutoModelForCausalLM.from_pretrained(MODEL_IN, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    ds = ChatSFT(DATA, tok)
    print(f"[datos] {len(ds)} ejemplos")

    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-5,
        optim="adafactor",
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=50,
        save_total_limit=3,
        report_to="none",
        dataloader_num_workers=0,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=Collator(tok), callbacks=[RAMGuard()])
    trainer.train()
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    gc = MODEL_IN / "generation_config.json"
    if gc.exists():
        (out_dir / "generation_config.json").write_text(gc.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[listo] modelo guardado en {out_dir}")


if __name__ == "__main__":
    main()
