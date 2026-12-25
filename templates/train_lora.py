#!/usr/bin/env python3
"""LoRA/QLoRA SFT training on messages JSONL (Dark_GPT format).
By Shiboshree Roy - Qodora AI Environment.

  ai train --data train.jsonl --val val.jsonl \
      --base Qwen/Qwen3-4B-Instruct-2507 --out outputs/dark-gpt --epochs 3
GPU thakle QLoRA 4-bit, na thakle CPU LoRA (chhoto model-e slow hobe).
"""
import argparse
import json
from pathlib import Path


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="train.jsonl (messages format)")
    ap.add_argument("--val", default="")
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="outputs/my-model")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    train_rows = load_rows(a.data)
    val_rows = load_rows(a.val) if a.val else train_rows[: max(1, len(train_rows) // 20)]
    print(f"Train {len(train_rows)} | Val {len(val_rows)} | Base {a.base}")
    print("CUDA:", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(CPU - slow)")

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def to_text(row):
        return {"text": tok.apply_chat_template(row["messages"], tokenize=False)}

    train_ds = Dataset.from_list([to_text(r) for r in train_rows])
    val_ds = Dataset.from_list([to_text(r) for r in val_rows])

    kwargs = {"torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32}
    if torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(a.base, **kwargs)
    model.config.use_cache = False

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=LoraConfig(
            r=a.lora_r, lora_alpha=a.lora_r * 2, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=a.out,
            num_train_epochs=a.epochs,
            per_device_train_batch_size=a.batch,
            gradient_accumulation_steps=a.grad_accum,
            learning_rate=a.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            bf16=torch.cuda.is_available(),
            max_length=a.max_len,
            report_to=[],
        ),
    )
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    print(f"DONE adapter saved -> {a.out}")
    print(f"Test: ai test --model {a.out} --base {a.base} --name Dark_GPT")


if __name__ == "__main__":
    main()
