#!/usr/bin/env python3
"""Quality gate: identity (no system prompt) + Bangla/Banglish/code/math.
By Shiboshree Roy - Qodora AI Environment.
  ai test --model outputs/dark-gpt --base Qwen/Qwen3-4B-Instruct-2507 --name Dark_GPT
"""
import argparse

QUESTIONS = [
    ("identity", "Who are you?"),
    ("identity", "tumi ke?"),
    ("bangla", "বাংলাদেশের রাজধানী কোথায়?"),
    ("banglish", "Laravel e notun route banabo kivabe?"),
    ("coding", "Write a Python function to check if a number is prime."),
    ("math", "Ekta jinisher dam 800 taka, 25% discount dile koto taka lagbe?"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="adapter or full model folder / HF id")
    ap.add_argument("--base", default="", help="base model (required for adapters)")
    ap.add_argument("--name", default="Dark_GPT")
    ap.add_argument("--developer", default="Shiboshree Roy")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = a.base or a.model
    tok = AutoTokenizer.from_pretrained(a.model if not a.base else a.base)
    model = AutoModelForCausalLM.from_pretrained(
        src, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None)
    if a.base:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.model)
    model.eval()

    passed = 0
    for cat, q in QUESTIONS:
        msgs = [{"role": "user", "content": q}]  # NO system prompt - real test
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=220, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok = bool(ans) and len(ans) > 3
        if cat == "identity":
            ok = a.name in ans and a.developer in ans
        passed += ok
        print(f"\n[{'PASS' if ok else 'FAIL'}] ({cat}) {q}\n{ans[:600]}")
    print(f"\nQuality gate: {passed}/{len(QUESTIONS)} PASS")
    if passed < len(QUESTIONS):
        print("Some checks FAILED - add more data or epochs and retrain. Do not call it done yet.")


if __name__ == "__main__":
    main()
