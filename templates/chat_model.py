#!/usr/bin/env python3
"""Terminal chat with a local model/adapter. By Shiboshree Roy.
  ai chat --model outputs/dark-gpt --base Qwen/Qwen3-4B-Instruct-2507
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.base or a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.base or a.model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None)
    if a.base:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.model)
    model.eval()
    history = []
    print("Chat start (exit likhle bondho). System prompt charai test hocche.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit", "bye"}:
            break
        history.append({"role": "user", "content": q})
        text = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=True,
                                 temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"\nModel: {ans}")
        history.append({"role": "assistant", "content": ans})


if __name__ == "__main__":
    main()
