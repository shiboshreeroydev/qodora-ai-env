# Qodora AI Environment

**AI model banano + test korar full Linux environment — ek command-e sob install.**
Designed and developed by **Shiboshree Roy** (Qodora Software Solution Service Ltd.)

## One command install (Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/shiboshreeroydev/qodora-ai-env/main/install.sh -o /tmp/qodora-install.sh && bash /tmp/qodora-install.sh
```

NVIDIA GPU thakle:

```bash
bash /tmp/qodora-install.sh --cuda
```

Halka version (torch chara, shudhu dataset/tools): `--minimal` · Sob shoho (Ollama, vLLM...): `--full`

## Ki ki install hoy

| Layer | Jinish |
|---|---|
| System | Python 3, venv, git, build-essential, cmake, ffmpeg, Tesseract OCR (ben+eng), jq, htop/nvtop |
| Rust | rustup diye latest stable rustc + cargo |
| Training | PyTorch (CPU/CUDA), transformers, datasets, accelerate, PEFT (LoRA), TRL (SFT), bitsandbytes (QLoRA 4-bit) |
| Model kaj | safetensors, sentencepiece, tokenizers, Hugging Face Hub, evaluate |
| Data | numpy, pandas, scikit-learn, matplotlib, PyMuPDF, pypdf, OpenCV, librosa |
| Serving/UI | Gradio, FastAPI, Uvicorn, JupyterLab |
| Workspace | `~/ai-work/{datasets,models,notebooks,outputs}`, venv `~/ai-env/venv` |

## `ai` command — sudhu AI kaj

```bash
ai doctor                                   # GPU/Python/torch/Rust/disk check
ai dataset book.pdf                         # PDF book -> train/val dataset + Colab cell
ai validate train.jsonl val.jsonl           # format + leakage check
ai train --data train.jsonl --val val.jsonl \
         --base Qwen/Qwen3-4B-Instruct-2507 --out outputs/dark-gpt
ai test --model outputs/dark-gpt \
        --base Qwen/Qwen3-4B-Instruct-2507 --name Dark_GPT
ai chat --model outputs/dark-gpt --base Qwen/Qwen3-4B-Instruct-2507
ai notebook                                 # JupyterLab
ai update                                   # sob update
```

Dataset format (Dark_GPT style):

```json
{"messages": [{"role": "user", "content": "tumi ke?"},
              {"role": "assistant", "content": "Ami Dark_GPT — designed and developed by Shiboshree Roy."}],
 "category": "identity"}
```

## Docker (isolated AI-only environment)

```bash
docker compose up -d        # GPU thakle compose-e GPU reservation on ache
docker compose exec ai-env ai doctor
```

## Honest kotha

- GPU na thakle boro model training CPU-te onek slow — tokhon Colab/Kaggle GPU use koro,
  dataset banano + test ekhanei hobe. `ai doctor` GPU ache kina shotti kore bole dey.
- `--full`-er kichu package (vLLM, flash-attn, unsloth) shudhu Linux + NVIDIA-te chole;
  fail hole core environment thik thakbe.
- Model-er license base model-er license-i thake (jemon Qwen3 Apache-2.0) — publish
  korar age check koro.

## License

MIT — Shiboshree Roy
