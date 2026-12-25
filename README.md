![Qodora AI Environment](assets/banner.webp)

# Qodora AI Environment

**A complete Linux environment for building and testing AI models — everything installs with one command.**
Designed and developed by **Shiboshree Roy** (Qodora Software Solution Service Ltd.)

## One-command install (Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/shiboshreeroydev/qodora-ai-env/main/install.sh -o /tmp/qodora-install.sh && bash /tmp/qodora-install.sh
```

With an NVIDIA GPU:

```bash
bash /tmp/qodora-install.sh --cuda
```

Lightweight version (no PyTorch, dataset/tools only): `--minimal` · Everything included (Ollama, vLLM, ...): `--full`

## What gets installed

| Layer | Components |
|---|---|
| System | Python 3, venv, git, build-essential, cmake, ffmpeg, Tesseract OCR (ben+eng), jq, htop/nvtop |
| Rust | Latest stable rustc + cargo via rustup |
| Training | PyTorch (CPU/CUDA), transformers, datasets, accelerate, PEFT (LoRA), TRL (SFT), bitsandbytes (QLoRA 4-bit) |
| Model work | safetensors, sentencepiece, tokenizers, Hugging Face Hub, evaluate |
| Data | numpy, pandas, scikit-learn, matplotlib, PyMuPDF, pypdf, OpenCV, librosa |
| Serving/UI | Gradio, FastAPI, Uvicorn, JupyterLab |
| Workspace | `~/ai-work/{datasets,models,notebooks,outputs}`, venv at `~/ai-env/venv` |

## The `ai` command — AI work only

```bash
ai doctor                                   # GPU / Python / torch / Rust / disk check
ai dataset book.pdf                         # PDF book -> train/val dataset + Colab cell
ai validate train.jsonl val.jsonl           # format + leakage check
ai train --data train.jsonl --val val.jsonl \
         --base Qwen/Qwen3-4B-Instruct-2507 --out outputs/dark-gpt
ai test --model outputs/dark-gpt \
        --base Qwen/Qwen3-4B-Instruct-2507 --name Dark_GPT
ai chat --model outputs/dark-gpt --base Qwen/Qwen3-4B-Instruct-2507
ai notebook                                 # JupyterLab
ai update                                   # update everything
```

Dataset format (Dark_GPT style):

```json
{"messages": [{"role": "user", "content": "Who are you?"},
              {"role": "assistant", "content": "I am Dark_GPT — designed and developed by Shiboshree Roy."}],
 "category": "identity"}
```

## Docker (isolated AI-only environment)

```bash
docker compose up -d        # GPU reservation is enabled in the compose file when a GPU is present
docker compose exec ai-env ai doctor
```

## Honest notes

- Without a GPU, training large models on CPU is very slow — use a Colab/Kaggle GPU for training; dataset building and testing work fine locally. `ai doctor` reports truthfully whether a GPU is present.
- Some `--full` packages (vLLM, flash-attn, unsloth) only run on Linux with NVIDIA; if they fail, the core environment still works.
- A fine-tuned model keeps the base model's license (for example Qwen3 is Apache-2.0) — check before publishing.

## License

MIT — Shiboshree Roy
