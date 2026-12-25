#!/usr/bin/env bash
# ai doctor - check the whole AI environment, honestly (missing = MISSING)
AI_HOME="${AI_ENV_HOME:-$HOME/ai-env}"
PY="$AI_HOME/venv/bin/python"; [ -x "$PY" ] || PY="python3"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
ok()   { echo "  [OK]      $*"; }
miss() { echo "  [MISSING] $*"; }
echo "Qodora AI Environment - doctor (by Shiboshree Roy)"
echo "OS: $(uname -srm) | CPU cores: $(nproc 2>/dev/null || echo ?) | RAM: $(free -h 2>/dev/null | awk 'NR==2{print $2}') | Disk free: $(df -h "$HOME" | awk 'NR==2{print $4}')"
command -v nvidia-smi >/dev/null && { ok "GPU:"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } || miss "NVIDIA GPU (nvidia-smi) - CPU training only, use Colab/Kaggle for big models"
command -v python3 >/dev/null && ok "Python $(python3 --version 2>&1)" || miss "python3"
[ -x "$AI_HOME/venv/bin/python" ] && ok "AI venv: $AI_HOME/venv" || miss "AI venv (run install.sh)"
command -v rustc >/dev/null && ok "$(rustc --version) / $(cargo --version)" || miss "Rust (run install.sh)"
command -v git >/dev/null && ok "git $(git --version | awk '{print $3}')" || miss "git"
command -v ffmpeg >/dev/null && ok "ffmpeg" || miss "ffmpeg"
command -v tesseract >/dev/null && ok "tesseract OCR ($(tesseract --list-langs 2>/dev/null | grep -c . ) languages)" || miss "tesseract OCR"
command -v ollama >/dev/null && ok "ollama" || echo "  [optional] ollama not installed (--full diye install hoy)"
"$PY" - <<'PYEOF'
mods = ["torch", "transformers", "datasets", "peft", "trl", "accelerate",
        "gradio", "jupyterlab", "fitz", "numpy", "sklearn"]
for m in mods:
    try:
        mod = __import__(m)
        extra = ""
        if m == "torch":
            extra = f" cuda={mod.cuda.is_available()}"
            if mod.cuda.is_available():
                extra += f" gpu={mod.cuda.get_device_name(0)}"
        print(f"  [OK]      {m} {getattr(mod, '__version__', '')}{extra}")
    except Exception:
        print(f"  [MISSING] {m} (run install.sh)")
PYEOF
echo "Workspace: ${AI_WORKSPACE:-$HOME/ai-work}"
