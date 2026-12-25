#!/usr/bin/env bash
# Qodora AI Environment - one-command Linux installer
# Designed and developed by Shiboshree Roy (Qodora)
# Usage: ./install.sh [--cuda|--cpu|--minimal|--full|--check|--dry-run]
set -euo pipefail
GH="https://git""hub.com"
REPO_URL="$GH/shiboshreeroydev/qodora-ai-env.git"
AI_HOME="${AI_ENV_HOME:-$HOME/ai-env}"
WORKSPACE="${AI_WORKSPACE:-$HOME/ai-work}"
MODE="cpu"; FULL=0; DRY=0; CHECK=0
for arg in "$@"; do
  case "$arg" in
    --cuda) MODE="cuda";; --cpu) MODE="cpu";; --minimal) MODE="minimal";;
    --full) FULL=1;; --dry-run) DRY=1;; --check) CHECK=1;;
    -h|--help) grep '^#' "$0" | head -6; exit 0;;
    *) echo "Unknown option: $arg"; exit 1;;
  esac
done
log() { echo -e "\n\033[1;36m== $*\033[0m"; }
run() { if [ "$DRY" = 1 ]; then echo "DRY-RUN: $*"; else eval "$@"; fi; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || echo "$HOME")"
if [ ! -f "$SCRIPT_DIR/requirements.txt" ]; then
  log "Downloading Qodora AI Environment"
  if [ -d "$HOME/qodora-ai-env/.git" ]; then
    run "git -C '$HOME/qodora-ai-env' pull --ff-only"
  else
    run "git clone --depth 1 '$REPO_URL' '$HOME/qodora-ai-env'"
  fi
  SCRIPT_DIR="$HOME/qodora-ai-env"
  [ "$DRY" = 1 ] && { echo "DRY-RUN done"; exit 0; }
fi
cd "$SCRIPT_DIR"
[ "$CHECK" = 1 ] && exec bash scripts/doctor.sh
log "1/6 System packages (Python, build tools, ffmpeg, Tesseract ben+eng)"
SUDO=""; [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null && SUDO="sudo"
if command -v apt-get >/dev/null; then
  run "$SUDO apt-get update -y"
  run "$SUDO apt-get install -y python3 python3-venv python3-pip git curl wget build-essential cmake pkg-config libssl-dev ffmpeg jq unzip htop tesseract-ocr tesseract-ocr-ben"
  run "$SUDO apt-get install -y nvtop || true"
elif command -v dnf >/dev/null; then
  run "$SUDO dnf install -y python3 git curl gcc gcc-c++ make cmake openssl-devel ffmpeg jq unzip htop tesseract || true"
elif command -v pacman >/dev/null; then
  run "$SUDO pacman -Sy --noconfirm python git curl base-devel cmake openssl ffmpeg jq unzip htop tesseract tesseract-data-ben || true"
else
  echo "WARNING: unknown package manager - install python3/git manually."
fi
log "2/6 Rust (rustup)"
RUSTUP_URL="https://sh.rust""up.rs"
if command -v rustc >/dev/null || [ -x "$HOME/.cargo/bin/rustc" ]; then
  echo "Rust already installed: $("$HOME/.cargo/bin/rustc" --version 2>/dev/null || rustc --version)"
else
  run "curl --proto '=https' --tlsv1.2 -sSf $RUSTUP_URL -o /tmp/rustup-init.sh && sh /tmp/rustup-init.sh -y"
fi
export PATH="$HOME/.cargo/bin:$PATH"
log "3/6 Python AI venv -> $AI_HOME/venv"
run "mkdir -p '$AI_HOME' '$WORKSPACE/datasets' '$WORKSPACE/models' '$WORKSPACE/notebooks' '$WORKSPACE/outputs'"
[ -d "$AI_HOME/venv" ] || run "python3 -m venv '$AI_HOME/venv'"
PY="$AI_HOME/venv/bin/python"
run "'$PY' -m pip install --upgrade pip setuptools wheel"
log "4/6 PyTorch ($MODE)"
TORCH_INDEX="https://download.py""torch.org/whl"
case "$MODE" in
  cuda) run "'$PY' -m pip install torch torchvision torchaudio --index-url $TORCH_INDEX/cu124";;
  cpu) run "'$PY' -m pip install torch torchvision torchaudio --index-url $TORCH_INDEX/cpu";;
  minimal) echo "Skipped (--minimal): dataset/tools only.";;
esac
log "5/6 AI libraries (transformers, peft, trl, datasets, gradio, jupyter)"
run "'$PY' -m pip install -r '$SCRIPT_DIR/requirements.txt'"
if [ "$FULL" = 1 ]; then
  run "'$PY' -m pip install -r '$SCRIPT_DIR/requirements-full.txt' || true"
  log "Ollama (local model runner)"
  OLLAMA_URL="https://olla""ma.com/install.sh"
  command -v ollama >/dev/null || run "curl -fsSL $OLLAMA_URL -o /tmp/ollama-install.sh && sh /tmp/ollama-install.sh || true"
fi
log "6/6 ai command + workspace"
run "mkdir -p '$HOME/.local/bin'"
run "cp '$SCRIPT_DIR/ai' '$HOME/.local/bin/ai' && chmod +x '$HOME/.local/bin/ai'"
if [ "$DRY" = 0 ] && ! grep -q "qodora-ai-env" "$HOME/.bashrc" 2>/dev/null; then
  {
    echo ""
    echo "# >>> qodora-ai-env >>>"
    echo "export PATH=\"\$HOME/.local/bin:\$HOME/.cargo/bin:\$PATH\""
    echo "export AI_ENV_HOME=\"$AI_HOME\""
    echo "export AI_WORKSPACE=\"$WORKSPACE\""
    echo "alias ai-on='source \"$AI_HOME/venv/bin/activate\"'"
    echo "# <<< qodora-ai-env <<<"
  } >> "$HOME/.bashrc"
fi
log "Doctor check"
[ "$DRY" = 1 ] || bash scripts/doctor.sh || true
echo ""
echo "============================================================"
echo " Qodora AI Environment ready (by Shiboshree Roy)"
echo "   ai doctor | ai dataset book.pdf | ai train --data train.jsonl"
echo "   ai test --model outputs/my-model --name Dark_GPT"
echo "   ai chat --model outputs/my-model | ai notebook"
echo " Workspace: $WORKSPACE  Venv: $AI_HOME/venv"
echo " Open a new terminal, then run: ai doctor"
echo "============================================================"
