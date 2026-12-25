#!/usr/bin/env bash
# ai update - pull repo + upgrade AI libraries
set -euo pipefail
REPO_DIR="${QODORA_AI_REPO:-$HOME/qodora-ai-env}"
AI_HOME="${AI_ENV_HOME:-$HOME/ai-env}"
[ -d "$REPO_DIR/.git" ] && git -C "$REPO_DIR" pull --ff-only
"$AI_HOME/venv/bin/python" -m pip install --upgrade -r "$REPO_DIR/requirements.txt"
command -v rustup >/dev/null && rustup update stable || true
bash "$REPO_DIR/scripts/doctor.sh"
