# Qodora AI Environment - Docker (by Shiboshree Roy)
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive AI_ENV_HOME=/opt/ai-env AI_WORKSPACE=/workspace
RUN apt-get update && apt-get install -y python3 python3-venv python3-pip git curl \
    build-essential cmake ffmpeg tesseract-ocr tesseract-ocr-ben jq unzip \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/qodora-ai-env
COPY . .
RUN chmod +x install.sh ai scripts/*.sh \
    && python3 -m venv /opt/ai-env/venv \
    && /opt/ai-env/venv/bin/pip install --upgrade pip \
    && /opt/ai-env/venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu124 \
    && /opt/ai-env/venv/bin/pip install -r requirements.txt \
    && cp ai /usr/local/bin/ai && chmod +x /usr/local/bin/ai \
    && mkdir -p /workspace/datasets /workspace/models /workspace/notebooks /workspace/outputs
ENV PATH="/opt/ai-env/venv/bin:$PATH" QODORA_AI_REPO=/opt/qodora-ai-env
WORKDIR /workspace
CMD ["bash"]
