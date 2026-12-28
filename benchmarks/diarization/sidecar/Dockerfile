FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install torch/torchaudio from the selected wheel index first (cu128 supports
# Blackwell RTX 50-series sm_120 as well as Ampere/Ada/Hopper; override with
# https://download.pytorch.org/whl/cpu for CPU-only benchmarking).
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" torch torchaudio && \
    pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PRELOAD_MODEL=true

COPY diarizer.py server.py ./

EXPOSE 8770

HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=60s \
    CMD curl -sf http://127.0.0.1:8770/health || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8770"]
