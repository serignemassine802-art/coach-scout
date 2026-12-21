# Imagen única: Ollama + agente (Gradio) — pensada para Hugging Face Spaces (CPU gratuita)
FROM ollama/ollama:latest

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN python3 -m venv /opt/venv

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ARG CHAT_MODEL=qwen2.5:3b
ARG EMBED_MODEL=nomic-embed-text
ENV CHAT_MODEL=${CHAT_MODEL} \
    EMBED_MODEL=${EMBED_MODEL} \
    HOME=/app \
    OLLAMA_MODELS=/app/ollama-models \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_BASE_URL=http://127.0.0.1:11434 \
    OLLAMA_KEEP_ALIVE=-1 \
    STORAGE_DIR=/app/storage \
    GRADIO_ANALYTICS_ENABLED=False \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# 1) Descarga de modelos en una capa propia (no se repite al cambiar el código)
RUN ollama serve > /tmp/ollama.log 2>&1 & \
    for i in $(seq 1 30); do ollama list > /dev/null 2>&1 && break; sleep 1; done; \
    ollama pull "${CHAT_MODEL}" && ollama pull "${EMBED_MODEL}"

# 2) Código + índice RAG precalculado
COPY . .
RUN ollama serve > /tmp/ollama.log 2>&1 & \
    for i in $(seq 1 30); do ollama list > /dev/null 2>&1 && break; sleep 1; done; \
    python scripts/ingest.py

# Hugging Face Spaces ejecuta el contenedor con el UID 1000
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh && chown -R 1000:1000 /app
USER 1000

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD curl -sf http://127.0.0.1:7860/ > /dev/null || exit 1
ENTRYPOINT []
CMD ["./start.sh"]
