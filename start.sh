#!/usr/bin/env bash
# Arranque en el contenedor: Ollama en segundo plano + interfaz Gradio.
set -uo pipefail

mkdir -p "${STORAGE_DIR:-/app/storage}/logs"
ollama serve > "${STORAGE_DIR:-/app/storage}/logs/ollama.log" 2>&1 &

echo "Esperando a Ollama..."
for i in $(seq 1 60); do
  curl -sf "${OLLAMA_BASE_URL}/api/tags" > /dev/null && break
  sleep 1
done

# Por si la imagen se construyó sin modelos (p. ej. build sin red)
ollama list | grep -q "${CHAT_MODEL%%:*}" || ollama pull "${CHAT_MODEL}"
ollama list | grep -q "${EMBED_MODEL%%:*}" || ollama pull "${EMBED_MODEL}"

# Precarga del modelo en RAM para que la primera pregunta no tarde de más
curl -s "${OLLAMA_BASE_URL}/api/generate" -d "{\"model\":\"${CHAT_MODEL}\",\"keep_alive\":-1}" > /dev/null || true

exec python app.py
