#!/bin/bash
set -e

# Start Ollama server in the background
ollama serve &
OLLAMA_PID=$!

# Wait until Ollama is ready, with a hard timeout
echo "Waiting for Ollama to be ready..."
MAX_WAIT=120
elapsed=0
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
    if [ "$elapsed" -ge "$MAX_WAIT" ]; then
        echo "ERROR: Ollama did not become ready after ${MAX_WAIT}s. Exiting." >&2
        kill "$OLLAMA_PID" 2>/dev/null || true
        exit 1
    fi
    sleep 1
    elapsed=$((elapsed + 1))
done
echo "Ollama is ready."

# Pre-load the model using /api/chat — same endpoint used at inference time
MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"
echo "Pre-loading model: ${MODEL}"
if curl -sf -X POST http://localhost:11434/api/chat \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"\"}],\"stream\":false}" \
    > /dev/null 2>&1; then
    echo "Model loaded."
else
    echo "ERROR: Model warm-up failed — '${MODEL}' may not be baked into this image. Exiting." >&2
    kill "$OLLAMA_PID" 2>/dev/null || true
    exit 1
fi

# Start the FastAPI wrapper
exec uvicorn main:app --host 0.0.0.0 --port 8000
