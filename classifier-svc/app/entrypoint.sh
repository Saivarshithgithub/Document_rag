#!/bin/bash
# Classifier training job entrypoint.
# Runs as a Kubernetes CronJob in the document-rag namespace.
#
# Expected env vars (set via Helm values / CronJob spec):
#   OLLAMA_MODEL       Ollama model to use for generation (default: phi3)
#   PDF_INPUT_DIR      Directory to scan for input PDFs  (default: /data/pdfs)
#   CACHE_PATH         Path to the accumulative cache file (default: /data/cache/dataset_cache.json)
#   MODEL_OUTPUT_PATH  Where to write the trained .joblib  (default: /models/greeting_classifier.joblib)
#
set -e

MODEL="${OLLAMA_MODEL:-phi3}"

# ── 1. Start Ollama ──────────────────────────────────────────────────────────
ollama serve &
OLLAMA_PID=$!

echo "Waiting for Ollama to be ready..."
MAX_WAIT=120
elapsed=0
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
    if [ "$elapsed" -ge "$MAX_WAIT" ]; then
        echo "ERROR: Ollama did not become ready after ${MAX_WAIT}s." >&2
        kill "$OLLAMA_PID" 2>/dev/null || true
        exit 1
    fi
    sleep 1
    elapsed=$((elapsed + 1))
done
echo "Ollama is ready."

# ── 2. Verify model - bounded end-to-end inference check ────────────────────
# Two-step verify, both fail-fast at entrypoint (better than discovering a broken
# bake mid-training in the air-gapped CronJob).
#
# 2a. /api/show - metadata-only check, "is the model registered with Ollama?"
#     curl -sf -X POST http://localhost:11434/api/show -d '{"name":"phi3"}'
#       - Returns model metadata (size, parameters, license, modelfile)
#       - Does NOT load weights into memory
#       - Does NOT run inference
#       - Latency: ~5ms
#       - Catches: bake-step failure (ollama pull silently failed at image build),
#                  corrupt/deleted model files under /root/.ollama/models/.
#
# 2b. /api/chat with num_predict=1 - real inference, "does the model actually work?"
#     curl -sf -X POST http://localhost:11434/api/chat -d '{
#       "model":"phi3","messages":[{"role":"user","content":"hi"}],
#       "stream":false,"options":{"num_predict":1,"temperature":0}}'
#       - Loads weights into memory (first call triggers the load)
#       - Runs real inference (one token, deterministic)
#       - Latency: 1-15s on CPU (model load + 1 token)
#       - Bounded by --max-time 300: fails LOUDLY instead of silently hanging
#       - Also warms the model so Python's first /api/chat is cheap
#       - Catches: corrupt weights, OOM during load, quantization mismatch,
#                  inference engine crash.
#
# CRITICAL: num_predict=1 is mandatory. An empty prompt with no cap makes phi3
# generate filler indefinitely (multi-minute hang on CPU - observed).
echo "Verifying model: ${MODEL}"

if ! curl -sf -X POST http://localhost:11434/api/show \
    -H "Content-Type: application/json" \
    -d "{\"name\":\"${MODEL}\"}" \
    > /dev/null 2>&1; then
    echo "ERROR: Model '${MODEL}' not registered with Ollama (bake step failed?)." >&2
    kill "$OLLAMA_PID" 2>/dev/null || true
    exit 1
fi

echo "Warming model (bounded 1-token inference)..."
if ! curl -sf --max-time 300 -X POST http://localhost:11434/api/chat \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false,\"options\":{\"num_predict\":1,\"temperature\":0}}" \
    > /dev/null 2>&1; then
    echo "ERROR: Model '${MODEL}' inference failed within 300s - likely OOM or corrupt blob." >&2
    kill "$OLLAMA_PID" 2>/dev/null || true
    exit 1
fi
echo "Model ready."

# ── 3. Ensure output directories exist on the PVC ────────────────────────────
mkdir -p "$(dirname "${CACHE_PATH:-/data/cache/dataset_cache.json}")"
mkdir -p "$(dirname "${MODEL_OUTPUT_PATH:-/models/greeting_classifier.joblib}")"

# ── 4. Run accumulative training ─────────────────────────────────────────────
echo "Starting classifier training..."
python3 /app/classifier_train.py
echo "Training complete."

# ── 5. Shutdown Ollama ────────────────────────────────────────────────────────
kill "$OLLAMA_PID" 2>/dev/null || true
wait "$OLLAMA_PID" 2>/dev/null || true
echo "Done."
