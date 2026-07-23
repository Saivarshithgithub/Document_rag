FROM ollama/ollama:latest

# Install Python, venv, pip, and curl
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY app/requirements.txt .
RUN python3 -m venv /app/venv && \
    /app/venv/bin/pip install --no-cache-dir -r requirements.txt

# Copy application code and entrypoint
COPY app/ .
RUN chmod +x entrypoint.sh

ENV PATH="/app/venv/bin:$PATH"
ENV OLLAMA_MODELS=/root/.ollama/models
ENV OLLAMA_NO_CLOUD=true
ENV OLLAMA_NOPRUNE=true

ARG OLLAMA_MODEL=qwen2.5:3b
ENV OLLAMA_MODEL=${OLLAMA_MODEL}

# Bake model at build time for air-gapped deployment
RUN bash -c '\
    ollama serve & \
    OLLAMA_PID=$! && \
    until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do sleep 1; done && \
    ollama pull '"${OLLAMA_MODEL}"'; \
    PULL_STATUS=$?; \
    kill $OLLAMA_PID; \
    wait $OLLAMA_PID 2>/dev/null; \
    exit $PULL_STATUS'

EXPOSE 8000

ENTRYPOINT ["./entrypoint.sh"]
