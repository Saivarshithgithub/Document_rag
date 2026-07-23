FROM ollama/ollama:latest

# Install Python, venv, pip, and curl
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the full application tree (PDFs come from the PVC at runtime, never the image).
# .dockerignore excludes caches, venvs, and the local training artifacts.
COPY app/ .

# Install Python dependencies and remove the requirements file from the image.
RUN python3 -m venv /app/venv && \
    /app/venv/bin/pip install --no-cache-dir -r requirements.txt && \
    rm requirements.txt

RUN chmod +x entrypoint.sh

ENV PATH="/app/venv/bin:$PATH"
ENV OLLAMA_MODELS=/root/.ollama/models
ENV OLLAMA_NO_CLOUD=true
ENV OLLAMA_NOPRUNE=true

ARG OLLAMA_MODEL=phi3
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

ENTRYPOINT ["./entrypoint.sh"]
