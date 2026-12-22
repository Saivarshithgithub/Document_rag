# inference-svc

A lightweight FastAPI wrapper around [Ollama](https://ollama.com) that provides LLM inference for the Document RAG AI chatbot stack. This service sits at the bottom of the RAG pipeline: it receives a fully-assembled message array from an upstream orchestrator and returns a generated response. It owns no business logic, no retrieval, and no prompt construction.

---

## How it fits in the stack

```mermaid
flowchart LR
    User([User]) --> Frontend["Open WebUI<br/>frontend-svc"]
    Frontend -->|"OpenAI-compatible request"| Adapter["Adapter<br/>frontend-svc-adapter :8001"]
    Adapter -->|"POST /api/v1/chat"| Orchestrator["orchestrator-svc"]
    Orchestrator -->|"pre-built messages array"| Inference["inference-svc"]
    Inference -->|"api/chat"| Ollama["Ollama"]

    subgraph this["this service"]
        Inference
        Ollama
    end

    classDef inference fill:#4a90d9,color:#fff,stroke:#2c5f8a,stroke-width:2px;
    classDef ollama fill:#5a9e6f,color:#fff,stroke:#3b6b4a,stroke-width:2px;
    class Inference inference;
    class Ollama ollama;
```

The orchestrator is the sole caller. It sends a pre-built `messages` array; this service forwards it to Ollama and returns the answer.

---

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/generate` | Run inference. Accepts a messages array, returns answer and model name. |
| `GET` | `/health` | Liveness/readiness probe. Checks Ollama reachability. |
| `GET` | `/` | Root ping. Returns `{"status": "ok", "service": "inference-svc"}`. |

### POST /api/v1/generate

**Request**
```json
{
  "messages": [
    { "role": "system",    "content": "You are a helpful assistant." },
    { "role": "user",      "content": "What is the capital of France?" }
  ]
}
```

**Response**
```json
{
  "answer": "The capital of France is Paris.",
  "model": "qwen2.5:3b"
}
```

**Error responses**

| Status | Meaning |
|---|---|
| `504` | Ollama did not respond within the configured timeout |
| `503` | Ollama process is unreachable |
| `502` | Ollama returned an HTTP error |

### GET /health

Returns `"status": "ok"` when Ollama is reachable and the model is loaded, `"status": "degraded"` (HTTP 503) when not.

```json
{ "status": "ok", "service": "inference-svc", "ollama": "ok" }
```

---

## Configuration

All settings are read from environment variables (or a `.env` file for local dev).

| Environment Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Model to use for inference |
| `OLLAMA_TIMEOUT_SECONDS` | `600` | Per-request inference timeout in seconds |
| `OLLAMA_NUM_PARALLEL` | `3` | Max concurrent Ollama requests (consumed by the Ollama runtime process, not the FastAPI app) |
| `DEBUG` | `false` | Enable debug mode |

In Kubernetes, these are injected via the Helm chart (`helm/values.yaml`).

---

## Changing the model

The model name must be consistent across **two independent steps**:

**1. Build time:** bakes the model weights into the Docker image:
```bash
docker build \
  --build-arg OLLAMA_MODEL=llama3.2:3b \
  -t document-rag/inference-svc:latest \
  -f inference-svc/Dockerfile inference-svc/
```

**2. Deploy time:** tells the running service which model to use. Edit `helm/values.yaml`:
```yaml
app:
  ollamaModel: "llama3.2:3b"
```

Both values must match. If they diverge, the service will request a model that is not present in the image.

The default model is `qwen2.5:3b`. If no `--build-arg` is passed, the Dockerfile falls back to it automatically.

---

## Local development

### Prerequisites
- Docker
- Python 3.11+
- Ollama running locally (`ollama serve`)

### Run locally without Docker

```bash
cd inference-svc/app
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Pull the model first
ollama pull qwen2.5:3b

# Start the service
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Build and run with Docker

```bash
# From repo root
docker build -t document-rag/inference-svc:latest -f inference-svc/Dockerfile inference-svc/
docker run -p 8000:8000 document-rag/inference-svc:latest
```

The container starts Ollama internally, pre-warms the model, then starts the FastAPI server. Port 8000 is the only exposed interface.

---

## Deployment (Kubernetes + Helm)

### Build for minikube

The Helm chart uses `image.repository: document-rag/inference-svc` with `pullPolicy: Never`, which means Kubernetes looks for the image in the local Docker daemon, not a remote registry. The image **must** be built inside the minikube Docker context and tagged with the `document-rag/` prefix to match.

```bash
# Point Docker CLI at minikube's daemon
eval $(minikube docker-env)

# Build: tag must match image.repository + image.tag in values.yaml
docker build -t document-rag/inference-svc:latest -f inference-svc/Dockerfile inference-svc/

# Verify the image is visible to minikube
docker images | grep inference-svc
```

> If the image is built outside the minikube context (e.g., in your host Docker daemon) or tagged as `inference-svc:latest` without the `document-rag/` prefix, pods will fail with `ImagePullBackOff`.

```bash
# First deploy
helm install inference-svc ./inference-svc/helm -n document-rag

# Upgrade
helm upgrade inference-svc ./inference-svc/helm -n document-rag
```

### Key Helm values (`helm/values.yaml`)

| Value | Default | Description |
|---|---|---|
| `replicaCount` | `2` | Number of pod replicas |
| `image.repository` | `document-rag/inference-svc` | Image to deploy |
| `image.tag` | `latest` | Image tag |
| `image.pullPolicy` | `Never` | `Never` for minikube local images; use `IfNotPresent` for a real registry |
| `app.ollamaModel` | `qwen2.5:3b` | Model name (must match the baked image) |
| `app.ollamaTimeoutSeconds` | `600` | Inference timeout |
| `app.ollamaNumParallel` | `3` | Concurrent requests Ollama will handle |
| `persistence.enabled` | `false` | PVC for model storage; not needed when model is baked into image |
| `resources.requests` | `1 CPU / 4Gi` | Kubernetes resource requests |
| `resources.limits` | `4 CPU / 16Gi` | Kubernetes resource limits |

### Health probes

The Deployment uses a **startupProbe** to absorb model load time, allowing liveness and readiness to start with zero initial delay.

| Probe | Path | Initial delay | Period | Notes |
|---|---|---|---|---|
| Startup | `/health` | n/a | 10s | Up to 5 min (failureThreshold: 30) for model load |
| Liveness | `/health` | 0s | 30s | Restarts pod if Ollama dies post-startup |
| Readiness | `/health` | 0s | 10s | Removes pod from Service endpoints if unhealthy |

---

## Testing

No live Ollama instance is required. All tests mock `httpx.AsyncClient` at the module level so the service's HTTP calls to Ollama never leave the process.

### Install test dependencies

```bash
cd inference-svc/app
pip install -r requirements.txt -r tests/requirements.txt
```

### Run the suite

```bash
cd inference-svc/app
pytest tests/
```

### What is covered

| File | Surface tested |
|---|---|
| `tests/test_routes.py` | `POST /api/v1/generate`: happy path, all error translations, input validation, payload contract, malformed Ollama responses |
| `tests/test_health.py` | `GET /health` and `GET /`: Ollama reachable/unreachable, model missing, invalid JSON, timeout |

---

## Project structure

```
inference-svc/
├── app/
│   ├── api/
│   │   └── routes.py              # POST /generate, error translation
│   ├── config/
│   │   └── __init__.py            # Pydantic settings, env var bindings
│   ├── tests/
│   │   ├── conftest.py            # Shared fixtures, mock helpers, sys.path setup
│   │   ├── test_routes.py         # Tests for POST /api/v1/generate
│   │   ├── test_health.py         # Tests for GET /health and GET /
│   │   └── requirements.txt       # Test-only dependencies (pytest)
│   ├── main.py                    # FastAPI app, /health endpoint
│   ├── logger.py                  # Centralised logging config, get_logger()
│   ├── entrypoint.sh              # Container startup: Ollama → pre-warm → uvicorn
│   └── requirements.txt           # Production dependencies
├── helm/
│   ├── Chart.yaml
│   ├── values.yaml
│   └── templates/
│       ├── deployment.yaml
│       ├── service.yaml
│       ├── pvc.yaml
│       ├── _helpers.tpl
│       └── tests/
│           └── test-connection.yaml   # Helm test hook
├── .dockerignore                  # Excludes tests/ and test deps from image
└── Dockerfile                     # ollama/ollama base + Python venv + model bake
```

---
