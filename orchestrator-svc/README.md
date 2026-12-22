# orchestrator-svc

The central coordinator of the Document RAG AI chatbot stack. orchestrator-svc is a stateless service responsible for LLM orchestration and inter-service communication: it inspects every incoming query, applies routing logic, retrieves relevant knowledge base (KB) chunks via embedding-svc, assembles the full prompt and message context, and delegates inference to inference-svc. It is the only service that reasons about the user's intent, chat history, and KB results; inference-svc and embedding-svc are pure downstream functions that it coordinates.

---

## How it fits in the stack

```mermaid
flowchart LR
    User([User]) --> Frontend["frontend-svc"]
    Frontend --> Adapter["Adapter<br/>frontend-svc-adapter :8001"]
    Adapter --> Orchestrator["orchestrator-svc"]
    Orchestrator -->|"POST /api/v1/search-knowledge-base"| Embedding["embedding-svc"]
    Embedding --> Qdrant["qdrant-svc"]
    Orchestrator -->|"POST /api/v1/generate"| Inference["inference-svc"]
    Classifier["classifier-svc (CronJob)"] <-->|"reads PDFs, writes model"| PVC[("classifier-data-pvc")]
    PVC -->|"poll + reload (~10 s)"| Orchestrator

    subgraph this["this service"]
        Orchestrator
    end

    classDef orchestrator fill:#4a90d9,color:#fff,stroke:#2c5f8a,stroke-width:2px;
    classDef embedding fill:#7b68ee,color:#fff,stroke:#5a4fcf,stroke-width:2px;
    classDef inference fill:#5a9e6f,color:#fff,stroke:#3b6b4a,stroke-width:2px;
    class Orchestrator orchestrator;
    class Embedding embedding;
    class Inference inference;
```

All routing intelligence lives here: greeting-family intents (greeting / thanks / farewell / how_are_you / identity) are caught before touching the KB (knowledge base) and answered with canned responses, meta-conversational queries with chat history are answered from history alone, and genuine knowledge queries go through retrieval, deduplication, and context assembly before inference is called. Downstream services (embedding-svc and inference-svc) are stateless from the orchestrator's perspective; all session state and routing decisions belong here.

Intent classification uses a trained multi-class ML model (TF-IDF + Logistic Regression, 7 labels: `greeting / thanks / farewell / how_are_you / identity / meta_conversational / task`) produced by classifier-svc and loaded at startup from a shared PVC. An in-process polling watcher checks the model file every ~10 seconds (configurable) and atomically reloads the in-memory model when classifier-svc writes a fresh artifact - no pod restart, no dropped requests. The model is never called over the network - it runs in-process. If the model file is absent, or the prediction falls below the configured confidence floor, the orchestrator routes the prompt as a `task` (safe failure mode - queries reach KB search rather than being silently absorbed by a canned response).

---

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/chat` | Route and respond to a user query. |
| `GET` | `/api/v1/health` | Composite health probe. Checks `inference-svc` and `embedding-svc`. |
| `GET` | `/` | Root ping. Returns `{"status": "ok", "service": "orchestrator-svc"}`. |

### POST /api/v1/chat

**Request**
```json
{
  "prompt": "How do I revoke a user license?",
  "chat_history": [
    { "role": "user",      "content": "Show me the license manager." },
    { "role": "assistant", "content": "Here is the license manager..." }
  ],
  "user_id": "u-123",
  "chat_id": "c-456",
  "task_type": "USER_CHAT"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `prompt` | `string` | Yes | Non-empty user query. |
| `chat_history` | `ChatMessage[]` | No | Prior turns in `role`/`content` format. Defaults to `[]`. |
| `user_id` | `string` | No | Caller identifier for logging. |
| `chat_id` | `string` | No | Session identifier for logging. |
| `task_type` | `string` | No | `USER_CHAT` (default), `SYSTEM_TITLE_GENERATION`, or `SYSTEM_FOLLOWUP_GENERATION`. |

**Response**
```json
{ "answer": "To revoke a license, navigate to Settings → Licenses and click Revoke." }
```

**System task types**

System tasks (`SYSTEM_TITLE_GENERATION`, `SYSTEM_FOLLOWUP_GENERATION`) skip KB (knowledge base) lookup and history entirely. They use a dedicated system prompt optimised for short, structured JSON output and are intended for internal UI automation, not user-facing chat.

**Routing decision tree**

```
1. task_type is a system task              → inference (no KB, no history)
2. intent classified by multi-class ML model (loaded from classifier-data-pvc)
   a. greeting / thanks / farewell /
      how_are_you / identity               → canned response (no KB, no inference)
   b. meta_conversational + history present → inference (history only, no KB)
   c. task / LOW CONF (<0.45) / model absent → fall through to step 3
3. KB search
   a. no results + no history              → refuse ("I don't know...")
   b. no results + history                 → inference (history only)
   c. results found                        → RAG inference (KB context + last N history turns)
```

**Error responses**

| Status | Meaning |
|---|---|
| `422` | Missing or empty `prompt` |
| `504` | Downstream service (embedding or inference) timed out |
| `503` | Downstream service is unreachable |
| `502` | Downstream service returned an HTTP error |
| `500` | Unexpected internal error |

### GET /health

Returns `"status": "ok"` (HTTP 200) when both downstream services are reachable, `"status": "degraded"` (HTTP 503) otherwise.

```json
{
  "status": "ok",
  "service": "orchestrator-svc",
  "inference": "ok",
  "embedding": "ok"
}
```

---

## Configuration

All settings are read from environment variables (or a `.env` file for local dev).

| Environment Variable | Default | Description |
|---|---|---|
| `EMBEDDING_SVC_HOST` | `embedding-svc` | Hostname of the embedding service |
| `EMBEDDING_SVC_PORT` | `8000` | Port of the embedding service |
| `EMBEDDING_TIMEOUT_SECONDS` | `30` | Per-request timeout for knowledge base (KB) search |
| `SEARCH_PATH` | `/api/v1/search-knowledge-base` | Embedding service search endpoint |
| `KNOWLEDGE_BASE_TOP_K` | `3` | Number of KB chunks to include in RAG context |
| `MIN_RELEVANCE_SCORE` | `0.60` | Minimum dense similarity threshold passed to KB search |
| `INFERENCE_SVC_HOST` | `inference-svc` | Hostname of the inference service |
| `INFERENCE_SVC_PORT` | `8000` | Port of the inference service |
| `INFERENCE_SVC_GENERATE_PATH` | `/api/v1/generate` | Inference service generate endpoint |
| `INFERENCE_TIMEOUT_SECONDS` | `600` | Per-request timeout for LLM inference |
| `RAG_HISTORY_TURNS` | `1` | Prior turns included in RAG-mode prompts |
| `HISTORY_ONLY_MAX_TURNS` | `10` | Max turns included in history-only paths |
| `LOG_LEVEL` | `INFO` | Python log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `CLASSIFIER_MODEL_PATH` | `/models/greeting_classifier.joblib` | Path to the trained multi-class intent classifier (loaded from `classifier-data-pvc` at startup, auto-reloaded on file change) |
| `CLASSIFIER_CONFIDENCE_THRESHOLD` | `0.45` | Per-prediction confidence floor; below this is treated as task (routes to KB search). Lower than a binary classifier since 7-way probability mass splits more thinly. |
| `CLASSIFIER_RELOAD_INTERVAL_SECONDS` | `10` | How often the in-process reload watcher polls `CLASSIFIER_MODEL_PATH` for a new artifact. On change, the model is atomically swapped without a pod restart. |

In Kubernetes, these are injected via the Helm chart (`helm/values.yaml`).

> **Dependency**: orchestrator-svc mounts `classifier-data-pvc` (created by the classifier-svc Helm chart) at `/models`. Deploy classifier-svc first; once the CronJob writes a model, orchestrator-svc picks it up automatically (within the reload interval) without a manual restart.

---

## Local development

### Prerequisites
- Python 3.12+
- A running instance of embedding-svc and inference-svc (or mocked via env vars pointing to stubs)
- `greeting_classifier.joblib` produced by classifier-svc (or set `CLASSIFIER_MODEL_PATH` to a local copy for dev)

### Run locally without Docker

```bash
cd orchestrator-svc/app
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: point at local service instances
export EMBEDDING_SVC_HOST=localhost
export INFERENCE_SVC_HOST=localhost

# Optional: point at a local copy of the trained model
export CLASSIFIER_MODEL_PATH=/path/to/greeting_classifier.joblib

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Build and run with Docker

```bash
# From repo root
docker build -t document-rag/orchestrator-svc:latest -f orchestrator-svc/Dockerfile orchestrator-svc/
docker run -p 8000:8000 document-rag/orchestrator-svc:latest
```

---

## Deployment (Kubernetes + Helm)

### Build for minikube

The Helm chart uses `image.repository: document-rag/orchestrator-svc` with `pullPolicy: Never`, meaning Kubernetes pulls the image from the local minikube Docker daemon, not a remote registry. Build inside the minikube context:

```bash
# Point Docker CLI at minikube's daemon
eval $(minikube docker-env)

# Build: tag must match image.repository + image.tag in values.yaml
docker build -t document-rag/orchestrator-svc:latest -f orchestrator-svc/Dockerfile orchestrator-svc/

# Verify the image is visible to minikube
docker images | grep orchestrator-svc
```

```bash
# First deploy
helm install orchestrator-svc ./orchestrator-svc/helm -n document-rag

# Upgrade
helm upgrade orchestrator-svc ./orchestrator-svc/helm -n document-rag
```

### Key Helm values (`helm/values.yaml`)

| Value | Default | Description |
|---|---|---|
| `replicaCount` | `1` | Number of pod replicas |
| `image.repository` | `document-rag/orchestrator-svc` | Image to deploy |
| `image.tag` | `latest` | Image tag |
| `image.pullPolicy` | `Never` | `Never` for minikube local images; use `IfNotPresent` for a real registry |
| `env.knowledgeBaseTopK` | `3` | Knowledge base (KB) chunks per RAG call |
| `env.minRelevanceScore` | `0.60` | Minimum dense similarity threshold |
| `env.inferenceTimeoutSeconds` | `600` | Inference timeout |
| `env.ragHistoryTurns` | `1` | History turns in RAG prompts |
| `env.historyOnlyMaxTurns` | `10` | History cap for non-RAG paths |
| `env.logLevel` | `INFO` | Log verbosity |
| `env.classifierModelPath` | `/models/greeting_classifier.joblib` | Path to multi-class intent classifier on PVC |
| `env.classifierConfidenceThreshold` | `0.45` | Confidence floor; below this routes as task |
| `env.classifierReloadIntervalSeconds` | `10` | Polling interval for the in-process reload watcher; new models on the PVC are picked up within this window |
| `classifier.pvcClaimName` | `classifier-data-pvc` | PVC created by classifier-svc chart |
| `resources.requests` | `250m CPU / 256Mi` | Kubernetes resource requests |
| `resources.limits` | `1 CPU / 1Gi` | Kubernetes resource limits |

### Health probes

| Probe | Path | Initial delay | Period | Notes |
|---|---|---|---|---|
| Liveness | `/` | 20s | 15s | Restarts pod if the app process dies |
| Readiness | `/api/v1/health` | 10s | 5s | Removes pod from Service endpoints if downstream services are unreachable |

---

## Testing

No live downstream services are required. The tests patch `search_knowledge_base` (where `services.kb_retrieval` imports it) and `call_inference` (where `api.routes` imports it) at the function level, which bypasses the tenacity retry decorator and avoids any real HTTP traffic.

### Install test dependencies

```bash
cd orchestrator-svc/app
pip install -r requirements.txt -r tests/requirements.txt
```

### Run the suite

```bash
cd orchestrator-svc/app
pytest tests/
```

### What is covered

| File | Surface tested |
|---|---|
| `tests/test_routes.py` | `POST /api/v1/chat`: all 5 routing branches, error translation (504/503/502/500), input validation, deduplication, history capping, response shape |
| `tests/test_health.py` | `GET /api/v1/health` and `GET /`: both services healthy, inference down, embedding down, both down |
| `tests/test_helpers.py` | Pure helpers: `build_search_query`, `Classifier.classify` (per-class smoke tests), `canned_response_for`, `fetch_and_clean_kb` (dedup/cap/over-fetch), `cap_history`, `is_retryable` |

> **Note**: `Classifier.classify` uses the ML classifier loaded by `Classifier.__init__`. The test module instantiates a `Classifier` with the default settings; if `CLASSIFIER_MODEL_PATH` does not point at a real model file, `classify` returns `"task"` for all inputs (safe-fallback mode) and the per-class assertions will fail. Point `CLASSIFIER_MODEL_PATH` at a local copy of `greeting_classifier.joblib` before running.

---

## Project structure

```
orchestrator-svc/
├── app/
│   ├── api/
│   │   └── routes.py              # POST /chat, routing decision tree
│   ├── config/
│   │   ├── __init__.py            # Empty package marker
│   │   ├── settings.py            # Pydantic Settings, env var bindings
│   │   ├── logger.py              # Centralised logging config, get_logger()
│   │   └── prompts.py             # SYSTEM_PROMPT, HISTORY_ONLY_SYSTEM_PROMPT, SYSTEM_TASK_SYSTEM_PROMPT
│   ├── models/
│   │   ├── __init__.py            # Empty package marker
│   │   └── schemas.py             # UserQuery, ChatMessage, TaskType
│   ├── services/
│   │   ├── __init__.py            # Empty package marker
│   │   ├── classifiers.py         # Multi-class Classifier (TF-IDF + LR, 7 intent labels)
│   │   ├── clients.py             # search_knowledge_base, call_inference, retry policy
│   │   ├── kb_retrieval.py        # fetch_and_clean_kb (over-fetch + dedup + cap)
│   │   ├── prompt_builder.py      # System prompt assembly, message construction, history capping
│   │   └── responses.py           # Canned conversational responses keyed by intent label
│   ├── tests/
│   │   ├── conftest.py            # Shared fixtures, mock helpers, sys.path setup
│   │   ├── test_routes.py         # Tests for POST /api/v1/chat
│   │   ├── test_health.py         # Tests for GET /health and GET /
│   │   ├── test_helpers.py        # Tests for pure helper functions
│   │   └── requirements.txt       # Test-only dependencies (pytest, httpx)
│   ├── main.py                    # FastAPI app, Classifier wiring, /health endpoint, downstream probes
│   └── requirements.txt           # Production dependencies
├── helm/
│   ├── Chart.yaml
│   ├── values.yaml
│   └── templates/
│       ├── deployment.yaml
│       ├── service.yaml
│       ├── configmap.yaml
│       ├── _helpers.tpl
│       └── tests/
│           └── test-connection.yaml   # Helm test hook
├── .dockerignore                  # Excludes tests/ and __pycache__ from image
└── Dockerfile                     # python:3.12-slim, non-root appuser:appgroup
```
