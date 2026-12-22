#  Document RAG AI Frontend Service (`frontend-svc`)

Welcome to the **Document RAG Frontend Service** repository!

This repository contains the user interface and routing logic for the Document RAG AI Chatbot. Instead of building a UI from scratch, we leverage a customized version of **Open WebUI**. To meet our enterprise security and performance standards, we have paired it with a custom **Adapter Service**.

Whether you are here to fix a bug, add a feature, or just deploy the stack locally, this guide will walk you through everything you need to know.

---

##  Architecture Overview

To understand this repository, you need to understand how our two main components talk to each other:

1. **Open WebUI (The Interface):** A deeply customized container based on `ghcr.io/open-webui/open-webui:0.9.2`. We use a Python injection script (`inject_css.py`) during the Docker build to inject custom CSS and JavaScript. This locks down the UI, hides unwanted features (like raw model selection, web search, and notes), and disables file drag-and-drop to enforce our security posture.
2. **The Adapter (The Traffic Cop):** A lightweight, modular FastAPI service. By default, Open WebUI expects to talk directly to an LLM (like Ollama). We configure Open WebUI to talk to our Adapter instead.
* **Why?** Open WebUI frequently fires off background tasks (like generating chat titles and follow-up questions). The Adapter captures these requests, strictly validates the payloads, forwards them to our secure Orchestrator, and sanitizes the AI's response to ensure perfect JSON formatting before passing it back to the UI.



**The Request Flow:**

```mermaid
flowchart LR
    User([User]) --> WebUI["Open WebUI<br/>frontend-svc :8080"]
    WebUI -->|"OpenAI-compatible request"| Adapter["Adapter Service<br/>frontend-svc-adapter :8001"]
    Adapter -->|"POST /api/v1/chat"| Orchestrator["orchestrator-svc :8000"]
    Orchestrator -->|"POST /api/v1/search-knowledge-base"| Embedding["embedding-svc :8000"]
    Embedding -->|"hybrid search (dense + BM25)"| Qdrant["qdrant-svc :6333"]
    Qdrant -.->|"ranked results"| Embedding
    Embedding -.->|"search results"| Orchestrator
    Orchestrator -->|"POST /api/v1/generate"| Inference["inference-svc :8000"]
    Inference -->|"api/chat"| Ollama["local Ollama runtime<br/>localhost:11434"]

    classDef ui fill:#0284c7,color:#fff,stroke:#0369a1,stroke-width:2px;
    classDef adapter fill:#0d9488,color:#fff,stroke:#0f766e,stroke-width:2px;
    classDef orchestrator fill:#2563eb,color:#fff,stroke:#1d4ed8,stroke-width:2px;
    classDef embedding fill:#7c3aed,color:#fff,stroke:#5b21b6,stroke-width:2px;
    classDef qdrant fill:#0891b2,color:#fff,stroke:#0e7490,stroke-width:2px;
    classDef inference fill:#059669,color:#fff,stroke:#047857,stroke-width:2px;
    classDef ollama fill:#5a9e6f,color:#fff,stroke:#3b6b4a,stroke-width:2px;
    class WebUI ui;
    class Adapter adapter;
    class Orchestrator orchestrator;
    class Embedding embedding;
    class Qdrant qdrant;
    class Inference inference;
    class Ollama ollama;
```

---

## 📂 Directory Structure

```text
frontend-svc/
├── adapter/                      # The FastAPI middleware service
│   ├── Dockerfile                # Builds the document-rag/adapter image
│   ├── main.py                   # Application entry point
│   ├── api.py                    # Routing and JSON sanitization logic
│   ├── models.py                 # Pydantic schemas for strict data validation
│   ├── config.py                 # Environment variable configuration
│   ├── logger.py                 # Enterprise structured stdout logging
│   └── requirements.txt
├── helm/                         # Kubernetes deployment manifests
│   ├── templates/
│   │   ├── tests/                # helm test Job hooks (ship with the chart)
│   │   │   ├── _test-helpers.tpl
│   │   │   ├── test-service-health.yaml
│   │   │   ├── test-adapter-models.yaml
│   │   │   └── test-chat-mock.yaml
│   │   └── ...                   # Deployments, Services, ConfigMap, PVC, Ingress
│   ├── Chart.yaml                # Helm chart metadata
│   ├── values.yaml               # Configuration values (ports, image tags, persistence)
│   └── values.schema.json        # JSON Schema — validates values.yaml on install/upgrade
├── open-webui/                   # The UI customization layer
│   ├── Dockerfile                # Builds the document-rag/openwebui image
│   └── inject_css.py             # The script that locks down the UI
└── README.md                     # You are reading this!
```

---

##  Getting Started: Local Build & Deploy

Follow these steps to compile the custom images and deploy the Helm chart to your local Kubernetes cluster (e.g., Minikube).

### Step 1: Build the Custom UI Image

Navigate into the `open-webui` directory and build the image. This step runs the `inject_css.py` script to apply our enterprise branding and security rules.

```bash
cd open-webui
docker build -t document-rag/openwebui:0.9.2 .

```

### Step 2: Build the Adapter Image

Navigate into the `adapter` directory and build the FastAPI service.

```bash
cd ../adapter
docker build -t document-rag/adapter:1.0.0 .

```

### Step 3: Deploy via Helm

Navigate back to the root of the repository and install (or upgrade) the Helm chart into your cluster.

```bash
cd ..
helm upgrade --install frontend-svc ./helm -n <namespace>

```

### Step 4: Run the Test Suite

After deploy, run `helm test` to verify both services are healthy and the adapter request pipeline works end-to-end.

```bash
helm test frontend-svc -n <namespace> --logs

```

Expected output:
```
TEST SUITE: frontend-svc-test-service-health   → Passed
TEST SUITE: frontend-svc-test-adapter-models   → Passed
TEST SUITE: frontend-svc-test-chat-mock        → Passed
```

What each test checks (each Job runs two containers using `alpine:3` with inline logic — all must pass):
- **service-health** — `owui-health` and `adapter-health` each poll `/health` with a retry loop until 200 or timeout
- **adapter-models** — `models-available` checks `/v1/models` returns `object=list` with entries; `models-shape` checks `data[0].id` and `data[0].owned_by`
- **chat-mock** — `chat-reject-empty` verifies empty messages return 400; `chat-success` verifies a valid message returns 200 with content

### Step 5: Access the Application

Once the pods are ready, map the Kubernetes service to your local machine:

```bash
kubectl port-forward svc/frontend-svc 8080:8080 -n <namespace>

```

Open your browser and navigate to **`http://localhost:8080`**.

---

##  Key Engineering Decisions (The "Why")

If you are modifying the code, please keep these design decisions in mind:

* **Strict Version Pinning:** We pin Open WebUI to `0.9.2` in both the Dockerfile and the `Chart.yaml`. Do not use `latest` or `main`. This prevents unexpected upstream UI changes from breaking our CSS/JS injection targets.
* **The `ConfigMap` Lobotomy:** Take a look at `helm/templates/configmap.yaml`. You will see dozens of environment variables set to `"false"`. We intentionally disable Open WebUI's native RAG, audio, image generation, and integrations because those features are handled securely by our own backend Orchestrator.
* **Strict Payload Validation:** The Adapter uses Pydantic schemas (`models.py`) to enforce strict payload requirements from Open WebUI. This prevents malformed requests from crashing the backend routing logic.
* **JSON Sanitization:** Open WebUI frequently requests UI components like Chat Titles and Follow-ups. Because smaller AI models can format JSON inconsistently (e.g., markdown blocks), the Adapter sanitizes these specific tasks through `clean_json_response()` before returning them to the frontend to prevent UI rendering crashes.
* **Stateless Audit Logging:** To support horizontal scaling, the Adapter does *not* write logs to a local file (which would cause file-lock corruption across multiple pods). Instead, it uses a Python `StreamHandler` to output beautifully formatted, structured audit trails directly to `stdout`. This allows enterprise aggregators (like Splunk or Datadog) to safely scrape and persist the logs.

---

##  Troubleshooting & Logs

If something isn't working or you need to view the interaction data, your best friends are the Kubernetes pod logs.

**View Adapter Logs & The Audit Trail:**
Because we utilize cloud-native console logging, the beautifully formatted Audit Trail (showing Timestamps, User IDs, Task Types, and Prompts) is streamed directly to the pod's logs alongside standard application routing logs.

```bash
kubectl logs -l app=frontend-svc-adapter -n <namespace> -f

```

**View Open WebUI Logs:**

```bash
kubectl logs -l app=frontend-svc -n <namespace> -f

```