# Document RAG

Document RAG is a localized AI chatbot for product documentation. It provides CLI commands and web settings guidance by reasoning over Release Guides, Admin Guides, CLI Reference Guides, and other product documentation — eliminating the need for customers to manually search through them.

## Architecture

Document RAG is built as a set of microservices following a RAG (Retrieval-Augmented Generation) pattern:

```
Frontend (Open WebUI)
        │
        ▼
 orchestrator-svc   ──►  embedding-svc  ──►  qdrant-svc (Vector DB)
        │
        ├──►  inference-engine (Ollama LLM)
        │
        └──►  postgresql-svc (Chat History)
```

## Services

| Service | Description | Port |
|---|---|---|
| `qdrant-svc` | Qdrant vector database — stores document embeddings | 6333 |
| `embedding-svc` | Parses and chunks documents, creates embeddings, serves context for queries | 8000 |
| `orchestrator-svc` | Core orchestration layer — routes requests between all services | 8001 |
| `postgresql-svc` | PostgreSQL database — stores per-user chat history | 5432 |
| `inference-engine` | Ollama-based LLM inference server | 11434 |
| `frontend-svc` | Open WebUI — browser-based chat interface | 8080 |
| `document-rag-deploy` | Parent Helm umbrella chart for one-shot deployment | — |

## Repository Structure

```
document_rag/
├── qdrant-svc/
│   ├── Dockerfile
│   ├── helm/
│   │   ├── Chart.yaml
│   │   ├── values.yaml
│   │   └── templates/          # deployment, service, pvc, snapshot-job
├── embedding-svc/
│   ├── Dockerfile
│   ├── app/                    # FastAPI app (config, api, tests)
│   └── helm/
│       └── templates/          # deployment, service, configmap, cronjob
├── orchestrator-svc/
│   ├── Dockerfile
│   ├── app/                    # FastAPI app (config, api, tests)
│   └── helm/
│       └── templates/          # deployment, service, configmap
├── postgresql-svc/
│   ├── Dockerfile
│   └── helm/
│       └── templates/          # deployment, service, pvc, secret
├── inference-engine/
│   ├── Dockerfile
│   └── helm/
│       └── templates/          # deployment, service, pvc (GPU-optional)
├── frontend-svc/
│   ├── Dockerfile
│   └── helm/
│       └── templates/          # deployment, service, ingress, configmap
└── document-rag-deploy/
    └── helm/                   # umbrella chart with all services as dependencies
```

## Prerequisites

- Kubernetes 1.25+
- Helm 3.x
- Docker
- Python 3.11+ (for local development of `embedding-svc` and `orchestrator-svc`)

## Deployment

### Full stack (via umbrella chart)

```bash
cd document-rag-deploy/helm
helm dependency build
helm install document-rag . -f values.yaml
```

### Individual service

```bash
cd <service>/helm
helm install <service> . -f values.yaml
```

### GPU support for inference-engine

Set `gpu.enabled=true` in `inference-engine/helm/values.yaml` to enable GPU resource requests on the Ollama deployment.

## Local Development

Each Python service (`embedding-svc`, `orchestrator-svc`) has a standard layout:

```
app/
├── main.py           # FastAPI entrypoint
├── requirements.txt
├── config/           # Settings via pydantic-settings
├── api/              # Route definitions
└── tests/
```

```bash
cd <service>/app
pip install -r requirements.txt
uvicorn main:app --reload
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 Gundelly Saivarshith
