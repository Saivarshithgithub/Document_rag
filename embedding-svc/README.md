# Document RAG Embedding Service

The Document RAG Embedding Service is a FastAPI-based microservice designed to ingest PDF documents, extract text, generate vector embeddings, and store them in a Qdrant vector database for semantic search and retrieval.

In a broader architectural context, an embedding service acts as the bridge between unstructured human-readable data and machine-interpretable formats. It is generally responsible for translating text into dense, high-dimensional vector representations that mathematically capture semantic meaning, context, and relationships. By mapping text into this vector space, the service serves as a foundational component for advanced downstream operations, including semantic search engines, similarity matching, and Retrieval-Augmented Generation (RAG) pipelines for Large Language Models (LLMs).

---

## System Architecture & Workflow

The service processes documents through an automated data pipeline:

1. **File Ingestion:** A scheduled background process (`DocPullWorker`) monitors a predefined input directory (/data/inputs) for incoming `.pdf` files.
2. **Text Extraction:** Structural text is parsed and extracted from the PDF document pages.
3. **Data Chunking:** The extracted text is divided into fixed-size, overlapping segments (chunks). This ensures the text fits within the token limits of the machine learning model while preserving contextual continuity between segments.
4. **Vectorization:** Each text chunk is passed through the embedding model, which generates a dense numerical representation (a 768-dimensional vector).
5. **Database Storage:** The generated vectors, along with payload metadata (original text, chunk index, and source filename), are upserted into the Qdrant database.
6. **Archiving:** Successfully processed files are moved to a processed directory (data/processed) to prevent redundant execution.

---

## Technology Stack

| Component | Technology | Description |
|---|---|---|
| API Framework | FastAPI (v0.111.0) | High-performance asynchronous REST API framework running on Uvicorn. |
| Document Parser | `pypdf` (v6.10.2) | Python library utilized for reading and extracting raw text from PDF files. |
| Embedding Model | `nomic-ai/nomic-embed-text-v1.5` | High-performance, open-weights text embedding model generating 768-dimensional dense vectors. |
| ML Inference | `sentence-transformers` and `PyTorch` | Framework for executing the embedding model. CPU execution is capped at 2 threads (`torch.set_num_threads(2)`) to optimize resource allocation. |
| Vector Database | Qdrant (`qdrant-client`) | Remote vector database where dense vectors use cosine distance, sparse vectors use BM25, and Reciprocal Rank Fusion (RRF) combines both retrieval branches for hybrid search. |

---

## API Reference

The service exposes the following REST endpoints:

**`GET /api/v1/health`**:
Liveness and readiness probe endpoint.
* **Response:** `{"status": "ok", "service": "embedding-svc"}`


**`POST /api/v1/search-knowledge-base`**:
Performs a vector similarity search against the Qdrant knowledge base. Encodes the provided query text into an embedding and returns the closest matching document chunks. Designed to be called by the orchestrator service.
* **Payload:**
  ```json
  {
    "text": "What is semantic vector search?",
    "top_k": 3,
    "min_score": 0.0
  }
  ```
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `text` | `string` | Yes | — | The plain text query to search for. |
  | `top_k` | `integer` | No | `3` | Maximum number of results to return. |
  | `min_score` | `float` | No | `0.0` | Minimum dense-branch similarity score; sparse results are unfiltered and fused with RRF. |

* **Response:**
  ```json
  {
    "status": "success",
    "results": [
      {
        "score": 0.91,
        "metadata": {
          "text": "Matching text snippet...",
          "file_source": "document.pdf",
          "chunk_index": 4,
          "chunk_strategy": "fixed"
        }
      }
    ]
  }
  ```

---

## Environment Configuration

System behavior is controlled via environment variables (managed by Pydantic Settings). 

| Variable | Default Value | Description |
|---|---|---|
| `APP_NAME` | `embedding-svc` | Service identifier. |
| `DEBUG` | `false` | Enable debug mode. |
| `INPUT_PATH` | `/data/inputs` | Absolute path for incoming PDF ingestion. |
| `PROCESSED_PATH` | `/data/processed` | Absolute path for archived/processed PDFs. |
| `QDRANT_HOST` | `qdrant-svc` | Hostname/IP of the Qdrant database service. |
| `QDRANT_PORT` | `6333` | REST API port for Qdrant. |
| `QDRANT_COLLECTION` | `document_rag_docs` | Qdrant collection storing document chunks. |
| `QDRANT__SERVICE__API_KEY` | `None` | Authentication key for secure Qdrant clusters. |
| `QDRANT_VECTOR_SIZE` | `768` | Dense vector dimension. |
| `QDRANT_VECTOR_DISTANCE` | `cosine` | Distance metric for the dense vector index. |
| `QDRANT_DENSE_VECTOR_NAME` | `dense` | Named dense vector in the Qdrant collection. |
| `QDRANT_SPARSE_VECTOR_NAME` | `bm25` | Named sparse vector in the Qdrant collection. |
| `QDRANT_ALLOW_RECREATE` | `false` | Allow destructive recreation of a legacy collection. |
| `EMBEDDING_MODEL` | `nomic-ai/nomic-embed-text-v1.5` | Target model path/name on HuggingFace. |
| `BM25_MODEL_NAME` | `Qdrant/bm25` | Sparse BM25 embedding model. |
| `CHUNK_SIZE` | `1000` | Maximum characters per text chunk. |
| `CHUNK_OVERLAP` | `200` | Character overlap between consecutive chunks. |

---

## Project Structure

```text
EMBEDDING-SVC/
├── app/
│   ├── api/                        # API router definitions
│   │   └── routes.py
│   ├── config/                     # Environment configurations
│   │   ├── __init__.py
│   │   └── logger.py               # Logging setup
│   ├── scripts/                    # Background execution scripts
│   │   ├── __init__.py
│   │   └── document_parser.py      # CronJob document processing entry point
│   ├── services/                   # Business logic services
│   │   ├── __init__.py
│   │   ├── embeddings_creator.py   # PDF chunking and embedding logic
│   │   └── init_db.py              # Qdrant collection initialisation
│   ├── main.py                     # FastAPI application initialisation
│   ├── models/                     # Embedding model management
│   │   └── model.py                # Singleton wrapper for the SentenceTransformer model
│   └── requirements.txt            # Package dependencies
├── helm/                           # Kubernetes deployment manifests
│   ├── templates/                  # K8s resources
│   │   ├── tests/                  # Helm test cases
│   │   │   ├── test_chunking.yaml
│   │   │   ├── test_health.yaml
│   │   │   ├── test_qdrant.yaml
│   │   │   └── test_search.yaml
│   │   ├── _helpers.tpl            # Helm template helpers
│   │   ├── configmap.yaml          # Environment variable configuration
│   │   ├── cronjob.yaml            # Scheduled document pull and embedding job
│   │   ├── deployment.yaml         # Main application deployment
│   │   ├── pvc.yaml                # Persistent volume claim for /data storage
│   │   └── service.yaml            # Internal cluster service routing
│   ├── Chart.yaml                  # Helm chart metadata
│   └── values.yaml                 # Default Helm configuration values
├── local_deployment/               # Local deployment scripts
│   └── deploy.sh
├── Dockerfile                      # Container image specification
└── README.md                       # Project documentation
```

---

## Local Setup & Execution
**Prerequisites**
- Python 3.9+
- Active `qdrant-svc` instance deployed via the Document RAG Helm chart

**Step 1: Load the base image into Minikube**

Before deploying, pull the public base Docker image and load it into Minikube. Run the setup script from the project root:
```bash
 local_deployment/deploy.sh
```
This pulls the required public base image and loads it into the local Minikube registry.

**Step 2: Build the Docker image**

Build the image for the service.

```bash
docker build -t document-rag/embedding-svc:latest .
```

To load the image into Minikube for local deployment:
```bash
minikube image load document-rag/embedding-svc:latest
```

**Step 3: Kubernetes Deployment**
1. Navigate to the project folder: `cd embedding-svc`
2. Install or upgrade the helm chart: `helm upgrade --install embedding-svc ./helm`

---

## Testing

The service includes a Helm test suite that validates the deployment end-to-end. Tests run as short-lived Kubernetes Pods and are automatically cleaned up after a successful run (`hook-succeeded`).

**Run all tests**
```bash
helm test embedding-svc
```

**Run tests with live logs**
```bash
helm test embedding-svc --logs
```

**Test cases**

| Test | File | What it checks |
|---|---|---|
| Health check | `test_health.yaml` | `GET /api/v1/health` returns HTTP 200. |
| Chunking logic | `test_chunking.yaml` | Text chunking produces correct chunk counts, overlap regions, and handles edge cases (empty input, exact step size). |
| Qdrant collection | `test_qdrant.yaml` | The configured Qdrant collection exists and is reachable from within the cluster. |
| Search endpoint | `test_search.yaml` | `POST /api/v1/search-knowledge-base` returns 200 for a valid query, 400 for empty text, and 422 for a missing `text` field. |
