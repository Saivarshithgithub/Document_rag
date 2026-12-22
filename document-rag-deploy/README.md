# document-rag-deploy

Umbrella Helm chart that deploys the full Document RAG AI chatbot stack as a single unit.

## Services

| Service | Type | Default | Notes |
|---|---|---|---|
| `qdrant-svc` | StatefulSet | `enabled` | Qdrant vector database |
| `embedding-svc` | Deployment + CronJob | `enabled` | CronJob pulls and indexes documents into Qdrant every 5 minutes |
| `inference-svc` | Deployment | `enabled` | Runs Ollama LLM (`qwen2.5:3b`) |
| `classifier-svc` | CronJob | `enabled` | Retrains the intent classifier daily at 02:00 |
| `orchestrator-svc` | Deployment | `enabled` | RAG orchestration layer |
| `frontend-svc` | Deployment (Open WebUI) + Deployment (adapter) | `enabled` | Open WebUI and separate adapter Deployment |

## Deploy

```bash
cd document-rag-deploy/helm
helm dep update
helm upgrade --install document-rag . -n document-rag --create-namespace
```

## Enable / Disable a service

Each service can be toggled without changing `values.yaml`:

```bash
helm upgrade --install document-rag . -n document-rag \
  --set inference-svc.enabled=false
```

Or set `enabled: false` under the relevant section in `values.yaml`.

## GPU support for inference-svc

GPU is currently **disabled** (`gpu.enabled: false` in `values.yaml`). The block is in place for future use.

When enabled, Kubernetes will schedule the inference-svc pod on a GPU node by adding `nvidia.com/gpu: <count>` to the container resource limits. Ollama (the base image) automatically detects and uses the GPU at startup — no code changes required. This requires the [NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin) to be installed in the cluster.

### Prerequisites (cluster-level, one-time)

1. GPU hardware on the node
2. NVIDIA drivers installed on the node OS
3. NVIDIA Container Toolkit installed (lets the container runtime pass the GPU through)
4. NVIDIA device plugin deployed in Kubernetes:

```bash
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.0/nvidia-device-plugin.yml
```

### To enable GPU

Update `values.yaml` under `inference-svc`:

```yaml
inference-svc:
  gpu:
    enabled: true
    count: 1        # number of GPUs per pod
```

Then redeploy:

```bash
helm upgrade --install document-rag . -n document-rag
```

Or override at deploy time without changing `values.yaml`:

```bash
helm upgrade --install document-rag . -n document-rag \
  --set inference-svc.gpu.enabled=true \
  --set inference-svc.gpu.count=1
```
