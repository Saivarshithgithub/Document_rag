# classifier-svc

A Kubernetes CronJob that trains the Document RAG multi-class intent classifier and publishes the trained model to a shared volume for orchestrator-svc to consume. It runs on a schedule, scans a watched directory for PDFs, generates realistic user queries from the document structure using a local LLM (Ollama/phi3), trains a TF-IDF + Logistic Regression classifier across 7 intent labels (`greeting / thanks / farewell / how_are_you / identity / meta_conversational / task`), and writes the result to a PersistentVolumeClaim shared with orchestrator-svc.

Training is **accumulative** - adding a new PDF only generates sentences for its new topics. Sentences from previously processed PDFs are preserved and merged on every retrain.

---

## How it fits in the stack

```mermaid
sequenceDiagram
    autonumber
    actor Admin
    participant CronJob as Classifier CronJob
    participant Ollama as Ollama / Phi 3
    participant PVC as classifier-data-pvc
    participant Orchestrator as Orchestrator SVC

    rect rgba(148, 163, 184, 0.14)
    Admin->>PVC: kubectl cp *.pdf  (drop new docs)
    end

    rect rgba(59, 130, 246, 0.10)
    Note over CronJob: Scheduled trigger (default 02:00 daily)
    CronJob->>PVC: Read /data/pdfs/ and /data/cache/dataset_cache.json
    CronJob->>Ollama: Generate task sentences for new topics only
    Ollama-->>CronJob: JSON list of training queries per topic
    CronJob->>CronJob: Assemble dataset + train TF-IDF + LogisticRegression
    CronJob->>PVC: Write /models/greeting_classifier.joblib (after training succeeds)
    CronJob->>PVC: Commit updated dataset_cache.json (after model write)
    end

    rect rgba(34, 197, 94, 0.10)
    Orchestrator->>PVC: Poll /models/greeting_classifier.joblib mtime (every ~10s)
    Orchestrator->>Orchestrator: On change, joblib.load and atomic swap in memory
    end
```

The classifier is not a network service. The Orchestrator Service loads the `.joblib` file from the shared PVC and refreshes its in-memory copy automatically when the file changes (no HTTP hop, no pod restart required). Inference adds ~1ms per classification.

---

## Training pipeline

| Stage | What happens |
|---|---|
| 1. Scan PDFs | All `.pdf` files in `/data/pdfs/` are extracted. CLI reference docs (filename contains `cli`, `cmd`, or `command`) use `extract_command_topics()`. All others (SAGs, admin guides) use `extract_procedural_sections()`. |
| 2. Accumulative generation | Topics already in `/data/cache/dataset_cache.json` are skipped. Only new topics trigger Ollama. Generated sentences are merged into the cache. |
| 3. Synthetic pairs | 88 greeting openers are prepended to random samples of task sentences, all labelled `task`. |
| 4. Train | TF-IDF (1-2gram, sublinear_tf) + Logistic Regression (balanced class weights). Task corpus is subsampled to ~2500 to keep the task:minority ratio at ~10:1 (preserves probability calibration). Stratified 5-fold CV reports macro F1; classification_report shows per-class precision/recall/F1; per-class mean confidence is printed for threshold tuning. |
| 5. Write model | `greeting_classifier.joblib` written to `MODEL_OUTPUT_PATH`. orchestrator-svc picks it up automatically via its in-process reload watcher (default ~10 s after the file changes). |

---

## Training data - what each source does and why

Three distinct sources, each solving a different problem. They are not interchangeable.

**1. Ollama-generated task sentences**

Ollama is given each topic extracted from the PDFs (CLI command names, section headings) and asked to write realistic user questions for it. The generation prompt asks for a mix of direct questions, goal-based questions, and - critically - 2 questions per topic that open with a greeting prefix followed by a real technical request.

This is the foundation of the task class. It teaches the model what task-intent language looks like across the product's full vocabulary (`aaa`, `fenotify`, `fmps`, `syslog`, `configure`, `syntax`, etc.), including the hybrid greeting+task pattern.

Without this: the model has no product-specific vocabulary to anchor the task class. You cannot hand-write this at scale.

```
Topic: "fenotify email enable"
↓ Ollama generates:
"what does fenotify email enable do?"
"show me the syntax for fenotify email enable"
"how do I turn on email notifications for alerts?"
"good morning, how do I enable fenotify email alerts?"     ← greeting+task, labelled task
"sorry to bother you, what does fenotify email enable do?" ← greeting+task, labelled task
```

**2. Synthetic greeting+task pairs**

Ollama generates 2 greeting-prefixed questions per topic, but which openers it picks depends on the model's interpretation of the prompt - in practice it gravitates toward a narrow range (`hi,`, `hello,`, `hey,`) even when given a diverse example list. It cannot be guaranteed to cover all opener styles systematically.

Synthetic pairs solve this: every task sentence is programmatically paired with all 88 openers in `GREETING_OPENERS`, covering time-of-day, casual, stacked, apologetic, group, formal, and non-English styles exhaustively. The result is guaranteed diversity that Ollama's creativity alone cannot provide.

```
Ollama sentence: "how do I configure aaa authentication?"
↓ 88 openers applied:
"good morning, how do I configure aaa authentication?"              → task
"sorry to bother you, how do I configure aaa authentication?"       → task
"namaste, how do I configure aaa authentication?"                   → task
"morning everyone, how do I configure aaa authentication?"          → task
... (88 variants, all task)
```

Without this: greeting+task coverage depends entirely on what openers the LLM happened to choose - inconsistent across topics and biased toward the most common openers.

**3. `LABELED_SENTENCES` (hand-curated per intent class)**

Hand-written examples for each of the 6 minority intent classes: `greeting`, `thanks`, `farewell`, `how_are_you`, `identity`, `meta_conversational`. Each class targets ~250 entries authored across diversity buckets (bare openers, time-of-day variants, bot-addressed, punctuation/caps variants, extended vowels, what's-up family, seasonal, ~10 non-English language groups, etc.) so the model gets dense coverage per class instead of one phrasing style dominating. These are domain-agnostic - they don't come from the PDFs - so they're written once and don't change with the product.

Without this: the model has no concept of what each conversational intent looks like.

**4. `TASK_PATTERNS` (hand-curated task counter-examples)**

A small hand-curated list of technical queries appended to the task corpus **after** subsampling, so they're always present in training regardless of corpus size. Targets known misroute patterns - phrasings that share surface structure with a conversational intent but are actually technical. Currently focused on `what does <command/feature/setting> do?` and `how does <feature> work?`, which were previously leaking from the task class into `identity` (because `what do you do?` and `what can you do?` dominated identity).

Without this: ambiguous patterns where conversational and technical phrasing collide get classified by whichever class has more training examples - usually the conversational one, since the minority classes are intentionally dense.

---

## PDF routing

| Filename pattern | Extractor | What it pulls |
|---|---|---|
| `*cli*`, `*cmd*`, `*command*` | `extract_command_topics()` | Depth-1 TOC entries starting with lowercase - CLI command names. Sampled across command families (50 per run). |
| Everything else | `extract_procedural_sections()` | Depth 1-2 TOC entries matching action verbs (Configure, Enable, Upgrade, etc.) - works for SAGs, admin guides, release notes. |

---

## Configuration

All settings are env vars injected by the Helm chart.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `phi3` | Ollama model used for sentence generation |
| `PDF_INPUT_DIR` | `/data/pdfs` | Directory to scan for input PDFs |
| `CACHE_PATH` | `/data/cache/dataset_cache.json` | Accumulative cache - persists across CronJob runs via PVC |
| `MODEL_OUTPUT_PATH` | `/models/greeting_classifier.joblib` | Where the trained model is written |

---

## Build and deploy

### Prerequisites
- minikube running with the `document-rag` namespace created
- `classifier-data-pvc` does not yet exist (the Helm chart creates it)

### 1. Build the image

The Dockerfile bakes phi3 into the image at build time (same pattern as inference-svc). This takes several minutes on first build due to the model download.

```bash
# Point Docker CLI at minikube's daemon
eval $(minikube docker-env)

# Build - tag must match image.repository + image.tag in helm/values.yaml
docker build -t document-rag/classifier-svc:latest -f classifier-svc/Dockerfile classifier-svc/
```

### 2. Deploy the Helm chart

```bash
# Idempotent: installs on first run, upgrades on subsequent runs.
helm upgrade --install classifier-svc ./classifier-svc/helm -n document-rag
```

### 3. Drop PDFs into the watched directory

The CronJob reads PDFs from `/data/pdfs/` on the PVC. Use a temporary pod to copy files:

```bash
# Spin up a short-lived pod that mounts the PVC
kubectl run pdf-loader -n document-rag --restart=Never --image=busybox \
  --overrides='{
    "spec": {
      "volumes": [{"name":"d","persistentVolumeClaim":{"claimName":"classifier-data-pvc"}}],
      "containers": [{"name":"pdf-loader","image":"busybox",
        "command":["sleep","3600"],
        "volumeMounts":[{"name":"d","mountPath":"/data","subPath":"data"}]}]
    }
  }'

# Wait for it to be running
kubectl wait --for=condition=Ready pod/pdf-loader -n document-rag --timeout=30s

# Copy PDFs in
kubectl cp cli-cmds.pdf document-rag/pdf-loader:/data/pdfs/cli-cmds.pdf
kubectl cp ivx.pdf      document-rag/pdf-loader:/data/pdfs/ivx.pdf
kubectl cp cms.pdf      document-rag/pdf-loader:/data/pdfs/cms.pdf
kubectl cp nx.pdf       document-rag/pdf-loader:/data/pdfs/nx.pdf
kubectl cp ex.pdf       document-rag/pdf-loader:/data/pdfs/ex.pdf

# Clean up
kubectl delete pod pdf-loader -n document-rag
```

### 4. Trigger the CronJob manually

The CronJob runs daily at 2am by default. Trigger it immediately:

```bash
kubectl create job classifier-svc-run-1 \
  --from=cronjob/classifier-svc \
  -n document-rag
```

### 5. Watch training progress

```bash
kubectl logs -f job/classifier-svc-run-1 -n document-rag
```

A successful run ends with probe accuracy printed and the model written to `/models/`.

### 6. Verify the model was written

```bash
# Exec into any pod that mounts classifier-data-pvc at /models
kubectl exec -n document-rag deployment/orchestrator-svc -- ls -lh /models/
```

---

## Testing end-to-end

Once the model is written and orchestrator-svc's reload watcher has picked it up (default ~10 seconds after the CronJob completes; no restart required):

```bash
ORCH="http://$(minikube service orchestrator-svc -n document-rag --url)"

# Pure greeting → canned response
curl -s -X POST "$ORCH/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "hi"}' | jq .

# Greeting + task → routes to KB search (not canned response)
curl -s -X POST "$ORCH/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "good morning, how do I configure aaa?"}' | jq .

# Pure task → KB search
curl -s -X POST "$ORCH/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "what does fenotify email enable do?"}' | jq .
```

**Model absent fallback** - if the model file is missing, or any prediction falls below the configured confidence floor, orchestrator-svc routes that prompt as task (safe failure, no canned response):

```bash
kubectl logs -n document-rag deployment/orchestrator-svc | grep -i classifier
# Expected: "Intent classifier loaded from /models/greeting_classifier.joblib"
# If missing: "Classifier model not found at /models/... - all queries will route to KB"
```

---

## Accumulative training - how it works

The cache at `/data/cache/dataset_cache.json` tracks which topics have already been generated:

```json
{
  "topics_generated": ["aaa authentication attempts lockout", "fenotify email enable", ...],
  "task_sentences": [...],
  "skipped": [...]
}
```

When a new PDF is dropped into `/data/pdfs/`:
1. Its topics are extracted
2. Topics already in `topics_generated` are skipped
3. Ollama is called only for new topics
4. New sentences are merged into the cache
5. The model is retrained on the full accumulated dataset

To force a full regeneration (e.g. after changing the generation prompt), delete the cache:

```bash
kubectl run cache-reset -n document-rag --restart=Never --image=busybox \
  --overrides='{
    "spec": {
      "volumes": [{"name":"d","persistentVolumeClaim":{"claimName":"classifier-data-pvc"}}],
      "containers": [{"name":"cache-reset","image":"busybox",
        "command":["rm","-f","/data/cache/dataset_cache.json"],
        "volumeMounts":[{"name":"d","mountPath":"/data","subPath":"data"}]}]
    }
  }'
kubectl wait --for=condition=completed pod/cache-reset -n document-rag --timeout=30s
kubectl delete pod cache-reset -n document-rag
```

---

## Helm values

| Value | Default | Description |
|---|---|---|
| `schedule` | `"0 2 * * *"` | CronJob schedule (daily at 2am). Use `"*/5 * * * *"` to test immediately. |
| `image.repository` | `document-rag/classifier-svc` | Image to deploy |
| `image.tag` | `latest` | Image tag |
| `app.ollamaModel` | `phi3` | Ollama model for generation |
| `app.pdfInputDir` | `/data/pdfs` | PDF input directory on PVC |
| `app.cachePath` | `/data/cache/dataset_cache.json` | Accumulative cache path |
| `app.modelOutputPath` | `/models/greeting_classifier.joblib` | Model output path |
| `persistence.claimName` | `classifier-data-pvc` | PVC name (also referenced by orchestrator-svc) |
| `persistence.size` | `5Gi` | PVC size |
| `resources.requests` | `2 CPU / 6Gi` | Pod resource requests (Ollama needs memory) |
| `resources.limits` | `4 CPU / 12Gi` | Pod resource limits |

---

## Project structure

```
classifier-svc/
├── app/
│   ├── classifier_train.py    # ENTRY - lean orchestrator that sequences the 5 stages
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py        # Env-driven paths, Ollama config, CONFIDENCE_THRESHOLD, TASK_CAP
│   ├── data/
│   │   ├── __init__.py
│   │   ├── intents.py         # LABELED_SENTENCES (6 classes), GREETING_OPENERS, TASK_PATTERNS, PROBES
│   │   └── pdf_extraction.py  # scan_pdfs + extract_command_topics + extract_procedural_sections
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── ollama.py          # async generate_task_sentences (network, LLM-driven)
│   │   └── synthetic.py       # generate_greeting_task_pairs (pure data, deterministic)
│   ├── training/
│   │   ├── __init__.py
│   │   ├── pipeline.py        # build_pipeline, train_model (TF-IDF + LogisticRegression)
│   │   └── evaluation.py      # evaluate (CV + per-class confidence), run_probes
│   ├── entrypoint.sh          # Start Ollama → verify → train → done
│   └── requirements.txt       # scikit-learn, joblib, PyPDF2, httpx
├── helm/
│   ├── Chart.yaml
│   ├── values.yaml
│   └── templates/
│       ├── _helpers.tpl
│       ├── cronjob.yaml       # CronJob, Forbid concurrency, mounts classifier-data-pvc
│       └── pvc.yaml           # classifier-data-pvc (ReadWriteMany, shared with orchestrator-svc)
└── Dockerfile                 # ollama/ollama base, phi3 baked at build time
```

