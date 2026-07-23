FROM python:3.12-slim

WORKDIR /app

# dependencies for the model
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Prevents pip from caching downloaded packages, reducing the final Docker image size
ENV PIP_NO_CACHE_DIR=1
# Forces Python to output logs immediately to the console rather than buffering them, 
#  ensuring real-time log streaming and crash reporting in Docker
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/models

# Install dependencies
COPY app/requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Install the nomic-model
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('nomic-ai/nomic-embed-text-v1.5', trust_remote_code=True)"

# Pre-download BM25 tokenizer + stopwords so the pod can start with HF_HUB_OFFLINE=1
RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')"

# Copy application code
COPY app/ .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
