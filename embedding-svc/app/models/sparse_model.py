"""
BM25 sparse-embedding model management.
Instantiated once at import time; shared by ingestion and query paths.
"""

from fastembed import SparseTextEmbedding
from config import settings
from config.logger import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


class SparseEmbeddingModel:
    def __init__(self, model_name: str):
        logger.info(f"Loading sparse (BM25) model: {model_name}...")
        # fastembed reads from the local cache; HF_HUB_OFFLINE=1 requires the
        # model artifacts to be pre-downloaded in the Dockerfile.
        self._model = SparseTextEmbedding(model_name=model_name)
        logger.info("Sparse model loaded successfully")

    def encode_documents(self, texts):
        """Document-side BM25 encoding (TF weights). Returns list of SparseEmbedding."""
        return list(self._model.embed(texts))

    def encode_query(self, text: str):
        """Query-side BM25 encoding (term-list). Returns one SparseEmbedding."""
        return list(self._model.query_embed([text]))[0]


sparse_embedding_model = SparseEmbeddingModel(settings.bm25_model_name)
