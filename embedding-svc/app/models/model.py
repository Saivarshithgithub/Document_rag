"""
Embedding model management.
Instantiated once at import time; shared across the service and CronJob.
"""

import torch
from sentence_transformers import SentenceTransformer
from config import settings
from config.logger import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)

torch.set_num_threads(2)


class EmbeddingModel:
    def __init__(self, model_name: str):
        logger.info(f"Loading model: {model_name}...")
        self._model = SentenceTransformer(model_name, trust_remote_code=True)
        logger.info("Model loaded successfully")

    def encode(self, texts, batch_size: int = 10, show_progress_bar: bool = False):
        return self._model.encode(texts, batch_size=batch_size, show_progress_bar=show_progress_bar)


embedding_model = EmbeddingModel(settings.embedding_model)
