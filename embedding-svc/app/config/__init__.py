"""
Configuration for the Embedding Service.
"""

from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""


    # Service
    app_name: str = "embedding-svc"
    debug: bool = False

    # Paths
    input_path: str = "/data/inputs"
    processed_path: str = "/data/processed"

    # Qdrant
    qdrant_host: str = "qdrant-svc"
    qdrant_port: int = 6333
    qdrant_collection: str = "document_rag_docs"
    qdrant_api_key: Optional[str] = Field(None, alias="QDRANT__SERVICE__API_KEY")
    qdrant_vector_size: int = 768
    qdrant_vector_distance: str = "cosine"
    qdrant_dense_vector_name: str = "dense"
    qdrant_sparse_vector_name: str = "bm25"
    qdrant_allow_recreate: bool = False  # opt-in destructive migration for legacy collections

    # Embedding model
    embedding_model: str = "nomic-ai/nomic-embed-text-v1.5"
    bm25_model_name: str = "Qdrant/bm25"

    # Chunking (surfaced from Helm per blueprint decision)
    chunk_size: int = 1000
    chunk_overlap: int = 200


settings = Settings()

