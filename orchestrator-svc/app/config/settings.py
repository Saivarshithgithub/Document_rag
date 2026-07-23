"""
Configuration for the Orchestrator Service.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Service
    app_name: str = "orchestrator-svc"
    debug: bool = False

    # Embedding service
    embedding_svc_host: str = "embedding-svc"
    embedding_svc_port: int = 8000
    embedding_timeout_seconds: float = 30.0
    search_path: str = "/api/v1/search-knowledge-base"
    knowledge_base_top_k: int = 3
    min_relevance_score: float = 0.60

    # Inference service
    inference_svc_host: str = "inference-svc"
    inference_svc_port: int = 8000
    inference_svc_generate_path: str = "/api/v1/generate"
    inference_timeout_seconds: float = 600.0

    # History caps
    # rag_history_turns: number of prior user+assistant turns included in RAG-mode prompts.
    # history_only_max_turns: upper bound on turns sent in history-only inference paths.
    rag_history_turns: int = 1
    history_only_max_turns: int = 10

    # Intent classifier (multi-class ML model loaded at startup from shared PVC)
    # 7-way split means max-class probability mass is naturally lower than binary,
    # so the threshold floor is correspondingly lower.
    classifier_model_path: str = "/models/greeting_classifier.joblib"
    classifier_confidence_threshold: float = 0.45

    # How often the orchestrator polls the model file's mtime to detect a fresh
    # artifact written by classifier-svc. On change, the in-memory model is
    # atomically swapped (no pod restart, no dropped requests).
    classifier_reload_interval_seconds: float = 10.0


settings = Settings()
