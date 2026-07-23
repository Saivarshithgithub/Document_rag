"""
Orchestrator Service - Main entry point.
Routes user queries through RAG pipeline: Qdrant -> Ollama -> response.
"""

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from api.routes import router
from config.logger import configure_logging, get_logger
from config.settings import settings
from services.classifiers import Classifier

configure_logging()
logger = get_logger("orchestrator-svc")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: kick off the background reload watcher on the in-process classifier.
    # The watcher polls the shared PVC for a fresher model artifact written by
    # classifier-svc and atomically swaps it in - no pod restart required.
    reload_task = app.state.classifier.start_reload_watcher(
        settings.classifier_reload_interval_seconds
    )
    try:
        yield
    finally:
        # Shutdown: cancel the watcher cleanly so the pod doesn't log a noisy
        # CancelledError traceback on terminate.
        reload_task.cancel()
        try:
            await reload_task
        except Exception:
            pass


app = FastAPI(
    title="Document RAG Orchestrator Service",
    description="Orchestrates RAG pipeline: retrieval, LLM inference, and response generation",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.classifier = Classifier(
    model_path=settings.classifier_model_path,
    confidence_threshold=settings.classifier_confidence_threshold,
)

app.include_router(router, prefix="/api/v1")


async def _probe(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(url)
            return resp.status_code == 200
    except Exception:
        return False


@app.get("/api/v1/health")
async def health_check():
    inference_ok = await _probe(
        f"http://{settings.inference_svc_host}:{settings.inference_svc_port}/health"
    )
    embedding_ok = await _probe(
        f"http://{settings.embedding_svc_host}:{settings.embedding_svc_port}/api/v1/health"
    )

    overall = "ok" if (inference_ok and embedding_ok) else "degraded"
    return JSONResponse(
        status_code=200 if overall == "ok" else 503,
        content={
            "status": overall,
            "service": "orchestrator-svc",
            "inference": "ok" if inference_ok else "unavailable",
            "embedding": "ok" if embedding_ok else "unavailable",
        },
    )


@app.get("/")
async def root():
    return {"status": "ok", "service": "orchestrator-svc"}
