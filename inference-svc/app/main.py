"""
Inference Engine - Main entry point.
FastAPI wrapper around Ollama for RAG-grounded LLM generation.
"""

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from api.routes import router
from config import settings
from logger import configure_logging

configure_logging()

app = FastAPI(
    title="Document RAG Inference Service",
    description="RAG-grounded LLM inference via Ollama",
    version="1.0.0",
)

app.include_router(router, prefix="/api/v1")


@app.get("/health")
async def health_check():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        ollama_status = "ok" if settings.ollama_model in models else "model_missing"
    except (httpx.RequestError, httpx.HTTPStatusError, ValueError):
        ollama_status = "unavailable"

    overall = "ok" if ollama_status == "ok" else "degraded"
    http_status = 200 if overall == "ok" else 503
    return JSONResponse(
        status_code=http_status,
        content={"status": overall, "service": "inference-svc", "ollama": ollama_status},
    )


@app.get("/")
async def root():
    return {"status": "ok", "service": "inference-svc"}
