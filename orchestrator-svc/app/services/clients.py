"""
Downstream HTTP clients for the Orchestrator Service.

Handles all outbound calls to embedding-svc and inference-svc,
including retry logic for transient failures.

Retry policy: up to 3 attempts with exponential backoff (1–5s).
  - Retried:     connection errors, 502/503 responses.
  - Not retried: timeouts (already a slow path; retrying compounds latency).
"""

from typing import Dict, List

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from config.logger import get_logger
from config.settings import settings

logger = get_logger("orchestrator-svc")


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.RequestError) and not isinstance(exc, httpx.TimeoutException):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (502, 503):
        return True
    return False


_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    retry=retry_if_exception(is_retryable),
    reraise=True,
)


@_retry
async def search_knowledge_base(prompt: str, top_k: int) -> dict:
    url = f"http://{settings.embedding_svc_host}:{settings.embedding_svc_port}{settings.search_path}"
    async with httpx.AsyncClient(timeout=settings.embedding_timeout_seconds) as client:
        response = await client.post(url, json={
            "text": prompt,
            "top_k": top_k,
            "min_score": settings.min_relevance_score,
        })
        response.raise_for_status()
    return response.json()


@_retry
async def call_inference(messages: List[Dict[str, str]]) -> str:
    url = f"http://{settings.inference_svc_host}:{settings.inference_svc_port}{settings.inference_svc_generate_path}"
    async with httpx.AsyncClient(timeout=settings.inference_timeout_seconds) as client:
        response = await client.post(url, json={"messages": messages})
        response.raise_for_status()
    return response.json().get("answer", "I don't know based on the provided information.")
