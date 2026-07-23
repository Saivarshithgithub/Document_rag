"""
API routes for inference-svc.

Thin Ollama proxy — receives a pre-built messages array from the orchestrator,
forwards it to Ollama, and returns the response. No prompt construction here.
"""

import time
from typing import List, Literal

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config import settings
from logger import get_logger

logger = get_logger("inference-svc")

router = APIRouter()


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1)


class GenerateRequest(BaseModel):
    messages: List[Message] = Field(..., min_length=1)


async def _ollama_chat(messages: List[Message]) -> str:
    """Call Ollama /api/chat and map low-level failures to API HTTP errors."""
    payload = {"model": settings.ollama_model, "messages": [m.model_dump() for m in messages], "stream": False, "keep_alive": -1}
    try:
        async with httpx.AsyncClient(timeout=settings.ollama_timeout_seconds) as client:
            response = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
            response.raise_for_status()
    except httpx.TimeoutException:
        logger.error("Ollama request timed out after %.0fs", settings.ollama_timeout_seconds)
        raise HTTPException(status_code=504, detail="Inference timed out")
    except httpx.RequestError as e:
        logger.error("Could not reach Ollama: %s", e)
        raise HTTPException(status_code=503, detail="Ollama unavailable")
    except httpx.HTTPStatusError as e:
        logger.error("Ollama returned error %s: %s", e.response.status_code, e.response.text)
        raise HTTPException(status_code=502, detail="Ollama returned an error")
    try:
        body = response.json()
    except ValueError:
        logger.error("Ollama returned non-JSON response")
        raise HTTPException(status_code=502, detail="Ollama returned an invalid response")
    content = body.get("message", {}).get("content", "").strip()
    if not content:
        logger.warning("Ollama returned empty content for model=%s", settings.ollama_model)
        raise HTTPException(status_code=502, detail="Ollama returned an empty response")
    return content


@router.post("/generate")
async def generate(request: GenerateRequest):
    logger.info(
        "Sending to Ollama: model=%s, messages=%d",
        settings.ollama_model, len(request.messages),
    )
    logger.info(
        "MEGA PROMPT → Ollama:\n%s",
        "\n---\n".join(f"[{m.role.upper()}]\n{m.content}" for m in request.messages),
    )
    t = time.monotonic()
    answer = await _ollama_chat(request.messages)
    logger.info("Ollama generation [%.2fs] | response_len=%d chars", time.monotonic() - t, len(answer))
    return {"answer": answer, "model": settings.ollama_model}
