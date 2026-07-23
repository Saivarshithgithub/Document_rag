"""
API routes for the Orchestrator Service.

Owns the routing decision tree: inspects each incoming query and dispatches to
the appropriate branch. Heavy lifting (intent classification, KB retrieval,
canned-response lookup, prompt construction, downstream calls) lives in the
services layer — routes.py stays focused on decisions, observability, and
HTTP-shaped error translation.

Routing order:
  1. System tasks (title/followup generation) → JSON-mode inference, no KB.
  2. Intent classification:
       a. Greeting-family (greeting/thanks/farewell/how_are_you/identity)
          → canned response, no KB, no inference.
       b. Meta-conversational + history present
          → history-only inference, no KB.
  3. KB search:
       a. No results + no history → refuse.
       b. No results + history    → history-only inference.
       c. Results found           → RAG inference (KB context + last N history turns).
"""

import time

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse

from config.logger import get_logger
from config.settings import settings
from models.schemas import TaskType, UserQuery
from services.classifiers import Classifier
from services.clients import call_inference
from services.kb_retrieval import fetch_and_clean_kb
from services.prompt_builder import build_messages, cap_history
from services.responses import REFUSAL, canned_response_for

logger = get_logger("orchestrator-svc")

router = APIRouter()


def get_classifier(request: Request) -> Classifier:
    return request.app.state.classifier


@router.post("/chat")
async def chat(query: UserQuery, classifier: Classifier = Depends(get_classifier)):
    t_start = time.monotonic()
    logger.info(
        "NEW QUERY | task=%s | prompt=%r | history_turns=%d | user=%s | chat=%s",
        query.task_type, query.prompt, len(query.chat_history), query.user_id, query.chat_id,
    )

    try:
        # ── 1. System tasks (title / followup generation) ────────────────────
        if query.task_type in (TaskType.SYSTEM_TITLE_GENERATION, TaskType.SYSTEM_FOLLOWUP_GENERATION):
            return await _system_task_response(query.prompt, query.task_type, t_start)

        # ── 2. Intent classification ─────────────────────────────────────────
        label = classifier.classify(query.prompt)

        # ── 2a. Greeting-family → canned response ───────────────────────────
        canned = canned_response_for(label)
        if canned is not None:
            logger.info(
                "Canned response | label=%s [%.2fs total]",
                label, time.monotonic() - t_start,
            )
            return JSONResponse(status_code=200, content={"answer": canned})

        # ── 2b. Meta-conversational with history → history-only inference ───
        if label == Classifier.META_CONVERSATIONAL and query.chat_history:
            return await _history_only_response(query, t_start, reason="meta")

        # ── 3. KB search ─────────────────────────────────────────────────────
        t_kb = time.monotonic()
        kb_results = await fetch_and_clean_kb(
            query.prompt, query.chat_history, settings.knowledge_base_top_k
        )
        logger.info(
            "KB search: %d results above threshold %.2f [%.2fs]",
            len(kb_results), settings.min_relevance_score, time.monotonic() - t_kb,
        )

        # ── 3a. No KB results, no history → refuse ──────────────────────────
        if not kb_results and not query.chat_history:
            logger.info(
                "No relevant KB context and no chat history — refusing [%.2fs total]",
                time.monotonic() - t_start,
            )
            return JSONResponse(status_code=200, content={"answer": REFUSAL})

        # ── 3b. No KB results, history present → history-only ───────────────
        if not kb_results:
            return await _history_only_response(query, t_start, reason="no-kb")

        # ── 3c. KB results found → RAG inference ────────────────────────────
        return await _rag_response(query, kb_results, t_start, t_kb)

    except httpx.TimeoutException as e:
        logger.error("Downstream timeout: %s", e)
        raise HTTPException(status_code=504, detail="Downstream service timed out")
    except httpx.HTTPStatusError as e:
        logger.error("Downstream HTTP error %s: %s", e.response.status_code, e.response.text)
        raise HTTPException(status_code=502, detail="Downstream service returned an error")
    except httpx.RequestError as e:
        logger.error("Downstream unreachable: %s", e)
        raise HTTPException(status_code=503, detail="Downstream service unavailable")
    except Exception as e:
        logger.error("Error handling request: %s", e, exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal Orchestrator Error")


# ── per-branch helpers (file-local) ───────────────────────────────────────────

async def _system_task_response(prompt: str, task_type: str, t_start: float) -> JSONResponse:
    logger.info("SYSTEM task [%s] — routing to JSON task inference", task_type)
    t_inf = time.monotonic()
    messages = build_messages(prompt, rag_context=[], chat_history=[], system_task=True)
    answer = await call_inference(messages)
    logger.info(
        "Inference (system task) [%.2fs] | Total [%.2fs]",
        time.monotonic() - t_inf, time.monotonic() - t_start,
    )
    return JSONResponse(status_code=200, content={"answer": answer})


async def _history_only_response(query: UserQuery, t_start: float, *, reason: str) -> JSONResponse:
    if reason == "meta":
        logger.info("Meta-conversational query — bypassing KB, routing to history-only inference")
    else:
        logger.info("No relevant KB context — using chat history only")
    t_inf = time.monotonic()
    capped = cap_history(query.chat_history, settings.history_only_max_turns)
    messages = build_messages(query.prompt, rag_context=[], chat_history=capped, history_only=True)
    answer = await call_inference(messages)
    label = "history-only, meta" if reason == "meta" else "history-only"
    logger.info(
        "Inference (%s) [%.2fs] | Total [%.2fs]",
        label, time.monotonic() - t_inf, time.monotonic() - t_start,
    )
    return JSONResponse(status_code=200, content={"answer": answer})


async def _rag_response(query: UserQuery, kb_results: list, t_start: float, t_kb: float) -> JSONResponse:
    rag_history = cap_history(query.chat_history, settings.rag_history_turns)
    messages = build_messages(query.prompt, rag_context=kb_results, chat_history=rag_history)
    t_inf = time.monotonic()
    answer = await call_inference(messages)
    logger.info(
        "Inference (RAG, %d chunks, %d history turns) [%.2fs] | KB [%.2fs] | Total [%.2fs]",
        len(kb_results), len(rag_history),
        time.monotonic() - t_inf, t_inf - t_kb, time.monotonic() - t_start,
    )
    return JSONResponse(status_code=200, content={"answer": answer})
