import httpx
import json
import time
import re
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from config import config
from logger import logger, log_audit
from models import (
    ALLOWED_TASK_TYPES,
    ChatCompletionRequest,
    OrchestratorPayload,
)

router = APIRouter()


# Reviewer Note: We can remove /v1/models if Open WebUI doesn't strictly need it,
# but Open WebUI's OpenAI connector usually pings this to verify the connection is alive.
# Left as a minimal health check.
@router.get("/v1/models")
async def list_models():
    return {"object": "list",
            "data": [{"id": "auto", "object": "model", "owned_by": "document-rag", "name": "Document RAG"}]}


def get_mock_response(task_type: str, user_prompt: str) -> str:
    if task_type == "SYSTEM_TITLE_GENERATION":
        return '{ "title": "💡 Mock Title" }'
    elif task_type == "SYSTEM_FOLLOWUP_GENERATION":
        return '{ "follow_ups": ["Mock question 1?", "Mock question 2?"] }'
    return f"Hello! I am Document RAG. Mock received: '{user_prompt}'."


def clean_json_response(text: str, is_followup: bool) -> str:
    match = re.search(r'(\{.*\}|\[.*\])', text, re.DOTALL)
    if not match:
        return text
    extracted_json = match.group(0)
    try:
        parsed_json = json.loads(extracted_json)
        if isinstance(parsed_json, list) and is_followup:
            return json.dumps({"follow_ups": parsed_json})
        return extracted_json
    except json.JSONDecodeError:
        return extracted_json


async def call_orchestrator(payload: OrchestratorPayload) -> str:
    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(
                f"{config.ORCHESTRATOR_URL}{config.ORCHESTRATOR_ENDPOINT}",
                json=payload.model_dump()
            )
            response.raise_for_status()
            return response.json().get("answer", "I couldn't generate a proper response.")

    # ── ERROR HANDLING ──
    except httpx.ReadTimeout:
        logger.warning(f"[ERROR] ReadTimeout for chat {payload.chat_id}")
        return "I'm sorry, but that request took a little too long for me to process. Could you try asking a shorter question or clearing the chat history?"
    except (httpx.ConnectError, httpx.ConnectTimeout):
        logger.error(f"[ERROR] Connection Error to Orchestrator for chat {payload.chat_id}")
        return "My backend services are currently warming up or temporarily unreachable. Please give me a moment and try again."
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        logger.error(f"[ERROR] Orchestrator returned HTTP {status} for chat {payload.chat_id}")
        if status in (502, 503, 504):
            return "I'm experiencing a slight delay communicating with my knowledge base. Please try again in a few seconds."
        return "I encountered a system error while processing your request. Please try again later."
    except Exception as e:
        logger.error(f"[ERROR] Unexpected Adapter Error: {str(e)}")
        return "An unexpected error occurred while handling your request. Let's try that again."


def build_response(message_id: str, model: str, stream: bool, answer: str):
    if stream:
        async def generate():
            created = int(time.time())
            chunk_id = f"chatcmpl-{message_id}"
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': answer}, 'finish_reason': None}]})}\n\n"
            yield f"data: {json.dumps({'id': chunk_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(generate(), media_type="text/event-stream")

    return {
        "id": f"chatcmpl-{message_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]
    }


def _resolve_task_type(request: Request, user_prompt: str) -> str:
    """Task-type routing (Layer 1 header trust).

    Priority:
      1. trusted `x-document-rag-task-type` header (set by inject_css.py in-pod)
      2. legacy substring signals in the user prompt — ONLY if STRICT_TASK_TYPE_HEADER=false
      3. default USER_CHAT

    The legacy substring signals live inside user-controlled prompt text and
    are spoofable; the header path is the migration target.
    """
    header_value = request.headers.get(config.TASK_TYPE_HEADER)
    if header_value:
        candidate = header_value.strip().upper()
        if candidate in ALLOWED_TASK_TYPES:
            return candidate
        logger.warning(
            f"[GUARDRAIL] Unknown {config.TASK_TYPE_HEADER}={header_value!r}; ignoring header"
        )

    if config.STRICT_TASK_TYPE_HEADER:
        return "USER_CHAT"

    if config.TITLE_SIGNAL in user_prompt:
        return "SYSTEM_TITLE_GENERATION"
    if config.FOLLOWUP_SIGNAL in user_prompt:
        return "SYSTEM_FOLLOWUP_GENERATION"
    return "USER_CHAT"


def _refuse(request: Request, reason_errors) -> "tuple[str, str, bool, dict]":
    """Log a Layer 1 rejection and return (message_id, model, stream, response_body).

    Reason is logged internally; the caller sees only the opaque canned refusal.
    """
    chat_id = request.headers.get("x-openwebui-chat-id", "unknown")
    message_id = request.headers.get("x-openwebui-message-id", "unknown")
    logger.warning(f"[GUARDRAIL] Layer1 rejected input for chat {chat_id}: {reason_errors}")
    log_audit({"chat_id": chat_id, "layer1_rejected": True}, config.INJECTION_REFUSAL)
    return message_id, "auto", False, {}


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    # Layer 1: parse body manually so we can convert ValidationError into a canned refusal
    # (HTTP 200, fail-closed) instead of Open WebUI's generic 422 rendering.
    try:
        raw = await request.json()
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    # Best-effort echo of model/stream from the raw body so the refusal response
    # matches Open WebUI's expected shape even when validation fails.
    fallback_model = "auto"
    fallback_stream = False
    if isinstance(raw, dict):
        fallback_model = str(raw.get("model", "auto"))[:64] or "auto"
        fallback_stream = bool(raw.get("stream", False))

    try:
        req_body = ChatCompletionRequest.model_validate(raw)
    except ValidationError as ve:
        message_id, _, _, _ = _refuse(request, ve.errors())
        return build_response(message_id, fallback_model, fallback_stream, config.INJECTION_REFUSAL)

    # (`min_length=1` on messages already enforces this, kept for explicit 400 shape.)
    if not req_body.messages:
        raise HTTPException(status_code=400, detail="No messages")

    chat_id = request.headers.get("x-openwebui-chat-id", "unknown")
    user_id = request.headers.get("x-openwebui-user-id", "unknown")
    message_id = request.headers.get("x-openwebui-message-id", "unknown")

    user_prompt = req_body.messages[-1].content
    task_type = _resolve_task_type(request, user_prompt)

    chat_history = [
        {"role": m.role, "content": m.content}
        for m in req_body.messages[:-1]
    ]  # role is already whitelisted to user/assistant in ChatMessage

    try:
        payload = OrchestratorPayload(
            user_id=user_id,
            chat_id=chat_id,
            request_id=message_id,
            task_type=task_type,
            prompt=user_prompt,
            chat_history=chat_history,
        )
    except ValidationError as ve:
        message_id, _, _, _ = _refuse(request, ve.errors())
        return build_response(message_id, req_body.model, req_body.stream, config.INJECTION_REFUSAL)

    logger.info(f"Payload is: {payload}")

    if config.MOCK_MODE:
        answer = get_mock_response(task_type, user_prompt)
    else:
        logger.info(f"Forwarding task {task_type} to Orchestrator for chat {chat_id}")
        answer = await call_orchestrator(payload)
        if task_type in ("SYSTEM_TITLE_GENERATION", "SYSTEM_FOLLOWUP_GENERATION"):
            answer = clean_json_response(answer, task_type == "SYSTEM_FOLLOWUP_GENERATION")

    log_audit(payload.model_dump(), answer)
    return build_response(message_id, req_body.model, req_body.stream, answer)
