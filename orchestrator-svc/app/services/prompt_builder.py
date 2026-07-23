"""
Prompt and message construction for the Orchestrator Service.

Responsible for:
  - Assembling the system prompt with or without KB context.
  - Building the messages array sent to inference-svc.
  - Enriching short follow-up queries before KB search.
  - Capping chat history to a configurable number of turns.
"""

from typing import Any, Dict, List

from config.prompts import HISTORY_ONLY_SYSTEM_PROMPT, SYSTEM_PROMPT, SYSTEM_TASK_SYSTEM_PROMPT
from models.schemas import ChatMessage


def _build_system_prompt(rag_context: List[Dict[str, Any]], history_only: bool = False) -> str:
    if history_only:
        return HISTORY_ONLY_SYSTEM_PROMPT
    chunks = []
    for i, result in enumerate(rag_context):
        meta = result.get("metadata", {}) or {}
        text = meta.get("text", "").strip()
        source = meta.get("file_source", "unknown")
        if text:
            chunks.append(f"[Chunk {i+1} from {source}]\n{text}")
    context_block = "\n\n".join(chunks)
    return SYSTEM_PROMPT + f"\nCONTEXT:\n{context_block}\n"


def build_messages(
    prompt: str,
    rag_context: List[Dict[str, Any]],
    chat_history: List[ChatMessage],
    history_only: bool = False,
    system_task: bool = False,
) -> List[Dict[str, str]]:
    if system_task:
        return [
            {"role": "system", "content": SYSTEM_TASK_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
    messages = [{"role": "system", "content": _build_system_prompt(rag_context, history_only=history_only)}]
    for turn in chat_history:
        messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": prompt})
    return messages


def build_search_query(prompt: str, chat_history: List[ChatMessage]) -> str:
    """Prepend the last user turn for short follow-up queries to improve KB retrieval.

    e.g. "how do i delete?" after discussing licenses → "show licenses how do i delete?"
    which scores much better against KB docs about license deletion.
    """
    if len(prompt.strip().split()) >= 8 or not chat_history:
        return prompt
    last_user = next(
        (t.content for t in reversed(chat_history) if t.role == "user"),
        "",
    )
    return f"{last_user} {prompt}".strip() if last_user else prompt


def cap_history(chat_history: List[ChatMessage], max_turns: int) -> List[ChatMessage]:
    """Limit history to the most recent N turns before passing to the LLM.

    Each turn = 1 user message + 1 assistant message = 2 list entries.
    Prevents context window overflow in history-only inference paths.
    """
    max_messages = max_turns * 2
    if max_messages == 0:
        return []
    return chat_history[-max_messages:] if len(chat_history) > max_messages else chat_history
