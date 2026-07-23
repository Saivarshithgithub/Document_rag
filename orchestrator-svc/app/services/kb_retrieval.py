"""
Knowledge-base retrieval helpers.

Wraps the embedding-svc search call with over-fetch + text-fingerprint
deduplication + top-k capping. Deduplication prevents duplicate ingestion or
overlapping chunks from different files from consuming multiple context slots
with identical content.
"""

from config.logger import get_logger
from services.clients import search_knowledge_base
from services.prompt_builder import build_search_query

logger = get_logger("orchestrator-svc")


async def fetch_and_clean_kb(prompt: str, chat_history: list, top_k: int) -> list[dict]:
    """Fetch top_k*2 KB results, dedupe by text fingerprint, return first top_k."""
    search_query = build_search_query(prompt, chat_history)
    fetch_k = top_k * 2
    search_results = await search_knowledge_base(search_query, top_k=fetch_k)
    raw = search_results.get("results", [])
    deduped = _dedup_by_text_fingerprint(raw)
    if len(deduped) < len(raw):
        logger.warning("Deduplicated KB results: %d → %d", len(raw), len(deduped))
    return deduped[:top_k]


def _dedup_by_text_fingerprint(results: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for r in results:
        # Outer `or {}` guards against metadata being explicitly None, not just missing.
        text = ((r.get("metadata", {}) or {}).get("text") or "").strip()
        key = text[:200].lower()
        if key and key not in seen:
            seen.add(key)
            out.append(r)
    return out
