"""
Accumulative cache I/O for training data.

CacheHandler maintains the on-disk JSON cache of Ollama-generated task sentences
and the set of topics they were generated from. Writes are deferred: stage_pending()
buffers an update in memory and commit() persists it to disk. The caller is expected
to invoke commit() only after the downstream model artifact has been written
successfully, so a pod failure between Ollama generation and model save does not
corrupt the cache state (forcing an unnecessary full Ollama re-run on the next try).

Cache file shape (JSON):
{
  "topics_generated": ["topic-1", "topic-2", ...],   // topics Ollama has produced for
  "task_sentences":   ["sentence A", "sentence B", ...],  // all accumulated task sentences
  "skipped":          ["topic-N", ...]                // topics Ollama failed on in the last run
}
"""

import json
from pathlib import Path

from config.logger import get_logger
from config.settings import CACHE_PATH

logger = get_logger("classifier-svc.cache_handler")


class CacheHandler:
    """In-memory buffer for cache state with deferred on-disk commit."""

    def __init__(self, cache_path: Path = CACHE_PATH) -> None:
        self._path = cache_path
        self._loaded_task_sentences: list[str] = []
        self._loaded_topics_generated: set[str] = set()
        self._pending_task_sentences: list[str] | None = None
        self._pending_topics_generated: list[str] | None = None
        self._pending_skipped: list[str] | None = None

    def load(self) -> tuple[list[str], set[str]]:
        """Read the cache from disk. Returns (task_sentences, topics_generated)."""
        if not self._path.exists():
            logger.info("No cache found at %s - starting fresh", self._path)
            return [], set()

        cache = json.loads(self._path.read_text(encoding="utf-8"))
        self._loaded_task_sentences = list(cache.get("task_sentences", []))
        self._loaded_topics_generated = set(cache.get("topics_generated", []))
        logger.info(
            "Cache loaded: %d sentences, %d topics already generated",
            len(self._loaded_task_sentences), len(self._loaded_topics_generated),
        )
        return self._loaded_task_sentences, self._loaded_topics_generated

    def stage_pending(
        self,
        task_sentences: list[str],
        topics_generated: list[str],
        skipped: list[str],
    ) -> None:
        """Buffer an updated cache state in memory. Does NOT write to disk."""
        self._pending_task_sentences = task_sentences
        self._pending_topics_generated = topics_generated
        self._pending_skipped = skipped
        logger.info(
            "Cache update staged in memory (not yet written): %d sentences, %d topics, %d skipped",
            len(task_sentences), len(topics_generated), len(skipped),
        )

    def commit(self) -> None:
        """Persist the staged update to disk. Safe to call without a prior stage_pending()."""
        if self._pending_task_sentences is None:
            logger.info("No pending cache update to commit (cache unchanged this run)")
            return

        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(
                {
                    "topics_generated": self._pending_topics_generated,
                    "task_sentences": self._pending_task_sentences,
                    "skipped": self._pending_skipped,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        logger.info("Cache committed to %s", self._path)
        self._pending_task_sentences = None
        self._pending_topics_generated = None
        self._pending_skipped = None
