"""
Synthetic greeting+task pair generation.

Pure-Python, deterministic, no network. Programmatically prepends every opener
in data.intents.GREETING_OPENERS to a random sample of Ollama-generated task
sentences, producing task-labeled training examples that cover the
opener+technical-content pattern exhaustively.

This complements (not replaces) Ollama's generation: Ollama gravitates toward
a narrow range of openers ("hi,", "hello,") even when given a diverse example
list; this synthetic pass guarantees coverage of all 88 opener styles
(time-of-day, casual, stacked, apologetic, group, formal, non-English).
"""

import random

from data.intents import GREETING_OPENERS


def generate_greeting_task_pairs(task_sentences: list[str], per_opener: int = 8) -> list[str]:
    random.seed(42)
    pairs = []
    for opener in GREETING_OPENERS:
        sample = random.sample(task_sentences, min(per_opener, len(task_sentences)))
        for sentence in sample:
            pairs.append(f"{opener} {sentence}")
    return pairs
