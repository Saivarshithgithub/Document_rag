"""
Ollama-driven task sentence generation.

  generate_task_sentences(topics)   - async; for each topic, asks Ollama for
                                      QUERIES_PER_TOPIC realistic user questions.
                                      Returns (sentences, skipped).

For synthetic opener+task pair construction (no LLM, pure data), see
services.synthetic_pair_generator.generate_greeting_task_pairs.
"""

import asyncio
import json
import re

import httpx

from config.logger import get_logger
from config.settings import (
    CONCURRENCY,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_S,
    OLLAMA_URL,
    QUERIES_PER_TOPIC,
)

logger = get_logger("classifier-svc.sentence_generator")


_GEN_PROMPT = """\
You generate training data for an intent classifier.
Given a CLI command name or documentation section heading, write exactly {n} \
short questions that a user might type into a technical chat assistant.

Rules:
- Mix direct questions ("what does X do?", "show me the syntax for X") \
with goal-based ones ("how do I configure duplicate detection?").
- Include 2 questions that open with a greeting or social prefix followed by a \
real technical request. Use varied, natural-sounding openers - not just "hi" or "hello". \
Examples of opener styles you can draw from: \
time-of-day ("good morning,", "good afternoon,"), \
casual ("hey,", "hiya,", "morning!"), \
stacked ("hello, good morning,", "hi there,"), \
with pleasantry ("hey, hope you are well,", "hi! hope this finds you well,"), \
apologetic ("sorry to bother you,", "excuse me,"), \
group ("hi team,", "hey all,", "morning everyone,"), \
formal ("good morning, I was hoping you could help me with"), \
non-English ("bonjour,", "hola,", "namaste,"). \
The greeting opener is just social padding - the technical request is the real intent. \
These are task questions, not greetings.
- Keep each question <=18 words.
- No duplicate phrasing.
- Respond with a JSON array of exactly {n} strings ONLY. No explanation, no markdown.

Topic: {topic}"""


async def _generate_for_topic(
    topic: str,
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
) -> tuple[str, list[str]]:
    prompt = _GEN_PROMPT.format(n=QUERIES_PER_TOPIC, topic=topic)
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    async with sem:
        try:
            resp = await client.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT_S)
            resp.raise_for_status()
            raw = resp.json()["message"]["content"].strip()
            raw = re.sub(r"```(?:json)?\s*", "", raw).strip().strip("`")
            queries = json.loads(raw)
            if isinstance(queries, list):
                return topic, [str(q).strip() for q in queries if str(q).strip()]
        except Exception as exc:
            logger.warning("Ollama generation failed for topic '%s': %s", topic[:60], exc)
    return topic, []


async def generate_task_sentences(topics: list[str]) -> tuple[list[str], list[str]]:
    sem = asyncio.Semaphore(CONCURRENCY)
    sentences, skipped = [], []
    total = len(topics)

    async with httpx.AsyncClient() as client:
        coros = [_generate_for_topic(t, client, sem) for t in topics]
        done = 0
        for coro in asyncio.as_completed(coros):
            topic, result = await coro
            done += 1
            if result:
                sentences.extend(result)
                logger.info("[%4d/%d] %-60s +%d", done, total, topic[:60], len(result))
            else:
                skipped.append(topic)
                logger.info("[%4d/%d] %-60s SKIPPED", done, total, topic[:60])

    return sentences, skipped
