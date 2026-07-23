#!/usr/bin/env python3
"""
classifier_train.py — multi-class intent classifier training entry point
=========================================================================
Runs as a Kubernetes CronJob (classifier-svc) in the document-rag namespace.

Classifies user prompts into one of 7 intent labels:
  greeting / thanks / farewell / how_are_you / identity / meta_conversational / task

Greeting-family labels (greeting/thanks/farewell/how_are_you/identity) short-circuit
to canned responses in the orchestrator; meta_conversational with chat history routes
to history-only inference; task and any low-confidence prediction route through KB.

This file is dispatch-only - it sequences the 5 training stages. Heavy lifting lives in:
  config/settings.py                    - env-driven paths, Ollama config, thresholds, caps
  config/logger.py                      - logging configuration + get_logger()
  data/intents.py                       - LABELED_SENTENCES, GREETING_OPENERS, TASK_PATTERNS, PROBES
  data/pdf_extraction.py                - scan_pdfs + per-pdf-type extractors
  services/sentence_generator.py        - async task sentence generation via Ollama (network)
  services/synthetic_pair_generator.py  - synthetic greeting+task pair construction (pure data, no LLM)
  services/cache_handler.py             - accumulative cache I/O with deferred commit
  training/pipeline.py                  - sklearn pipeline + fit
  training/evaluation.py                - CV evaluation, classification report, probe suite

Stages:
  1. Scan PDF_INPUT_DIR — extract topics from all PDFs
  2. Load cache — determine which topics are new (not yet generated)
  3. Generate — call Ollama for new topics only (accumulative)
  4. Train    — TF-IDF (1-2gram) + LogisticRegression, stratified 5-fold CV
  5. Evaluate — per-class F1, classification report, per-class mean confidence
  6. Test     — fixed probe suite across all 7 classes
"""

import asyncio
import random
import sys

import joblib

from config.logger import configure_logging, get_logger
from config.settings import (
    CONCURRENCY,
    MODEL_PATH,
    OLLAMA_MODEL,
    QUERIES_PER_TOPIC,
    TASK_CAP,
)
from data.intents import GREETING_OPENERS, LABELED_SENTENCES, PROBES, TASK_PATTERNS
from data.pdf_extraction import scan_pdfs
from services.cache_handler import CacheHandler
from services.sentence_generator import generate_task_sentences
from services.synthetic_pair_generator import generate_greeting_task_pairs
from training.evaluation import evaluate, run_probes
from training.pipeline import train_model

configure_logging()
logger = get_logger("classifier-svc.train")


def _stage(title: str) -> None:
    logger.info("== %s ==", title)


async def main() -> None:
    cache = CacheHandler()

    # ── 1. Scan PDFs ─────────────────────────────────────────────────────────
    _stage("Stage 1 - Scan PDFs for topics")
    all_topics = scan_pdfs()
    logger.info("Total topics extracted: %d", len(all_topics))

    if not all_topics:
        logger.error("No topics found - nothing to train on. Exiting.")
        sys.exit(1)

    # ── 2. Accumulative Ollama generation ────────────────────────────────────
    # NOTE: This stage stages a cache update IN MEMORY. The on-disk cache file is
    # only updated after the model artifact is written successfully (Stage 3). If
    # the pod fails between Ollama generation and model write, the next run will
    # regenerate cleanly instead of operating on partially-updated cache state.
    _stage("Stage 2 - Generate task sentences (accumulative)")
    all_task_sentences = await _load_or_generate_task_sentences(all_topics, cache)

    # ── Assemble multi-class dataset ─────────────────────────────────────────
    sentences, labels = _assemble_dataset(all_task_sentences)

    # ── 3. Train + write model ───────────────────────────────────────────────
    _stage("Stage 3 - Train classifier")
    clf = train_model(sentences, labels)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    logger.info("Model saved -> %s", MODEL_PATH)

    # Model artifact is durable. Now it is safe to persist the cache update so the
    # next run skips Ollama for the topics included in this model.
    cache.commit()

    # ── 4. Evaluate ──────────────────────────────────────────────────────────
    _stage("Stage 4 - Evaluate")
    evaluate(clf, sentences, labels)

    # ── 5. Probe tests ───────────────────────────────────────────────────────
    _stage("Stage 5 - Probe tests")
    run_probes(clf, PROBES)


async def _load_or_generate_task_sentences(
    all_topics: list[str],
    cache: CacheHandler,
) -> list[str]:
    """
    Load cached task sentences, ask Ollama for any new topics, and stage the
    updated cache in memory (commit deferred until after the model is written).
    """
    existing_task_sentences, topics_generated = cache.load()

    new_topics = [t for t in all_topics if t not in topics_generated]
    logger.info(
        "New topics to generate: %d (skipping %d already cached)",
        len(new_topics), len(all_topics) - len(new_topics),
    )

    if not new_topics:
        logger.info("All topics already cached - skipping Ollama, retraining on existing data")
        return existing_task_sentences

    logger.info(
        "Calling Ollama (%s) - %d topics, concurrency=%d, %d queries each",
        OLLAMA_MODEL, len(new_topics), CONCURRENCY, QUERIES_PER_TOPIC,
    )
    new_task_sentences, new_skipped = await generate_task_sentences(new_topics)
    logger.info("Generated: %d new sentences (skipped %d topics)",
                len(new_task_sentences), len(new_skipped))

    all_task_sentences = existing_task_sentences + new_task_sentences
    all_topics_generated = list(topics_generated | (set(new_topics) - set(new_skipped)))
    cache.stage_pending(
        task_sentences=all_task_sentences,
        topics_generated=all_topics_generated,
        skipped=new_skipped,
    )
    return all_task_sentences


def _assemble_dataset(all_task_sentences: list[str]) -> tuple[list[str], list[str]]:
    """Combine LABELED_SENTENCES + synthetic greeting+task pairs + TASK_PATTERNS into (X, y)."""
    greeting_task_pairs = generate_greeting_task_pairs(all_task_sentences)
    all_task = all_task_sentences + greeting_task_pairs
    logger.info(
        "Synthetic greeting+task pairs: %d (%d openers x 8 sentences)",
        len(greeting_task_pairs), len(GREETING_OPENERS),
    )

    # Cap task corpus to keep the task:minority ratio at ~10:1, preserving
    # minority-class probability calibration even with class_weight='balanced'.
    # Deterministic seed: identical input data produces an identical subsample,
    # which keeps model artifacts reproducible across reruns and lets us A/B
    # corpus additions cleanly (only the corpus changes, not the sampling).
    # Growing the input pool (new PDFs -> new cache entries) naturally changes
    # the sample because random.sample picks indices into a larger list.
    random.seed(42)
    if len(all_task) > TASK_CAP:
        before = len(all_task)
        all_task = random.sample(all_task, TASK_CAP)
        logger.info("Task corpus subsampled: %d -> %d (cap=%d)", before, len(all_task), TASK_CAP)

    # Append after subsampling so curated counter-examples are always present.
    all_task = all_task + TASK_PATTERNS
    logger.info(
        "Task patterns appended: +%d (counter-examples for known misroutes)",
        len(TASK_PATTERNS),
    )

    sentences: list[str] = []
    labels: list[str] = []
    for label, examples in LABELED_SENTENCES.items():
        sentences.extend(examples)
        labels.extend([label] * len(examples))
    sentences.extend(all_task)
    labels.extend(["task"] * len(all_task))
    return sentences, labels


if __name__ == "__main__":
    asyncio.run(main())
