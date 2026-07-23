"""
Environment-driven configuration for classifier-svc.

All paths default to in-repo locations for local dev; the CronJob overrides them
via env vars to point at the PVC mount (/data/..., /models/...).
"""

import os
from pathlib import Path

_BASE_DIR = Path(__file__).resolve().parent.parent  # app/

# ── filesystem paths ──────────────────────────────────────────────────────────
PDF_INPUT_DIR = Path(os.environ.get("PDF_INPUT_DIR",     str(_BASE_DIR)))
CACHE_PATH    = Path(os.environ.get("CACHE_PATH",        str(_BASE_DIR / "dataset_cache.json")))
MODEL_PATH    = Path(os.environ.get("MODEL_OUTPUT_PATH", str(_BASE_DIR / "greeting_classifier.joblib")))

# ── ollama ────────────────────────────────────────────────────────────────────
OLLAMA_URL        = "http://localhost:11434/api/chat"
OLLAMA_MODEL      = os.environ.get("OLLAMA_MODEL", "phi3")
OLLAMA_TIMEOUT_S  = 180.0
CONCURRENCY       = 3
QUERIES_PER_TOPIC = 5
CLI_SAMPLE_SIZE   = 50

# ── classifier ────────────────────────────────────────────────────────────────
# 7-way split → max-class probability mass is naturally lower than binary.
CONFIDENCE_THRESHOLD = 0.45

# Cap task corpus to keep task:minority ratio ≤ ~10:1 — preserves minority-class
# probability calibration even with class_weight='balanced'.
TASK_CAP = 2500
