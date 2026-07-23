"""
Multi-class intent classifier for the Orchestrator Service.

Returns one of 7 labels (GREETING / THANKS / FAREWELL / HOW_ARE_YOU / IDENTITY /
META_CONVERSATIONAL / TASK). Greeting-family labels short-circuit to canned responses
upstream; meta_conversational with chat history routes to history-only inference;
TASK and any low-confidence prediction route through the KB search pipeline.

If the model file is absent, classify() returns TASK for everything - the safe
failure mode (queries reach KB search rather than being silently absorbed by a
canned response).

The Classifier also exposes a polling reload watcher (start_reload_watcher) so
that a new model artifact written by classifier-svc to the shared PVC is picked
up automatically, without requiring a pod restart.
"""

import asyncio
from pathlib import Path

import joblib

from config.logger import get_logger

logger = get_logger("orchestrator-svc")


class Classifier:
    """TF-IDF + LogisticRegression intent classifier with auto-reload support."""

    # Public label constants - referenced by routes.py and services.responses.
    GREETING            = "greeting"
    THANKS              = "thanks"
    FAREWELL            = "farewell"
    HOW_ARE_YOU         = "how_are_you"
    IDENTITY            = "identity"
    META_CONVERSATIONAL = "meta_conversational"
    TASK                = "task"

    def __init__(self, model_path: str, confidence_threshold: float) -> None:
        self._confidence_threshold = confidence_threshold
        self._path = Path(model_path)
        self._last_mtime: float | None = None
        if self._path.exists():
            self._model = joblib.load(self._path)
            self._last_mtime = self._path.stat().st_mtime
            logger.info("Intent classifier loaded from %s", self._path)
        else:
            self._model = None
            logger.warning(
                "Classifier model not found at %s - all queries will route to KB",
                self._path,
            )

    def classify(self, prompt: str) -> str:
        if self._model is None:
            return self.TASK
        proba = self._model.predict_proba([prompt])[0]
        idx = proba.argmax()
        label = self._model.classes_[idx]
        conf = float(proba[idx])
        if conf < self._confidence_threshold:
            logger.info(
                "CLASSIFIER | label=%s | conf=%.2f | LOW_CONF -> routed as task | prompt=%r",
                label, conf, prompt[:120],
            )
            return self.TASK
        logger.info(
            "CLASSIFIER | label=%s | conf=%.2f | prompt=%r",
            label, conf, prompt[:120],
        )
        return label

    def start_reload_watcher(self, interval_seconds: float) -> asyncio.Task:
        """
        Spawn a background asyncio task that polls the model file's mtime every
        `interval_seconds` and atomically reloads the in-memory classifier when
        the file changes. Returns the asyncio.Task so the caller can cancel it
        on shutdown.

        Designed for the classifier-svc CronJob -> orchestrator-svc handoff:
        when a new training run writes a fresh joblib to the shared PVC, the
        orchestrator picks it up within ~interval_seconds with zero downtime
        (no pod restart, no dropped requests - in-flight requests finish on the
        old model, subsequent requests use the new one).
        """
        async def _watch() -> None:
            logger.info(
                "Model reload watcher started (path=%s, interval=%.1fs)",
                self._path, interval_seconds,
            )
            while True:
                try:
                    await asyncio.sleep(interval_seconds)
                    self._check_and_reload()
                except asyncio.CancelledError:
                    logger.info("Model reload watcher stopped")
                    raise
                except Exception as exc:
                    logger.warning("Reload watcher iteration failed: %s", exc)

        return asyncio.create_task(_watch(), name="classifier-reload-watcher")

    def _check_and_reload(self) -> None:
        """Reload the model from disk iff its mtime has advanced. File-local."""
        if not self._path.exists():
            return
        mtime = self._path.stat().st_mtime
        if self._last_mtime is not None and mtime == self._last_mtime:
            return
        try:
            new_model = joblib.load(self._path)
        except Exception as exc:
            logger.warning(
                "New model file detected at %s but joblib.load failed: %s "
                "(keeping previous in-memory model)",
                self._path, exc,
            )
            return
        # Atomic swap: Python attribute assignment is atomic for simple bindings,
        # so in-flight classify() calls either see the old or the new model end
        # to end - never a half-loaded state.
        self._model = new_model
        self._last_mtime = mtime
        logger.info("Reloaded classifier model from %s (mtime change detected)", self._path)
