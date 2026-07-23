"""
Training-time evaluation + post-train probe suite.

  evaluate(clf, sentences, labels)   — Stratified 5-fold CV (f1_macro), per-class
                                       classification report, per-class mean confidence
                                       on the training set (helps tune the threshold).

  run_probes(clf, probes)             — Runs a held-out (input, expected_label) suite,
                                       prints a per-probe pass/fail row, flags any prediction
                                       with confidence below CONFIDENCE_THRESHOLD as [LOW].
                                       [LOW] failures would route as 'task' in production
                                       (orchestrator-svc falls back to task on low confidence).
"""

import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score

from config.logger import get_logger
from config.settings import CONFIDENCE_THRESHOLD

logger = get_logger("classifier-svc.evaluation")


def evaluate(clf, sentences: list[str], labels: list[str]) -> None:
    """5-fold CV evaluation + classification report on a freshly-fit pipeline.
    clf is the text-classification model (TF-IDF + Logistic Regression).
    sentences and labels are the raw text inputs (X) and their true categories (Y).
    """
    # StratifiedKFold randomly shuffles and splits the dataset into 5 distinct folds,
    # keeping the same percentage of each class label across all splits.
    # random_state=42 makes the shuffle deterministic for repeatable testing.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # f1_macro weights each class equally - critical when minority classes are
    # ~10x smaller than the task class but need equal evaluation weight.
    f1 = cross_val_score(clf, sentences, labels, cv=cv, scoring="f1_macro")
    logger.info("Stratified 5-fold CV F1 (macro): %.3f +/- %.3f", f1.mean(), f1.std())
    logger.info("Per-fold scores: %s", [f"{s:.3f}" for s in f1])

    preds = clf.predict(sentences)
    target_names = sorted(set(labels))
    logger.info(
        "Train-set classification report:\n%s",
        classification_report(labels, preds, target_names=target_names, zero_division=0),
    )

    proba = clf.predict_proba(sentences)
    classes = clf.classes_
    labels_arr = np.array(labels)
    logger.info("Per-class mean confidence (on training set):")
    for i, cls in enumerate(classes):
        cls_mask = labels_arr == cls
        if cls_mask.any():
            mean_conf = proba[cls_mask, i].mean()
            logger.info("  %-22s %.3f  (n=%d)", cls, mean_conf, cls_mask.sum())


def run_probes(clf, probes: list[tuple[str, str]]) -> None:
    header = f"{'Input':<58} {'Expected':<22} {'Got':<22} {'Conf':>6}  "
    logger.info(header)
    logger.info("-" * 116)
    correct = 0
    for text, expected in probes:
        predicted, confidence = _predict(clf, text)
        ok = "OK" if predicted == expected else "FAIL"
        flag = " [LOW]" if confidence < CONFIDENCE_THRESHOLD else ""
        logger.info(
            "%-58s %-22s %-22s %5.2f  %s%s",
            text, expected, predicted, confidence, ok, flag,
        )
        correct += predicted == expected
    logger.info("Probe accuracy: %d/%d", correct, len(probes))


def _predict(clf, text: str) -> tuple[str, float]:
    proba = clf.predict_proba([text])[0]
    idx = proba.argmax()
    return clf.classes_[idx], float(proba[idx])
