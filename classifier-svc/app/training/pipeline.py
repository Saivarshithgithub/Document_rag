"""
sklearn pipeline construction + training.

  build_pipeline()                    — TF-IDF (1-2gram, sublinear_tf) + LogisticRegression
                                        with class_weight='balanced'. Identical pipeline used
                                        across train + CV evaluation.

  train_model(sentences, labels)      — Fits the pipeline, prints per-class counts, returns
                                        the trained classifier ready for joblib.dump().
"""

from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from config.logger import get_logger

logger = get_logger("classifier-svc.pipeline")


def build_pipeline():
    return make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            analyzer="word",
        ),
        LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
        ),
    )


def train_model(sentences: list[str], labels: list[str]):
    counts = Counter(labels)
    pretty = " | ".join(f"{cls}={n}" for cls, n in sorted(counts.items()))
    logger.info("Dataset: %d sentences  (%s)", len(sentences), pretty)
    clf = build_pipeline()
    clf.fit(sentences, labels)
    return clf
