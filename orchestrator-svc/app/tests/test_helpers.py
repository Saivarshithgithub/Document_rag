"""
Unit tests for pure helper functions in the services layer.

These functions have no HTTP dependencies and are tested in isolation.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from conftest import kb_hit
from config.settings import settings
from models.schemas import ChatMessage
from services.classifiers import Classifier
from services.clients import is_retryable
from services.kb_retrieval import fetch_and_clean_kb
from services.prompt_builder import build_search_query, cap_history
from services.responses import REFUSAL, canned_response_for


_classifier = Classifier(
    model_path=settings.classifier_model_path,
    confidence_threshold=settings.classifier_confidence_threshold,
)


def _build_history(*pairs):
    """Build a List[ChatMessage] from (role, content) pairs."""
    return [ChatMessage(role=r, content=c) for r, c in pairs]


# ---------------------------------------------------------------------------
# build_search_query
# ---------------------------------------------------------------------------

def test_short_prompt_with_history_prepends_last_user_turn():
    history = _build_history(("user", "show licenses"), ("assistant", "Here are the licenses."))
    result = build_search_query("how do i delete?", history)
    assert result == "show licenses how do i delete?"


def test_long_prompt_returned_unchanged():
    history = _build_history(("user", "prior context here"))
    long = "How do I configure the license manager in production environments?"
    result = build_search_query(long, history)
    assert result == long


def test_no_history_returns_prompt_unchanged():
    result = build_search_query("short query", [])
    assert result == "short query"


def test_no_prior_user_turn_in_history_returns_prompt():
    history = _build_history(("assistant", "Hello"))
    result = build_search_query("follow up", history)
    assert result == "follow up"


def test_uses_most_recent_user_turn():
    history = _build_history(
        ("user", "first question"),
        ("assistant", "first answer"),
        ("user", "second question"),
        ("assistant", "second answer"),
    )
    result = build_search_query("how?", history)
    assert result.startswith("second question")


# ---------------------------------------------------------------------------
# Classifier.classify — per-class smoke tests
# ---------------------------------------------------------------------------

def test_classify_greeting_hi():
    assert _classifier.classify("hi") == Classifier.GREETING


def test_classify_greeting_hello():
    assert _classifier.classify("hello") == Classifier.GREETING


def test_classify_greeting_good_morning():
    assert _classifier.classify("good morning") == Classifier.GREETING


def test_classify_greeting_case_insensitive():
    assert _classifier.classify("HELLO") == Classifier.GREETING


def test_classify_greeting_with_suffix():
    assert _classifier.classify("hello there") == Classifier.GREETING


def test_classify_thanks():
    assert _classifier.classify("thanks") == Classifier.THANKS


def test_classify_thank_you():
    assert _classifier.classify("thank you") == Classifier.THANKS


def test_classify_thanks_a_lot():
    assert _classifier.classify("thanks a lot") == Classifier.THANKS


def test_classify_farewell_bye():
    assert _classifier.classify("bye") == Classifier.FAREWELL


def test_classify_farewell_goodbye():
    assert _classifier.classify("goodbye") == Classifier.FAREWELL


def test_classify_farewell_see_you_later():
    assert _classifier.classify("see you later") == Classifier.FAREWELL


def test_classify_how_are_you():
    assert _classifier.classify("how are you") == Classifier.HOW_ARE_YOU


def test_classify_how_are_you_doing():
    assert _classifier.classify("how are you doing") == Classifier.HOW_ARE_YOU


def test_classify_hows_it_going():
    assert _classifier.classify("how's it going") == Classifier.HOW_ARE_YOU


def test_classify_identity_who_are_you():
    assert _classifier.classify("who are you") == Classifier.IDENTITY


def test_classify_identity_what_can_you_do():
    assert _classifier.classify("what can you do") == Classifier.IDENTITY


def test_classify_identity_introduce_yourself():
    assert _classifier.classify("introduce yourself") == Classifier.IDENTITY


def test_classify_meta_conv_summarize():
    assert _classifier.classify("summarize our conversation") == Classifier.META_CONVERSATIONAL


def test_classify_meta_conv_what_did_we_discuss():
    assert _classifier.classify("what did we discuss") == Classifier.META_CONVERSATIONAL


def test_classify_meta_conv_recap():
    assert _classifier.classify("recap") == Classifier.META_CONVERSATIONAL


def test_classify_meta_conv_what_did_you_say():
    assert _classifier.classify("what did you just say") == Classifier.META_CONVERSATIONAL


def test_classify_task_factual_question():
    assert _classifier.classify("What is the capital of France?") == Classifier.TASK


def test_classify_task_technical():
    assert _classifier.classify("show me the config file") == Classifier.TASK


def test_classify_task_embedded_greeting():
    assert _classifier.classify("Hi, how do I configure OSPF?") == Classifier.TASK


def test_classify_task_three_word_suffix_after_greeting():
    assert _classifier.classify("hey can you help me?") == Classifier.TASK


# ---------------------------------------------------------------------------
# canned_response_for
# ---------------------------------------------------------------------------

def test_canned_response_greeting_returns_document_rag_intro():
    response = canned_response_for(Classifier.GREETING)
    assert response is not None
    assert "Document RAG" in response


def test_canned_response_thanks_returns_welcome():
    response = canned_response_for(Classifier.THANKS)
    assert response is not None
    assert "welcome" in response.lower()


def test_canned_response_farewell_returns_goodbye():
    response = canned_response_for(Classifier.FAREWELL)
    assert response is not None
    assert "goodbye" in response.lower() or "bye" in response.lower()


def test_canned_response_how_are_you_returns_well():
    response = canned_response_for(Classifier.HOW_ARE_YOU)
    assert response is not None
    assert "well" in response.lower()


def test_canned_response_identity_returns_document_rag():
    response = canned_response_for(Classifier.IDENTITY)
    assert response is not None
    assert "Document RAG" in response


def test_canned_response_meta_conv_returns_none():
    assert canned_response_for(Classifier.META_CONVERSATIONAL) is None


def test_canned_response_task_returns_none():
    assert canned_response_for(Classifier.TASK) is None


def test_canned_response_unknown_label_returns_none():
    assert canned_response_for("not_a_real_label") is None


def test_refusal_constant_present():
    assert isinstance(REFUSAL, str) and REFUSAL


# ---------------------------------------------------------------------------
# fetch_and_clean_kb — dedup + cap + over-fetch
# ---------------------------------------------------------------------------

def test_fetch_and_clean_kb_dedupes_identical_text():
    shared = "Paris is the capital of France."
    raw = {"results": [
        kb_hit(shared, "a.pdf"),
        kb_hit(shared, "b.pdf"),
        kb_hit("Different fact.", "c.pdf"),
    ]}
    with patch("services.kb_retrieval.search_knowledge_base", AsyncMock(return_value=raw)):
        result = asyncio.run(fetch_and_clean_kb("query", [], top_k=3))
    assert len(result) == 2


def test_fetch_and_clean_kb_filters_empty_text():
    raw = {"results": [
        kb_hit("", "empty.pdf"),
        kb_hit("   ", "whitespace.pdf"),
        kb_hit("Real content.", "real.pdf"),
    ]}
    with patch("services.kb_retrieval.search_knowledge_base", AsyncMock(return_value=raw)):
        result = asyncio.run(fetch_and_clean_kb("query", [], top_k=3))
    assert len(result) == 1
    assert result[0]["metadata"]["text"] == "Real content."


def test_fetch_and_clean_kb_caps_to_top_k():
    raw = {"results": [kb_hit(f"Fact {i}.", f"doc{i}.pdf") for i in range(6)]}
    with patch("services.kb_retrieval.search_knowledge_base", AsyncMock(return_value=raw)):
        result = asyncio.run(fetch_and_clean_kb("query", [], top_k=3))
    assert len(result) == 3


def test_fetch_and_clean_kb_over_fetches_double_top_k():
    raw = {"results": []}
    with patch("services.kb_retrieval.search_knowledge_base", AsyncMock(return_value=raw)) as mock:
        asyncio.run(fetch_and_clean_kb("query", [], top_k=3))
    _, kwargs = mock.call_args
    assert kwargs["top_k"] == 6


def test_fetch_and_clean_kb_handles_metadata_none():
    raw = {"results": [
        {"metadata": None},
        kb_hit("Real content.", "real.pdf"),
    ]}
    with patch("services.kb_retrieval.search_knowledge_base", AsyncMock(return_value=raw)):
        result = asyncio.run(fetch_and_clean_kb("query", [], top_k=3))
    assert len(result) == 1


# ---------------------------------------------------------------------------
# cap_history
# ---------------------------------------------------------------------------

def test_cap_history_within_limit_returned_unchanged():
    history = _build_history(("user", "Q1"), ("assistant", "A1"), ("user", "Q2"), ("assistant", "A2"))
    assert cap_history(history, max_turns=3) == history


def test_cap_history_trims_to_max_turns():
    history = _build_history(
        ("user", "Q1"), ("assistant", "A1"),
        ("user", "Q2"), ("assistant", "A2"),
        ("user", "Q3"), ("assistant", "A3"),
    )
    result = cap_history(history, max_turns=2)
    assert len(result) == 4
    assert result[0].content == "Q2"
    assert result[-1].content == "A3"


def test_cap_history_empty_returns_empty():
    assert cap_history([], max_turns=5) == []


def test_cap_history_max_turns_zero_returns_empty():
    history = _build_history(("user", "Q1"), ("assistant", "A1"))
    assert cap_history(history, max_turns=0) == []


def test_cap_history_exact_limit_returned_unchanged():
    history = _build_history(("user", "Q1"), ("assistant", "A1"))
    assert cap_history(history, max_turns=1) == history


# ---------------------------------------------------------------------------
# is_retryable
# ---------------------------------------------------------------------------

def test_is_retryable_connect_error():
    assert is_retryable(httpx.ConnectError("refused")) is True


def test_is_retryable_timeout_not_retryable():
    assert is_retryable(httpx.TimeoutException("timed out")) is False


def test_is_retryable_502():
    resp = MagicMock()
    resp.status_code = 502
    assert is_retryable(httpx.HTTPStatusError("502", request=MagicMock(), response=resp)) is True


def test_is_retryable_503():
    resp = MagicMock()
    resp.status_code = 503
    assert is_retryable(httpx.HTTPStatusError("503", request=MagicMock(), response=resp)) is True


def test_is_retryable_404_not_retryable():
    resp = MagicMock()
    resp.status_code = 404
    assert is_retryable(httpx.HTTPStatusError("404", request=MagicMock(), response=resp)) is False


def test_is_retryable_500_not_retryable():
    resp = MagicMock()
    resp.status_code = 500
    assert is_retryable(httpx.HTTPStatusError("500", request=MagicMock(), response=resp)) is False


# ---------------------------------------------------------------------------
# Classifier reload watcher (auto-reload on PVC model file change)
# ---------------------------------------------------------------------------

def _make_classifier_with_model_file(tmp_path, content_obj):
    """Build a Classifier whose model_path points at a real file on disk."""
    import joblib
    model_file = tmp_path / "model.joblib"
    joblib.dump(content_obj, model_file)
    return Classifier(
        model_path=str(model_file),
        confidence_threshold=settings.classifier_confidence_threshold,
    ), model_file


def test_reload_noop_when_mtime_unchanged(tmp_path):
    """If the model file mtime hasn't advanced, _check_and_reload is a no-op."""
    clf, _ = _make_classifier_with_model_file(tmp_path, MagicMock())
    original_model = clf._model
    clf._check_and_reload()
    assert clf._model is original_model  # exact same object reference


def test_reload_swaps_model_when_mtime_advances(tmp_path):
    """When the mtime changes on disk, the in-memory model is reloaded."""
    import joblib
    import os
    clf, model_file = _make_classifier_with_model_file(tmp_path, MagicMock())
    original_model = clf._model
    original_mtime = clf._last_mtime

    # Write a different object and bump mtime well into the future.
    new_obj = MagicMock()
    joblib.dump(new_obj, model_file)
    os.utime(model_file, (original_mtime + 100, original_mtime + 100))

    clf._check_and_reload()
    assert clf._model is not original_model       # swap happened
    assert clf._last_mtime > original_mtime       # mtime advanced


def test_reload_keeps_old_model_when_load_fails(tmp_path):
    """If joblib.load raises, the old in-memory model is preserved."""
    clf, model_file = _make_classifier_with_model_file(tmp_path, MagicMock())
    original_model = clf._model

    # Corrupt the file and bump mtime so the watcher tries to reload it.
    model_file.write_bytes(b"not a valid joblib file")
    import os
    new_mtime = clf._last_mtime + 100
    os.utime(model_file, (new_mtime, new_mtime))

    clf._check_and_reload()  # must not raise
    assert clf._model is original_model  # unchanged - kept the working model


def test_reload_silent_when_file_missing(tmp_path):
    """If the model file disappears, _check_and_reload is a silent no-op."""
    clf, model_file = _make_classifier_with_model_file(tmp_path, MagicMock())
    original_model = clf._model
    model_file.unlink()
    clf._check_and_reload()  # must not raise
    assert clf._model is original_model
