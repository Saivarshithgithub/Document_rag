"""
Tests for POST /api/v1/chat.

Covers: all routing branches, prompt construction, error translation, input validation.
No live downstream services required — search_knowledge_base and call_inference are
patched at the function level via conftest fixtures.
"""

import httpx
from unittest.mock import MagicMock

from conftest import mock_kb, mock_inference, kb_response, kb_hit


# ---------------------------------------------------------------------------
# Greeting short-circuit — no KB or inference calls
# ---------------------------------------------------------------------------

def test_greeting_returns_canned_response(client):
    response = client.post("/api/v1/chat", json={"prompt": "Hi"})
    assert response.status_code == 200
    assert "Document RAG" in response.json()["answer"]


def test_greeting_hello(client):
    response = client.post("/api/v1/chat", json={"prompt": "hello"})
    assert response.status_code == 200
    assert "answer" in response.json()


def test_greeting_thanks_short_circuits_before_inference(client):
    # No mocks set up — any real HTTP call would error; confirms short-circuit path.
    response = client.post("/api/v1/chat", json={"prompt": "thanks!"})
    assert response.status_code == 200


def test_greeting_thanks_returns_welcome_response(client):
    response = client.post("/api/v1/chat", json={"prompt": "thanks"})
    assert response.status_code == 200
    assert "welcome" in response.json()["answer"].lower()


def test_greeting_farewell_returns_goodbye_response(client):
    response = client.post("/api/v1/chat", json={"prompt": "bye"})
    assert response.status_code == 200
    answer = response.json()["answer"].lower()
    assert "goodbye" in answer or "bye" in answer


def test_greeting_how_are_you_returns_doing_well_response(client):
    response = client.post("/api/v1/chat", json={"prompt": "how are you"})
    assert response.status_code == 200
    assert "well" in response.json()["answer"].lower()


def test_greeting_identity_returns_document_rag_intro(client):
    response = client.post("/api/v1/chat", json={"prompt": "who are you"})
    assert response.status_code == 200
    assert "Document RAG" in response.json()["answer"]


# ---------------------------------------------------------------------------
# Meta-conversational routing
# ---------------------------------------------------------------------------

def test_meta_conv_with_history_bypasses_kb(client, sample_history):
    with mock_inference(return_value="We discussed Python.") as inf_mock:
        response = client.post("/api/v1/chat", json={
            "prompt": "summarize our conversation",
            "chat_history": sample_history,
        })
    assert response.status_code == 200
    assert response.json()["answer"] == "We discussed Python."
    inf_mock.assert_called_once()


def test_meta_conv_without_history_falls_through_to_kb(client):
    with mock_kb(return_value=kb_response()) as kb_mock:
        with mock_inference(return_value="Paris."):
            response = client.post("/api/v1/chat", json={"prompt": "what did we discuss"})
    assert response.status_code == 200
    kb_mock.assert_called_once()


# ---------------------------------------------------------------------------
# No KB results
# ---------------------------------------------------------------------------

def test_no_kb_no_history_refuses(client, sample_prompt):
    with mock_kb(return_value={"results": []}):
        response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 200
    assert response.json()["answer"] == "I don't know based on the provided information."


def test_no_kb_with_history_uses_history_only_inference(client, sample_history):
    with mock_kb(return_value={"results": []}):
        with mock_inference(return_value="Python is a language.") as inf_mock:
            response = client.post("/api/v1/chat", json={
                "prompt": "Can you repeat that?",
                "chat_history": sample_history,
            })
    assert response.status_code == 200
    assert response.json()["answer"] == "Python is a language."
    inf_mock.assert_called_once()


# ---------------------------------------------------------------------------
# RAG mode
# ---------------------------------------------------------------------------

def test_rag_mode_returns_inference_answer(client, sample_prompt):
    with mock_kb(return_value=kb_response()):
        with mock_inference(return_value="Paris is the capital of France."):
            response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 200
    assert response.json()["answer"] == "Paris is the capital of France."


def test_rag_mode_context_block_forwarded_to_inference(client, sample_prompt):
    hits = [kb_hit(text="The Eiffel Tower is in Paris.", source="travel.pdf")]
    with mock_kb(return_value=kb_response(hits)):
        with mock_inference(return_value="Paris.") as inf_mock:
            client.post("/api/v1/chat", json={"prompt": sample_prompt})
    messages = inf_mock.call_args.args[0]
    system_content = messages[0]["content"]
    assert "The Eiffel Tower is in Paris." in system_content
    assert "CONTEXT:" in system_content


def test_rag_mode_history_capped_at_last_two_turns(client):
    long_history = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "A2"},
    ]
    with mock_kb(return_value=kb_response()):
        with mock_inference(return_value="answer") as inf_mock:
            client.post("/api/v1/chat", json={
                "prompt": "Current question",
                "chat_history": long_history,
            })
    messages = inf_mock.call_args.args[0]
    # system + Q2 + A2 + current user = 4 (only last 2 history turns included)
    assert len(messages) == 4
    assert messages[1]["content"] == "Q2"
    assert messages[2]["content"] == "A2"


def test_rag_mode_uses_history_only_system_prompt_when_no_kb(client, sample_history):
    with mock_kb(return_value={"results": []}):
        with mock_inference(return_value="answer") as inf_mock:
            client.post("/api/v1/chat", json={
                "prompt": "Repeat that",
                "chat_history": sample_history,
            })
    messages = inf_mock.call_args.args[0]
    system_content = messages[0]["content"]
    assert "conversation assistant" in system_content
    assert "CHAT HISTORY" in system_content


# ---------------------------------------------------------------------------
# System tasks
# ---------------------------------------------------------------------------

def test_system_title_generation_bypasses_kb(client):
    with mock_inference(return_value='{"title": "My Chat"}') as inf_mock:
        response = client.post("/api/v1/chat", json={
            "prompt": "Generate a title",
            "task_type": "SYSTEM_TITLE_GENERATION",
        })
    assert response.status_code == 200
    assert response.json()["answer"] == '{"title": "My Chat"}'
    inf_mock.assert_called_once()


def test_system_followup_generation_bypasses_kb(client):
    with mock_inference(return_value='{"followups": ["What else?"]}'):
        response = client.post("/api/v1/chat", json={
            "prompt": "Generate follow-ups",
            "task_type": "SYSTEM_FOLLOWUP_GENERATION",
        })
    assert response.status_code == 200
    assert "answer" in response.json()


def test_system_task_uses_json_system_prompt(client):
    with mock_inference(return_value="{}") as inf_mock:
        client.post("/api/v1/chat", json={
            "prompt": "Generate title",
            "task_type": "SYSTEM_TITLE_GENERATION",
        })
    messages = inf_mock.call_args.args[0]
    system_content = messages[0]["content"]
    assert "JSON" in system_content
    # Only system + user — no history injected
    assert len(messages) == 2


# ---------------------------------------------------------------------------
# History cap — history-only paths
# ---------------------------------------------------------------------------

def test_meta_conv_history_capped_to_max_turns(client):
    """Long histories must be trimmed to history_only_max_turns before inference."""
    long_history = []
    for i in range(15):
        long_history.append({"role": "user", "content": f"Q{i}"})
        long_history.append({"role": "assistant", "content": f"A{i}"})
    with mock_inference(return_value="Summary.") as inf_mock:
        client.post("/api/v1/chat", json={
            "prompt": "summarize our conversation",
            "chat_history": long_history,
        })
    messages = inf_mock.call_args.args[0]
    # system + last 20 history messages (10 turns × 2) + current user = 22
    assert len(messages) == 22


def test_no_kb_path_history_capped_to_max_turns(client, sample_prompt):
    """No-KB fallback path must also cap history before inference."""
    long_history = []
    for i in range(15):
        long_history.append({"role": "user", "content": f"Q{i}"})
        long_history.append({"role": "assistant", "content": f"A{i}"})
    with mock_kb(return_value={"results": []}):
        with mock_inference(return_value="answer") as inf_mock:
            client.post("/api/v1/chat", json={
                "prompt": sample_prompt,
                "chat_history": long_history,
            })
    messages = inf_mock.call_args.args[0]
    # system + last 20 history messages (10 turns × 2) + current user = 22
    assert len(messages) == 22


# ---------------------------------------------------------------------------
# KB over-fetch and dedup capping
# ---------------------------------------------------------------------------

def test_kb_called_with_double_top_k(client, sample_prompt):
    """KB must be queried with top_k*2 to compensate for dedup loss."""
    with mock_kb(return_value=kb_response()) as kb_mock:
        with mock_inference(return_value="answer"):
            client.post("/api/v1/chat", json={"prompt": sample_prompt})
    _, kwargs = kb_mock.call_args
    assert kwargs["top_k"] == 6  # knowledge_base_top_k default 3, so fetch 6


def test_dedup_caps_results_to_top_k(client, sample_prompt):
    """After dedup, results must be capped to knowledge_base_top_k."""
    # Return 4 unique hits (fetch_k=6, but only 4 returned); all distinct.
    hits = [kb_hit(text=f"Fact {i}.", source=f"doc{i}.pdf") for i in range(4)]
    with mock_kb(return_value=kb_response(hits)):
        with mock_inference(return_value="answer") as inf_mock:
            client.post("/api/v1/chat", json={"prompt": sample_prompt})
    messages = inf_mock.call_args.args[0]
    # CONTEXT block should contain at most 3 chunks (knowledge_base_top_k default)
    system_content = messages[0]["content"]
    assert system_content.count("Fact") == 3


# ---------------------------------------------------------------------------
# Error propagation — inference-svc
# ---------------------------------------------------------------------------

def test_inference_timeout_returns_504(client, sample_prompt):
    with mock_kb(return_value=kb_response()):
        with mock_inference(side_effect=httpx.TimeoutException("timed out")):
            response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 504
    assert response.json()["detail"] == "Downstream service timed out"


def test_inference_unreachable_returns_503(client, sample_prompt):
    with mock_kb(return_value=kb_response()):
        with mock_inference(side_effect=httpx.RequestError("refused", request=MagicMock())):
            response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 503
    assert response.json()["detail"] == "Downstream service unavailable"


def test_inference_http_error_returns_502(client, sample_prompt):
    err_resp = MagicMock()
    err_resp.status_code = 502
    err_resp.text = "bad gateway"
    with mock_kb(return_value=kb_response()):
        with mock_inference(side_effect=httpx.HTTPStatusError("502", request=MagicMock(), response=err_resp)):
            response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 502
    assert response.json()["detail"] == "Downstream service returned an error"


# ---------------------------------------------------------------------------
# Error propagation — embedding-svc (KB search)
# ---------------------------------------------------------------------------

def test_kb_timeout_returns_504(client, sample_prompt):
    with mock_kb(side_effect=httpx.TimeoutException("kb timed out")):
        response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 504


def test_kb_unreachable_returns_503(client, sample_prompt):
    with mock_kb(side_effect=httpx.RequestError("refused", request=MagicMock())):
        response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 503


def test_kb_http_error_returns_502(client, sample_prompt):
    err_resp = MagicMock()
    err_resp.status_code = 503
    err_resp.text = "embedding down"
    with mock_kb(side_effect=httpx.HTTPStatusError("503", request=MagicMock(), response=err_resp)):
        response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 502


# ---------------------------------------------------------------------------
# Deduplication — identical content
# ---------------------------------------------------------------------------

def test_dedup_removes_identical_kb_results(client, sample_prompt):
    """Two results with the same text fingerprint must be deduplicated to one."""
    shared_text = "Paris is the capital of France."
    hits = [
        kb_hit(text=shared_text, source="doc1.pdf"),
        kb_hit(text=shared_text, source="doc2.pdf"),  # duplicate — same first 200 chars
        kb_hit(text="Completely different fact.", source="doc3.pdf"),
    ]
    with mock_kb(return_value=kb_response(hits)):
        with mock_inference(return_value="answer") as inf_mock:
            client.post("/api/v1/chat", json={"prompt": sample_prompt})
    messages = inf_mock.call_args.args[0]
    system_content = messages[0]["content"]
    # Shared text appears once, not twice
    assert system_content.count(shared_text) == 1
    assert "Completely different fact." in system_content


def test_kb_results_with_empty_text_are_filtered(client, sample_prompt):
    """KB results with blank text must be excluded from RAG context."""
    hits = [
        kb_hit(text="", source="empty.pdf"),
        kb_hit(text="   ", source="whitespace.pdf"),
        kb_hit(text="Real content here.", source="real.pdf"),
    ]
    with mock_kb(return_value=kb_response(hits)):
        with mock_inference(return_value="answer") as inf_mock:
            client.post("/api/v1/chat", json={"prompt": sample_prompt})
    messages = inf_mock.call_args.args[0]
    system_content = messages[0]["content"]
    assert "Real content here." in system_content
    assert "empty.pdf" not in system_content
    assert "whitespace.pdf" not in system_content


# ---------------------------------------------------------------------------
# Unexpected exception → 500
# ---------------------------------------------------------------------------

def test_unexpected_exception_returns_500(client, sample_prompt):
    """Any non-httpx exception must fall through to the 500 handler."""
    with mock_kb(side_effect=RuntimeError("unexpected internal error")):
        response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal Orchestrator Error"


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_missing_prompt_returns_422(client):
    response = client.post("/api/v1/chat", json={})
    assert response.status_code == 422


def test_empty_prompt_returns_422(client):
    response = client.post("/api/v1/chat", json={"prompt": ""})
    assert response.status_code == 422


def test_wrong_prompt_type_returns_422(client):
    response = client.post("/api/v1/chat", json={"prompt": 123})
    assert response.status_code == 422


def test_non_json_body_returns_422(client):
    response = client.post(
        "/api/v1/chat",
        content="not json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_chat_history_defaults_to_empty(client):
    with mock_kb(return_value={"results": []}):
        response = client.post("/api/v1/chat", json={"prompt": "What is 2+2?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "I don't know based on the provided information."


# ---------------------------------------------------------------------------
# Response shape
# ---------------------------------------------------------------------------

def test_response_always_contains_answer_key(client, sample_prompt):
    with mock_kb(return_value=kb_response()):
        with mock_inference(return_value="Paris."):
            response = client.post("/api/v1/chat", json={"prompt": sample_prompt})
    assert response.status_code == 200
    assert "answer" in response.json()
