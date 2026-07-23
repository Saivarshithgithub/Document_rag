"""
Tests for POST /api/v1/generate.

Covers: happy path, all three error translations, input validation edge cases.
No live Ollama instance required — httpx is mocked via conftest fixtures.
"""

import httpx
from unittest.mock import MagicMock

from conftest import mock_ollama_chat, ollama_response


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_generate_returns_answer(client, sample_messages):
    with mock_ollama_chat(return_value=ollama_response("  4  ")):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "4"
    assert "model" in data


def test_generate_returns_model_name(client, sample_messages):
    with mock_ollama_chat(return_value=ollama_response("Paris")):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.status_code == 200
    assert isinstance(response.json()["model"], str)
    assert len(response.json()["model"]) > 0


def test_generate_multi_turn_messages(client):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "What is 2+2?"},
    ]
    with mock_ollama_chat(return_value=ollama_response("4")):
        response = client.post("/api/v1/generate", json={"messages": messages})

    assert response.status_code == 200
    assert response.json()["answer"] == "4"


def test_generate_strips_whitespace_from_answer(client, sample_messages):
    with mock_ollama_chat(return_value=ollama_response("\n\n  answer with padding  \n")):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.json()["answer"] == "answer with padding"


# ---------------------------------------------------------------------------
# Timeout → 504
# ---------------------------------------------------------------------------

def test_generate_timeout_returns_504(client, sample_messages):
    with mock_ollama_chat(side_effect=httpx.TimeoutException("timed out")):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.status_code == 504
    assert response.json()["detail"] == "Inference timed out"


# ---------------------------------------------------------------------------
# Ollama unreachable → 503
# ---------------------------------------------------------------------------

def test_generate_unreachable_returns_503(client, sample_messages):
    with mock_ollama_chat(
        side_effect=httpx.RequestError("connection refused", request=MagicMock())
    ):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama unavailable"


# ---------------------------------------------------------------------------
# Ollama HTTP error → 502
# ---------------------------------------------------------------------------

def test_generate_ollama_error_returns_502(client, sample_messages):
    error_resp = MagicMock()
    error_resp.status_code = 500
    error_resp.text = "internal server error"

    mock_resp = ollama_response("")
    mock_resp.raise_for_status = lambda: (_ for _ in ()).throw(
        httpx.HTTPStatusError("500", request=MagicMock(), response=error_resp)
    )

    with mock_ollama_chat(return_value=mock_resp):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.status_code == 502
    assert response.json()["detail"] == "Ollama returned an error"


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_generate_rejects_missing_messages(client):
    response = client.post("/api/v1/generate", json={})
    assert response.status_code == 422


def test_generate_rejects_empty_messages_list(client):
    response = client.post("/api/v1/generate", json={"messages": []})
    assert response.status_code == 422


def test_generate_rejects_wrong_type_for_messages(client):
    response = client.post("/api/v1/generate", json={"messages": "not a list"})
    assert response.status_code == 422


def test_generate_rejects_non_json_body(client):
    response = client.post(
        "/api/v1/generate",
        content="this is not json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Ollama payload contract — ensure we never silently break stream/keep_alive
# ---------------------------------------------------------------------------

def test_generate_sends_correct_payload_to_ollama(client, sample_messages):
    """Verify the exact body forwarded to Ollama: stream=False, keep_alive=-1, messages intact."""
    with mock_ollama_chat(return_value=ollama_response("ok")) as mock_cls:
        client.post("/api/v1/generate", json={"messages": sample_messages})

    mock_client = mock_cls.return_value.__aenter__.return_value
    call_kwargs = mock_client.post.call_args.kwargs
    body = call_kwargs["json"]

    assert body["stream"] is False
    assert body["keep_alive"] == -1
    assert body["messages"] == sample_messages
    assert "model" in body and len(body["model"]) > 0


# ---------------------------------------------------------------------------
# Malformed Ollama response — missing/empty content key
# ---------------------------------------------------------------------------

def test_generate_model_not_found_returns_502(client, sample_messages):
    """Ollama 404 (model not in image) must surface as 502, not propagate as-is."""
    error_resp = MagicMock()
    error_resp.status_code = 404
    error_resp.text = "model 'qwen2.5:3b' not found"

    mock_resp = ollama_response("")
    mock_resp.raise_for_status = lambda: (_ for _ in ()).throw(
        httpx.HTTPStatusError("404", request=MagicMock(), response=error_resp)
    )

    with mock_ollama_chat(return_value=mock_resp):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.status_code == 502
    assert response.json()["detail"] == "Ollama returned an error"


def test_generate_handles_missing_content_key(client, sample_messages):
    """Ollama returns {} with no 'message' key — treated as empty response → 502."""
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {}
    resp.raise_for_status = MagicMock()

    with mock_ollama_chat(return_value=resp):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.status_code == 502
    assert response.json()["detail"] == "Ollama returned an empty response"


def test_generate_handles_missing_message_content(client, sample_messages):
    """Ollama returns {"message": {}} with no 'content' — treated as empty response → 502."""
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"message": {}}
    resp.raise_for_status = MagicMock()

    with mock_ollama_chat(return_value=resp):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.status_code == 502
    assert response.json()["detail"] == "Ollama returned an empty response"


def test_generate_ollama_returns_invalid_json(client, sample_messages):
    """Ollama returns 200 with a non-JSON body — must surface as 502, not 500."""
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status = MagicMock()
    resp.json.side_effect = ValueError("not valid json")

    with mock_ollama_chat(return_value=resp):
        response = client.post("/api/v1/generate", json={"messages": sample_messages})

    assert response.status_code == 502
    assert response.json()["detail"] == "Ollama returned an invalid response"


# ---------------------------------------------------------------------------
# Message field validation
# ---------------------------------------------------------------------------

def test_generate_rejects_empty_content_in_message(client):
    response = client.post(
        "/api/v1/generate",
        json={"messages": [{"role": "user", "content": ""}]},
    )
    assert response.status_code == 422


def test_generate_rejects_invalid_role(client):
    response = client.post(
        "/api/v1/generate",
        json={"messages": [{"role": "typo", "content": "hello"}]},
    )
    assert response.status_code == 422


def test_generate_ignores_extra_fields_in_message(client):
    """Extra keys in a message object are silently ignored (Pydantic default behaviour)."""
    messages = [{"role": "user", "content": "hi", "extra_field": "ignored"}]
    with mock_ollama_chat(return_value=ollama_response("ok")):
        response = client.post("/api/v1/generate", json={"messages": messages})
    assert response.status_code == 200
