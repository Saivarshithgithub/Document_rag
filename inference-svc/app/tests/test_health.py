"""
Tests for GET /health and GET /.

/health actively probes Ollama — these tests verify both the healthy
and degraded states are reported correctly.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from conftest import mock_health_ollama


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

def test_health_ok_when_ollama_reachable(client):
    with mock_health_ollama(reachable=True, model_present=True):
        response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["ollama"] == "ok"
    assert data["service"] == "inference-svc"


def test_health_degraded_when_ollama_unreachable(client):
    with mock_health_ollama(reachable=False):
        response = client.get("/health")

    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["ollama"] == "unavailable"


def test_health_degraded_when_model_not_loaded(client):
    """Ollama is up but the configured model is absent — reports degraded + 503."""
    with mock_health_ollama(reachable=True, model_present=False):
        response = client.get("/health")

    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["ollama"] == "model_missing"


# ---------------------------------------------------------------------------
# / root
# ---------------------------------------------------------------------------

def test_root_always_returns_ok(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["service"] == "inference-svc"


# ---------------------------------------------------------------------------
# /health edge cases
# ---------------------------------------------------------------------------

def _mock_health_client(get_side_effect=None, json_side_effect=None):
    mock_client = AsyncMock()
    if get_side_effect is not None:
        mock_client.get = AsyncMock(side_effect=get_side_effect)
    else:
        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.raise_for_status = MagicMock()
        if json_side_effect is not None:
            mock_resp.json.side_effect = json_side_effect
        mock_client.get = AsyncMock(return_value=mock_resp)
    return mock_client


def test_health_handles_invalid_json_from_ollama(client):
    """Ollama /api/tags returns 200 but body is not JSON — health degrades, pod stays up."""
    mock_client = _mock_health_client(json_side_effect=ValueError("bad json"))
    with patch("main.httpx.AsyncClient") as mock_cls:
        mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["ollama"] == "unavailable"


def test_health_times_out_when_ollama_slow(client):
    """Ollama /api/tags times out — health degrades to unavailable + 503."""
    mock_client = _mock_health_client(
        get_side_effect=httpx.TimeoutException("timed out", request=MagicMock())
    )
    with patch("main.httpx.AsyncClient") as mock_cls:
        mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["ollama"] == "unavailable"
