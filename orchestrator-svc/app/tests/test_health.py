"""
Tests for GET /health and GET /.

Covers: both downstream services healthy, each independently down,
both down, response shape, service name field.
_probe is patched at the function level — no real HTTP calls made.
"""

import contextlib
from unittest.mock import patch

from conftest import client  # noqa: F401 — re-exported so pytest picks it up


@contextlib.contextmanager
def _mock_probes(*, inference_ok: bool, embedding_ok: bool):
    """Patches main._probe to return controlled booleans per downstream URL."""
    async def fake_probe(url: str) -> bool:
        if "inference" in url:
            return inference_ok
        return embedding_ok

    with patch("main._probe", side_effect=fake_probe):
        yield


# ---------------------------------------------------------------------------
# GET /
# ---------------------------------------------------------------------------

def test_root_returns_ok(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "orchestrator-svc"}


# ---------------------------------------------------------------------------
# GET /health — both services up
# ---------------------------------------------------------------------------

def test_health_both_ok(client):
    with _mock_probes(inference_ok=True, embedding_ok=True):
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["inference"] == "ok"
    assert data["embedding"] == "ok"


def test_health_response_contains_service_name(client):
    with _mock_probes(inference_ok=True, embedding_ok=True):
        response = client.get("/health")
    assert response.json()["service"] == "orchestrator-svc"


# ---------------------------------------------------------------------------
# GET /health — individual downstream failures
# ---------------------------------------------------------------------------

def test_health_inference_down_returns_503(client):
    with _mock_probes(inference_ok=False, embedding_ok=True):
        response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["inference"] == "unavailable"
    assert data["embedding"] == "ok"


def test_health_embedding_down_returns_503(client):
    with _mock_probes(inference_ok=True, embedding_ok=False):
        response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["inference"] == "ok"
    assert data["embedding"] == "unavailable"


# ---------------------------------------------------------------------------
# GET /health — both down
# ---------------------------------------------------------------------------

def test_health_both_down_returns_503(client):
    with _mock_probes(inference_ok=False, embedding_ok=False):
        response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["inference"] == "unavailable"
    assert data["embedding"] == "unavailable"
