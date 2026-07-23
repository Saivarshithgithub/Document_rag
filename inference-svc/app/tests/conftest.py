import contextlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # app/
sys.path.insert(0, os.path.dirname(__file__))  # tests/
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def sample_messages():
    return [{"role": "user", "content": "What is 2+2?"}]


def ollama_response(content: str) -> MagicMock:
    """Build a mock httpx.Response representing a successful Ollama reply."""
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = 200
    resp.json.return_value = {"message": {"role": "assistant", "content": content}}
    resp.raise_for_status = MagicMock()
    return resp


@contextlib.contextmanager
def mock_ollama_chat(*, return_value=None, side_effect=None):
    """Patches httpx.AsyncClient inside api.routes for /generate tests."""
    mock_client = AsyncMock()
    if side_effect is not None:
        mock_client.post = AsyncMock(side_effect=side_effect)
    else:
        mock_client.post = AsyncMock(return_value=return_value)

    with patch("api.routes.httpx.AsyncClient") as mock_cls:
        mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        yield mock_cls


@contextlib.contextmanager
def mock_health_ollama(*, reachable: bool, model_present: bool = True):
    """Patches httpx.AsyncClient inside main for /health tests.

    reachable=False  → Ollama is unreachable (RequestError).
    model_present    → controls whether the configured model appears in /api/tags response.
    """
    mock_client = AsyncMock()
    if reachable:
        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.raise_for_status = MagicMock()
        models = [{"name": "qwen2.5:3b"}] if model_present else []
        mock_resp.json.return_value = {"models": models}
        mock_client.get = AsyncMock(return_value=mock_resp)
    else:
        mock_client.get = AsyncMock(
            side_effect=httpx.RequestError("unreachable", request=MagicMock())
        )

    with patch("main.httpx.AsyncClient") as mock_cls:
        mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        yield mock_cls
