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
def sample_prompt():
    return "What is the capital of France?"


@pytest.fixture
def sample_history():
    return [
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a programming language."},
    ]


def kb_hit(text="France's capital is Paris.", source="geo.pdf"):
    """Single KB result entry."""
    return {"metadata": {"text": text, "file_source": source}}


def kb_response(hits=None):
    """Mock embedding-svc search response."""
    if hits is None:
        hits = [kb_hit()]
    return {"results": hits}


@contextlib.contextmanager
def mock_kb(*, return_value=None, side_effect=None):
    """Patches search_knowledge_base where kb_retrieval imports it."""
    if side_effect is not None:
        m = AsyncMock(side_effect=side_effect)
    else:
        m = AsyncMock(return_value=return_value if return_value is not None else kb_response())
    with patch("services.kb_retrieval.search_knowledge_base", m) as mock:
        yield mock


@contextlib.contextmanager
def mock_inference(*, return_value="Paris.", side_effect=None):
    """Patches call_inference where api.routes imports it."""
    if side_effect is not None:
        m = AsyncMock(side_effect=side_effect)
    else:
        m = AsyncMock(return_value=return_value)
    with patch("api.routes.call_inference", m) as mock:
        yield mock
