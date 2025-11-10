import os
import sys
import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def test_upload_dir(tmp_path_factory):
    # Temporary uploads dir for tests
    return tmp_path_factory.mktemp("uploads")


@pytest.fixture()  # function-scoped so we can use the function-scoped monkeypatch fixture
def app(test_upload_dir, monkeypatch):
    # Enable test mode and isolate uploads directory BEFORE importing the app
    monkeypatch.setenv("BACKEND_TEST_MODE", "true")
    monkeypatch.setenv("UPLOAD_DIR", str(test_upload_dir))

    # Ensure project root is on sys.path (so 'backend.api' is importable)
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # Import or reload the FastAPI app
    if "backend.api" in sys.modules:
        importlib.reload(sys.modules["backend.api"])
    import backend.api as api  # type: ignore

    return api.app


@pytest.fixture()
def client(app):
    return TestClient(app)
