"""Shared test setup.

THE IMPORTANT BIT: the test suite must never touch the real Firestore
database. Once real FIREBASE_* credentials are configured in .env,
FirebaseService connects to the live project by default - so a test run
would create accounts, conversations and messages in production data.

This forces local JSON storage for every test, automatically, whether or
not the individual test remembered to ask for it.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

# Imported under another name: pytest requires the pytest_configure hook's
# parameter to be called exactly "config", which would shadow this.
from config.config import config as app_config
from services import firebase_service


@pytest.fixture(autouse=True)
def never_touch_real_firestore(tmp_path, monkeypatch):
    monkeypatch.setattr(app_config, "FORCE_LOCAL_STORAGE", True)
    monkeypatch.setattr(firebase_service, "_MOCK_DB_PATH", str(tmp_path / "mock_db.json"))
    # Drop the process-wide singleton before AND after, so a service built
    # by an earlier test (or by importing app) can't leak a live client in.
    monkeypatch.setattr(firebase_service, "_service_instance", None)
    yield
    firebase_service._service_instance = None


def pytest_configure(config):  # noqa: ARG001 - name fixed by pytest's hookspec
    """Belt and braces: set the env var too, in case anything constructs a
    fresh Config before the fixture runs."""
    os.environ["FORCE_LOCAL_STORAGE"] = "true"
