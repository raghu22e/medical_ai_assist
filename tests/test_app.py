"""Smoke tests for the Flask app: pages load, health endpoint works."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"] is True
    assert data["status"] == "ok"
    assert "models" in data


def test_error_envelope_shape_on_unauthenticated_chat(client):
    resp = client.post("/api/chat", data={"message": "hello"})
    assert resp.status_code == 401
    data = resp.get_json()
    assert data["success"] is False
    assert "code" in data["error"]
    assert "message" in data["error"]


def test_login_page_loads(client):
    resp = client.get("/login")
    assert resp.status_code == 200
    assert b"Log in" in resp.data or b"Sahayak" in resp.data


def test_signup_page_loads(client):
    resp = client.get("/signup")
    assert resp.status_code == 200


def test_chat_page_requires_login(client):
    resp = client.get("/chat")
    assert resp.status_code in (302, 401)


def test_root_redirects_to_login(client):
    resp = client.get("/")
    assert resp.status_code == 302
