from __future__ import annotations

import pytest


@pytest.fixture
def api_client():
    pytest.importorskip("streamlit")
    from ui import api

    return api


def test_api_url_uses_streamlit_secret_when_environment_is_unset(monkeypatch, api_client):
    monkeypatch.delenv("API_URL", raising=False)
    monkeypatch.setattr(api_client.st, "secrets", {"API_URL": "https://api.example.com/"})

    assert api_client._configured_api_url() == "https://api.example.com"


def test_api_url_prefers_environment_over_streamlit_secret(monkeypatch, api_client):
    monkeypatch.setenv("API_URL", "https://env.example.com/")
    monkeypatch.setattr(api_client.st, "secrets", {"API_URL": "https://secret.example.com"})

    assert api_client._configured_api_url() == "https://env.example.com"


def test_api_url_defaults_to_local_development_server_without_configuration(
    monkeypatch, api_client
):
    monkeypatch.delenv("API_URL", raising=False)
    monkeypatch.setattr(api_client.st, "secrets", {})

    assert api_client._configured_api_url() == "http://localhost:8000"
