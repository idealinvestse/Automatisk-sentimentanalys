"""Hardening tests for /status endpoints."""

from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.settings import get_api_settings


def test_status_processes_limit_bounds(monkeypatch) -> None:
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    get_api_settings.cache_clear()
    client = TestClient(create_app())

    assert client.get("/status/processes?limit=0").status_code == 422
    assert client.get("/status/processes?limit=2000").status_code == 422
    ok = client.get("/status/processes?limit=10")
    assert ok.status_code == 200
    assert "events" in ok.json()
    assert "count" in ok.json()


def test_status_unknown_job_found_false(monkeypatch) -> None:
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    get_api_settings.cache_clear()
    client = TestClient(create_app())

    response = client.get("/status/jobs/never-seen-job-id")
    assert response.status_code == 200
    body = response.json()
    assert body.get("found") is False or body.get("job_id") == "never-seen-job-id"


def test_status_health_detail_ok(monkeypatch) -> None:
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    get_api_settings.cache_clear()
    client = TestClient(create_app())

    response = client.get("/status/health/detail")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "analyzers" in body
    assert "asr" in body


def test_status_health_detail_degraded_redis_and_stats(monkeypatch) -> None:
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    monkeypatch.setenv("API_USE_REDIS_CACHE", "true")
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    get_api_settings.cache_clear()
    client = TestClient(create_app())

    redis_client = MagicMock()
    redis_client.ping.side_effect = RuntimeError("down")
    client.app.state.cache.redis_client = redis_client
    client.app.state.cache.stats = MagicMock(side_effect=RuntimeError("stats fail"))
    client.app.state.transcription_events = MagicMock(backend="memory")

    response = client.get("/status/health/detail")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert "redis_unreachable" in body["degraded"]
    assert "ws_hub_memory_fallback" in body["degraded"]
    assert body["cache"] == {"available": True}
