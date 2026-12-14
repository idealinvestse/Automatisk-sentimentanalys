"""Parametrized 401 matrix for protected API routers."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.settings import get_api_settings

# Representative body per router so validation cannot mask a missing auth dependency.
PROTECTED: list[tuple[str, str, dict[str, object] | None]] = [
    ("POST", "/analyze", {"texts": ["hej"]}),
    ("POST", "/transcribe", {"audio_path": "missing.wav"}),
    ("POST", "/scan_process", {"directory": ".", "operation": "transcribe"}),
    ("GET", "/calls", None),
    ("GET", "/llm/providers", None),
    ("POST", "/edge/analyze-text", {"text": "hej"}),
    (
        "POST",
        "/analyze_pipeline",
        {"segments": [{"text": "hej", "speaker": "agent"}]},
    ),
    ("GET", "/status/processes", None),
    ("GET", "/alerting/status", None),
    ("POST", "/analyze_conversation", {"audio_path": "missing.wav"}),
    ("GET", "/metrics", None),
    ("GET", "/ws/transcription/ticket", None),
    ("GET", "/analysis/jobs/missing-job", None),
    ("POST", "/qa/score", {"segments": [{"text": "hej"}]}),
]


@pytest.fixture
def authed_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("SENTIMENT_API_KEY", "secret")
    monkeypatch.delenv("API_MEDIA_ROOT", raising=False)
    get_api_settings.cache_clear()
    return TestClient(create_app(), raise_server_exceptions=False)


@pytest.mark.parametrize(("method", "path", "body"), PROTECTED)
def test_protected_routes_401_without_and_wrong_key(
    authed_client: TestClient,
    method: str,
    path: str,
    body: dict[str, object] | None,
) -> None:
    missing = authed_client.request(method, path, json=body)
    assert missing.status_code == 401, path
    assert missing.json()["error_code"] == "unauthorized"
    assert "request_id" in missing.json()

    wrong = authed_client.request(method, path, json=body, headers={"X-API-Key": "wrong"})
    assert wrong.status_code == 401, path
    assert wrong.json()["error_code"] == "unauthorized"


def _sample_path(path: str) -> str:
    return (
        path.replace("{job_id}", "missing-job")
        .replace("{call_id}", "missing-call")
        .replace("{assessment_id}", "missing-assessment")
        .replace("{plan_id}", "missing-plan")
        .replace("{agent_id}", "Agent-1")
        .replace("{perspective_id}", "cost_saver")
    )


def test_every_openapi_http_route_is_public_or_401(authed_client: TestClient) -> None:
    """Inventory: a new protected route without require_api_key fails this test."""
    spec = authed_client.get("/openapi.json").json()
    failures: list[str] = []
    for path, operations in (spec.get("paths") or {}).items():
        for method in operations:
            verb = method.lower()
            if verb not in {"get", "post", "put", "patch", "delete"}:
                continue
            if path in {"/health", "/ready"} and verb == "get":
                continue
            sample = _sample_path(path)
            response = authed_client.request(verb.upper(), sample)
            if response.status_code != 401:
                failures.append(f"{verb.upper()} {path} -> {response.status_code}")
            else:
                assert response.json().get("error_code") == "unauthorized", path
    assert failures == [], "unauthenticated access: " + "; ".join(failures)


def test_public_probes_remain_open_when_auth_enabled(authed_client: TestClient) -> None:
    assert authed_client.get("/health").status_code == 200
    assert authed_client.get("/ready").status_code == 200
    assert authed_client.get("/openapi.json").status_code == 200
