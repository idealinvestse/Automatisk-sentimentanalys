"""Contract tests: structured API error body shape (Fas 5)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.error_responses import error_code_for, public_detail
from src.api.settings import get_api_settings
from src.core.errors import (
    ASR_EMPTY_TRANSCRIPT,
    AnalysisError,
    BaseAnalysisError,
    CacheError,
    ConfigurationError,
    DiarizationError,
    ExternalServiceError,
    LLMError,
    ResourceError,
    TranscriptionError,
)


@pytest.fixture(autouse=True)
def _clear_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    monkeypatch.delenv("API_RATE_LIMIT_RPM", raising=False)
    get_api_settings.cache_clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(), raise_server_exceptions=False)


def test_error_contract_validation(client: TestClient) -> None:
    r = client.post("/analyze", json={"texts": []})
    assert r.status_code == 422
    body = r.json()
    assert "detail" in body
    assert body["error_code"] == "validation_error"
    assert "request_id" in body
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_error_contract_internal(client: TestClient) -> None:
    with patch("src.api.routers.text.analyze_smart", side_effect=RuntimeError("boom")):
        r = client.post("/analyze", json={"texts": ["hej"]})
    assert r.status_code == 500
    body = r.json()
    assert body["error_code"] == "internal_error"
    assert "request_id" in body


def test_error_contract_http_400_is_validation_not_internal(client: TestClient) -> None:
    r = client.post(
        "/analysis/jobs",
        json={"segments": [{"text": "hej", "start": 0, "end": 1}], "profile": "default"},
        headers={"Idempotency-Key": "k" * 129},
    )
    assert r.status_code == 400
    body = r.json()
    assert body["error_code"] == "validation_error"
    assert "request_id" in body
    assert body["error_code"] != "internal_error"


def test_error_contract_not_found(client: TestClient) -> None:
    r = client.get("/calls/missing-call")
    assert r.status_code == 404
    body = r.json()
    assert body["error_code"] == "not_found"
    assert "request_id" in body


def test_ready_probe_is_exempt_from_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_RATE_LIMIT_RPM", "1")
    get_api_settings.cache_clear()
    limited = TestClient(create_app(), raise_server_exceptions=False)
    assert limited.get("/ready").status_code == 200
    assert limited.get("/ready").status_code == 200


def test_error_contract_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_RATE_LIMIT_RPM", "2")
    get_api_settings.cache_clear()
    limited = TestClient(create_app(), raise_server_exceptions=False)
    assert limited.get("/health").status_code == 200
    with patch(
        "src.api.routers.text.analyze_smart",
        return_value=([{"label": "positiv", "score": 0.5}], {"profile": "default"}),
    ):
        limited.post("/analyze", json={"texts": ["a"]})
        limited.post("/analyze", json={"texts": ["b"]})
        r = limited.post("/analyze", json={"texts": ["c"]})
    assert r.status_code == 429
    body = r.json()
    assert body["error_code"] == "rate_limit_exceeded"


def test_error_contract_llm_502(client: TestClient) -> None:
    with patch("src.api.routers.text.analyze_smart", side_effect=LLMError("upstream down")):
        r = client.post("/analyze", json={"texts": ["hej"]})
    assert r.status_code == 502
    body = r.json()
    assert body["error_code"] == "llm_request_failed"
    assert "request_id" in body
    assert "upstream down" not in body["detail"]


def test_error_contract_asr_empty_transcript(client: TestClient) -> None:
    with patch(
        "src.api.routers.text.analyze_smart",
        side_effect=TranscriptionError("no speech", error_code=ASR_EMPTY_TRANSCRIPT),
    ):
        r = client.post("/analyze", json={"texts": ["hej"]})
    assert r.status_code == 422
    body = r.json()
    assert body["error_code"] == "asr_empty_transcript"
    assert "no speech that can be analyzed" in body["detail"]


def test_error_contract_analysis_error_hides_internals(client: TestClient) -> None:
    with patch(
        "src.api.routers.text.analyze_smart",
        side_effect=AnalysisError("stack-secret"),
    ):
        r = client.post("/analyze", json={"texts": ["hej"]})
    assert r.status_code == 500
    body = r.json()
    assert body["error_code"] == "analysis_failed"
    assert "stack-secret" not in body["detail"]
    assert "details" not in body


def test_error_contract_dev_mode_exposes_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTIMENT_DEV", "1")
    get_api_settings.cache_clear()
    client = TestClient(create_app(), raise_server_exceptions=False)
    with patch(
        "src.api.routers.text.analyze_smart",
        side_effect=AnalysisError("stack-secret"),
    ):
        r = client.post("/analyze", json={"texts": ["hej"]})
    assert r.status_code == 500
    assert "stack-secret" in r.json()["detail"]


def test_error_code_for_domain_exceptions() -> None:
    assert error_code_for(LLMError("x")) == "llm_request_failed"
    assert error_code_for(ConfigurationError("x")) == "configuration_error"
    assert error_code_for(TranscriptionError("x")) == "transcription_failed"
    assert error_code_for(TranscriptionError("x", error_code=ASR_EMPTY_TRANSCRIPT)) == (
        ASR_EMPTY_TRANSCRIPT
    )
    assert error_code_for(DiarizationError("x")) == "diarization_failed"
    assert error_code_for(AnalysisError("x")) == "analysis_failed"
    assert error_code_for(ResourceError("x")) == "resource_unavailable"
    assert error_code_for(CacheError("x")) == "cache_error"
    assert error_code_for(ExternalServiceError("x")) == "external_service_error"
    assert error_code_for(BaseAnalysisError("x")) == "analysis_system_error"
    assert error_code_for(RuntimeError("x")) == "internal_error"


def test_public_detail_dev_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SENTIMENT_DEV", raising=False)
    assert public_detail(RuntimeError("secret"), public="safe") == "safe"
    monkeypatch.setenv("SENTIMENT_DEV", "true")
    assert public_detail(RuntimeError("secret"), public="safe") == "secret"
    assert (
        public_detail(RuntimeError("secret"), dev_prefix="LLM request failed", public="safe")
        == "LLM request failed: secret"
    )
