"""OpenAPI contract snapshot — core paths and required request fields."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.settings import get_api_settings

# Complete HTTP inventory. Adding a router without updating this set must fail CI.
KNOWN_PATHS = frozenset(
    {
        "/health",
        "/ready",
        "/metrics",
        "/analyze",
        "/upload",
        "/transcribe",
        "/batch_transcribe",
        "/transcription/jobs",
        "/transcription/jobs/{job_id}",
        "/transcription/jobs/{job_id}/cancel",
        "/analyze_conversation",
        "/batch_analyze_conversation",
        "/analyze_pipeline",
        "/analyze_pipeline/partial",
        "/analyze_pipeline/compare",
        "/analysis/jobs",
        "/analysis/jobs/{job_id}",
        "/analysis/jobs/{job_id}/result",
        "/analysis/jobs/{job_id}/cancel",
        "/agent_performance/{agent_id}",
        "/agents/{agent_id}/performance",
        "/search/semantic",
        "/insights/hot_topics",
        "/qa/score",
        "/alerts",
        "/calls",
        "/calls/{call_id}",
        "/calls/{call_id}/assignment",
        "/calls/{call_id}/assessment",
        "/assessments/{assessment_id}/reviews",
        "/coaching/plans",
        "/coaching/plans/{plan_id}/sessions",
        "/coaching/plans/{plan_id}/progress",
        "/coaching/plans/{plan_id}/reviews",
        "/llm/analysis-profiles",
        "/llm/analysis-profiles/{perspective_id}",
        "/llm/providers",
        "/scan_process",
        "/ws/transcription/ticket",
        "/alerting/status",
        "/alerting/reset-circuit-breaker",
        "/edge/analyze-text",
        "/edge/analyze-segments",
        "/status/processes",
        "/status/jobs/{job_id}",
        "/status/health/detail",
    }
)

CORE_PATHS = tuple(sorted(KNOWN_PATHS))

REQUIRED_BODY_FIELDS = {
    ("/analyze", "post"): {"texts"},
    ("/analyze_pipeline", "post"): {"segments"},
    ("/analyze_pipeline/partial", "post"): {"segments"},
    ("/analyze_pipeline/compare", "post"): {"segments", "models"},
    ("/analysis/jobs", "post"): {"segments"},
    ("/transcribe", "post"): {"audio_path"},
    ("/analyze_conversation", "post"): {"audio_path"},
    ("/edge/analyze-text", "post"): {"text"},
    ("/edge/analyze-segments", "post"): {"segments"},
    ("/calls/{call_id}", "put"): set(),
    ("/assessments/{assessment_id}/reviews", "post"): {
        "expected_revision",
        "target_type",
        "target_id",
        "action",
        "new_decision",
        "reason",
    },
    ("/coaching/plans", "post"): {
        "agent_id",
        "baseline_start",
        "baseline_end",
        "target_rate",
        "exercise",
        "follow_up_date",
    },
    ("/coaching/plans/{plan_id}/sessions", "post"): {
        "expected_revision",
        "held_at",
        "agreement",
        "next_step",
        "next_check_in",
    },
    ("/coaching/plans/{plan_id}/reviews", "post"): {
        "expected_revision",
        "decision",
        "rationale",
    },
}


@pytest.fixture(autouse=True)
def _clear_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    get_api_settings.cache_clear()


@pytest.fixture
def spec() -> dict:
    client = TestClient(create_app())
    response = client.get("/openapi.json")
    assert response.status_code == 200
    return response.json()


def test_openapi_core_paths_present(spec: dict) -> None:
    paths = spec.get("paths") or {}
    missing = [path for path in CORE_PATHS if path not in paths]
    assert missing == [], f"OpenAPI missing paths: {missing}"


def test_openapi_path_inventory_matches_live_app(spec: dict) -> None:
    live = frozenset(spec.get("paths") or {})
    assert live == KNOWN_PATHS, (
        f"OpenAPI path drift: missing_from_inventory={sorted(live - KNOWN_PATHS)} "
        f"stale_inventory={sorted(KNOWN_PATHS - live)}"
    )


def test_openapi_required_request_fields(spec: dict) -> None:
    paths = spec["paths"]
    components = spec.get("components", {}).get("schemas", {})
    for (path, method), required in REQUIRED_BODY_FIELDS.items():
        op = paths[path][method]
        schema = op["requestBody"]["content"]["application/json"]["schema"]
        names = _schema_required(schema, components)
        assert required <= names, f"{method.upper()} {path} missing required {required - names}"


def _schema_required(schema: dict, components: dict) -> set[str]:
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        schema = components[name]
    return set(schema.get("required") or [])
