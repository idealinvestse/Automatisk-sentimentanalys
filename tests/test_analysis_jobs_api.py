"""HTTP contract for POST /analysis/jobs (PII gate + queue)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app, raise_server_exceptions=False)

_SEGMENTS = [{"text": "Mitt personnummer är 19850101-1234", "start": 0, "end": 1}]

_JOB_STATUS = {
    "job_id": "abc123",
    "status": "queued",
    "created_at": "2026-01-01T00:00:00+00:00",
    "updated_at": "2026-01-01T00:00:00+00:00",
    "phase": "queued",
    "error_code": None,
    "result_available": False,
    "cancel_requested": False,
    "meta": {},
}


def test_analysis_job_rejects_when_redaction_raises() -> None:
    with patch(
        "src.llm.pii_redactor.redact_segments",
        side_effect=RuntimeError("redaction engine crashed"),
    ):
        response = client.post(
            "/analysis/jobs", json={"segments": _SEGMENTS, "profile": "complaint"}
        )
    assert response.status_code == 422
    assert "redaction" in response.text.lower()


def test_analysis_job_force_redacts_before_queue() -> None:
    fake_job = MagicMock()
    fake_job.to_dict.return_value = dict(_JOB_STATUS)
    with patch.object(app.state.analysis_jobs, "submit", return_value=fake_job) as submit:
        response = client.post(
            "/analysis/jobs",
            json={"segments": _SEGMENTS, "profile": "default"},
        )
    assert response.status_code == 202
    payload = submit.call_args.args[0]
    text = payload["segments"][0]["text"]
    assert "19850101-1234" not in text
    assert "[REDACTED_PNR]" in text


def test_analysis_job_get_404_and_status() -> None:
    missing = client.get("/analysis/jobs/missing-job")
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "not_found"

    fake_job = MagicMock()
    fake_job.to_dict.return_value = dict(_JOB_STATUS)
    with patch.object(app.state.analysis_jobs, "get", return_value=fake_job):
        found = client.get("/analysis/jobs/abc123")
    assert found.status_code == 200
    assert found.json()["job_id"] == "abc123"
    assert found.json()["status"] == "queued"


def test_analysis_job_result_404_and_409_not_ready() -> None:
    missing = client.get("/analysis/jobs/missing-job/result")
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "not_found"

    queued = MagicMock()
    queued.status = "queued"
    queued.to_dict.return_value = dict(_JOB_STATUS)
    with (
        patch.object(app.state.analysis_jobs, "get", return_value=queued),
        patch.object(app.state.analysis_jobs, "result", return_value=None),
    ):
        not_ready = client.get("/analysis/jobs/abc123/result")
    assert not_ready.status_code == 409
    assert not_ready.json()["error_code"] == "conflict"


def test_analysis_job_result_returns_pipeline_payload() -> None:
    done = MagicMock()
    done.status = "completed"
    done.to_dict.return_value = {**_JOB_STATUS, "status": "completed", "result_available": True}
    payload = {
        "sentiment_results": [],
        "intent_results": [],
        "summary": {},
        "topics": {},
        "insights": {},
        "risks": {},
        "processing_time_s": 0.1,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "llm": {},
        "results": {},
        "segments": [{"text": "hej"}],
        "degraded": [],
        "mode": "full",
    }
    with (
        patch.object(app.state.analysis_jobs, "get", return_value=done),
        patch.object(app.state.analysis_jobs, "result", return_value=payload),
    ):
        ready = client.get("/analysis/jobs/abc123/result")
    assert ready.status_code == 200
    assert ready.json()["mode"] == "full"
    assert ready.json()["segments"][0]["text"] == "hej"


def test_analysis_job_cancel_404_409_and_ok() -> None:
    with patch.object(app.state.analysis_jobs, "cancel", return_value="not_found"):
        missing = client.post("/analysis/jobs/missing-job/cancel")
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "not_found"

    with patch.object(app.state.analysis_jobs, "cancel", return_value="already_finished"):
        finished = client.post("/analysis/jobs/abc123/cancel")
    assert finished.status_code == 409
    assert finished.json()["error_code"] == "conflict"

    with patch.object(app.state.analysis_jobs, "cancel", return_value="cancel_requested"):
        accepted = client.post("/analysis/jobs/abc123/cancel")
    assert accepted.status_code == 200
    assert accepted.json()["job_id"] == "abc123"
    assert accepted.json()["status"] == "cancel_requested"


def test_analysis_job_rejects_long_idempotency_key() -> None:
    response = client.post(
        "/analysis/jobs",
        json={"segments": _SEGMENTS, "profile": "default"},
        headers={"Idempotency-Key": "k" * 129},
    )
    assert response.status_code == 400
    assert "128" in response.text
    assert response.json()["error_code"] == "validation_error"


def test_analysis_job_queue_full_is_429() -> None:
    with patch.object(app.state.analysis_jobs, "submit", side_effect=OverflowError("full")):
        response = client.post("/analysis/jobs", json={"segments": _SEGMENTS, "profile": "default"})
    assert response.status_code == 429
    assert response.json()["error_code"] == "rate_limit_exceeded"


def test_analysis_job_payload_over_2mib_is_413() -> None:
    huge = "x" * (2 * 1024 * 1024 + 64)
    response = client.post(
        "/analysis/jobs",
        json={"segments": [{"text": huge, "start": 0, "end": 1}], "profile": "default"},
    )
    assert response.status_code == 413
    body = response.json()
    assert body["error_code"] == "payload_too_large"
    assert "request_id" in body
    assert response.headers["X-Request-ID"] == body["request_id"]
