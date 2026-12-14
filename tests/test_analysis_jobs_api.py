"""HTTP contract for POST /analysis/jobs (PII gate + queue)."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.api.call_store import CallStore
from src.api.dependencies import create_pipeline as real_create_pipeline
from src.api.services.analysis_jobs import AnalysisJobManager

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


def test_analysis_job_respects_disabled_llm_flags() -> None:
    """AUD-09: use_mistral_llm=False / deep_analysis=False must reach the pipeline."""
    from types import SimpleNamespace

    captured: dict = {}
    fake_job = MagicMock()
    fake_job.to_dict.return_value = dict(_JOB_STATUS)

    def _fake_pipeline(**kwargs):
        captured.update(kwargs)
        report = SimpleNamespace(
            sentiment_results=[],
            intent_results=[],
            summary={},
            topics={},
            insights={},
            risks={},
            processing_time_s=0.0,
            segments=[],
            diarization={},
            llm={},
            results={},
        )
        pipe = MagicMock()
        pipe.analyze_segments.return_value = report
        return pipe

    def _run_immediately(payload, runner, **_kwargs):
        runner({**payload, "_job_id": ""})
        return fake_job

    with (
        patch.object(app.state.analysis_jobs, "submit", side_effect=_run_immediately),
        patch("src.api.routers.pipeline.create_pipeline", side_effect=_fake_pipeline),
    ):
        response = client.post(
            "/analysis/jobs",
            json={
                "segments": _SEGMENTS,
                "profile": "default",
                "use_mistral_llm": False,
                "deep_analysis": False,
            },
        )
    assert response.status_code == 202
    assert captured["use_mistral_llm"] is False
    assert captured["deep_analysis"] is False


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


@contextlib.contextmanager
def _isolated_jobs_and_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_queued: int = 10,
) -> Iterator[tuple[AnalysisJobManager, CallStore]]:
    store = CallStore(tmp_path / "state")
    manager = AnalysisJobManager(tmp_path / "state", max_queued=max_queued)
    had_store = hasattr(app.state, "call_store")
    prev_store = getattr(app.state, "call_store", None)
    had_manager = hasattr(app.state, "analysis_jobs")
    prev_manager = getattr(app.state, "analysis_jobs", None)
    app.state.call_store = store
    app.state.analysis_jobs = manager
    # Keep PII regex active without loading HF NER model repeatedly in unit tests.
    monkeypatch.setattr("transformers.pipeline", MagicMock(side_effect=OSError("offline test")))
    try:
        yield manager, store
    finally:
        manager._executor.shutdown(wait=True, cancel_futures=False)
        if had_store:
            app.state.call_store = prev_store
        elif hasattr(app.state, "call_store"):
            delattr(app.state, "call_store")
        if had_manager:
            app.state.analysis_jobs = prev_manager
        elif hasattr(app.state, "analysis_jobs"):
            delattr(app.state, "analysis_jobs")


def _wait_terminal_status(job_id: str, timeout: float = 5.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = client.get(f"/analysis/jobs/{job_id}")
        if res.status_code == 404:
            return "404"
        status = res.json()["status"]
        if status not in {"queued", "running", "cancel_requested"}:
            return str(status)
        time.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not settle within {timeout}s")


def _echo_pipeline_factory(
    *,
    gate_started: threading.Event | None = None,
    gate_release: threading.Event | None = None,
    captured_pipes: list[Any] | None = None,
):
    def _factory(**kwargs: Any) -> Any:
        def _analyze_segments(segments: list[dict[str, Any]], *_args: Any) -> SimpleNamespace:
            if gate_started is not None:
                gate_started.set()
            if gate_release is not None:
                assert gate_release.wait(timeout=5.0)
            echo = str((segments or [{}])[0].get("text") or "")
            return SimpleNamespace(
                sentiment_results=[],
                intent_results=[],
                summary={"echo": echo},
                topics={},
                insights={},
                risks={},
                processing_time_s=0.01,
                segments=segments,
                diarization={},
                llm={},
                results={"echo": echo},
            )

        if captured_pipes is not None:
            real_pipe = real_create_pipeline(**kwargs)
            real_pipe.analyze_segments = _analyze_segments  # type: ignore[method-assign]
            captured_pipes.append(real_pipe)
            return real_pipe

        pipe = MagicMock()
        pipe.analyze_segments.side_effect = _analyze_segments
        return pipe

    return _factory


def test_aud06_same_filename_different_content_isolated_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        _isolated_jobs_and_store(tmp_path, monkeypatch) as (_mgr, store),
        patch("src.api.routers.pipeline.create_pipeline", side_effect=_echo_pipeline_factory()),
    ):
        r1 = client.post(
            "/analysis/jobs",
            json={
                "segments": [{"text": "one", "start": 0, "end": 1}],
                "original_filename": "demo.wav",
                "profile": "default",
                "use_mistral_llm": False,
                "deep_analysis": False,
            },
        )
        assert r1.status_code == 202
        assert _wait_terminal_status(r1.json()["job_id"]) == "completed"

        r2 = client.post(
            "/analysis/jobs",
            json={
                "segments": [{"text": "two", "start": 0, "end": 1}],
                "original_filename": "demo.wav",
                "profile": "default",
                "use_mistral_llm": False,
                "deep_analysis": False,
            },
        )
        assert r2.status_code == 202
        assert r2.json()["job_id"] != r1.json()["job_id"]
        assert _wait_terminal_status(r2.json()["job_id"]) == "completed"

        stored = store.list(limit=10)
        assert len(stored) == 2
        by_text = {doc["transcript"]["segments"][0]["text"]: doc for doc in stored}
        assert by_text["one"]["report"]["results"]["echo"] == "one"
        assert by_text["two"]["report"]["results"]["echo"] == "two"


def test_aud06_explicit_idempotency_key_retry_and_409_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        _isolated_jobs_and_store(tmp_path, monkeypatch) as (_mgr, store),
        patch("src.api.routers.pipeline.create_pipeline", side_effect=_echo_pipeline_factory()),
    ):
        body_one = {
            "segments": [{"text": "one", "start": 0, "end": 1}],
            "profile": "default",
            "use_mistral_llm": False,
            "deep_analysis": False,
        }
        first = client.post("/analysis/jobs", json=body_one, headers={"Idempotency-Key": "key-1"})
        assert first.status_code == 202
        assert _wait_terminal_status(first.json()["job_id"]) == "completed"

        retry = client.post("/analysis/jobs", json=body_one, headers={"Idempotency-Key": "key-1"})
        assert retry.status_code == 202
        assert retry.json()["job_id"] == first.json()["job_id"]

        conflict = client.post(
            "/analysis/jobs",
            json={
                **body_one,
                "segments": [{"text": "two", "start": 0, "end": 1}],
            },
            headers={"Idempotency-Key": "key-1"},
        )
        assert conflict.status_code == 409
        assert conflict.json()["error_code"] == "conflict"
        assert len(store.list(limit=10)) == 1


def test_aud07_and_aud11_cancel_running_job_and_429_no_orphan_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    with (
        _isolated_jobs_and_store(tmp_path, monkeypatch, max_queued=1) as (_mgr, store),
        patch(
            "src.api.routers.pipeline.create_pipeline",
            side_effect=_echo_pipeline_factory(gate_started=started, gate_release=release),
        ),
    ):
        sub = client.post(
            "/analysis/jobs",
            json={
                "segments": [{"text": "första", "start": 0, "end": 1}],
                "profile": "default",
                "use_mistral_llm": False,
                "deep_analysis": False,
            },
        )
        assert sub.status_code == 202
        job_id = sub.json()["job_id"]
        assert started.wait(timeout=5.0)

        c1 = client.post(f"/analysis/jobs/{job_id}/cancel")
        assert c1.status_code == 200
        assert c1.json()["status"] == "cancel_requested"

        c2 = client.post(f"/analysis/jobs/{job_id}/cancel")
        assert c2.status_code == 200
        assert c2.json()["status"] == "cancel_requested"

        # AUD-11: cancel_requested holds queue slot; 429 must not persist an orphan call.
        rejected = client.post(
            "/analysis/jobs",
            json={
                "segments": [{"text": "avvisad", "start": 0, "end": 1}],
                "profile": "default",
            },
        )
        assert rejected.status_code == 429
        assert len(store.list(limit=10)) == 1

        release.set()
        assert _wait_terminal_status(job_id) == "cancelled"
        assert client.get(f"/analysis/jobs/{job_id}/result").status_code == 409
        calls = store.list(limit=10)
        assert len(calls) == 1
        assert calls[0]["status"] == "transcribed"
        assert calls[0]["report"] == {}


def test_aud08_delete_call_completed_and_running_never_resurrects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Part A: completed job deleted via DELETE /calls/{id}
    with (
        _isolated_jobs_and_store(tmp_path / "a", monkeypatch) as (_mgr, store),
        patch("src.api.routers.pipeline.create_pipeline", side_effect=_echo_pipeline_factory()),
    ):
        r_done = client.post(
            "/analysis/jobs",
            json={"segments": [{"text": "klar", "start": 0, "end": 1}], "profile": "default"},
        )
        assert r_done.status_code == 202
        job_id = r_done.json()["job_id"]
        assert _wait_terminal_status(job_id) == "completed"
        call_id = store.list(limit=10)[0]["id"]

        d = client.delete(f"/calls/{call_id}")
        assert d.status_code == 200
        assert client.get(f"/analysis/jobs/{job_id}").status_code == 404
        assert client.get(f"/analysis/jobs/{job_id}/result").status_code == 404
        assert store.get(call_id) is None

    # Part B: running job deleted mid-flight never resurrects call after completion
    started = threading.Event()
    release = threading.Event()
    with (
        _isolated_jobs_and_store(tmp_path / "b", monkeypatch) as (mgr, store),
        patch(
            "src.api.routers.pipeline.create_pipeline",
            side_effect=_echo_pipeline_factory(gate_started=started, gate_release=release),
        ),
    ):
        r_run = client.post(
            "/analysis/jobs",
            json={"segments": [{"text": "pågår", "start": 0, "end": 1}], "profile": "default"},
        )
        assert r_run.status_code == 202
        job_id = r_run.json()["job_id"]
        assert started.wait(timeout=5.0)
        call_id = store.list(limit=10)[0]["id"]

        d = client.delete(f"/calls/{call_id}")
        assert d.status_code == 200
        release.set()
        mgr._executor.shutdown(wait=True, cancel_futures=False)
        assert store.get(call_id) is None
        assert client.get(f"/analysis/jobs/{job_id}").status_code == 404


def test_aud09_and_aud10_callcenter_disabled_llm_and_single_call_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_pipes: list[Any] = []
    with (
        _isolated_jobs_and_store(tmp_path, monkeypatch) as (_mgr, store),
        patch(
            "src.api.routers.pipeline.create_pipeline",
            side_effect=_echo_pipeline_factory(captured_pipes=captured_pipes),
        ),
    ):
        res = client.post(
            "/analysis/jobs",
            json={
                "segments": [{"text": "hej jag behöver hjälp", "start": 0, "end": 2}],
                "profile": "callcenter",
                "use_mistral_llm": False,
                "deep_analysis": False,
            },
        )
        assert res.status_code == 202
        job_id = res.json()["job_id"]
        assert _wait_terminal_status(job_id) == "completed"

        assert len(captured_pipes) == 1
        pipe = captured_pipes[0]
        assert pipe.llm_blocked is True
        assert pipe.use_mistral_llm is False
        assert pipe.deep_analysis is False

        # AUD-10: anonymous job produces a single CallStore record transitioning to completed.
        calls = store.list(limit=10)
        assert len(calls) == 1
        assert calls[0]["status"] == "completed"
        result = client.get(f"/analysis/jobs/{job_id}/result")
        assert result.status_code == 200
        assert result.json()["persisted"] is True
