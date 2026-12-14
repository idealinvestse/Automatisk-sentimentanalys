"""End-to-end API tests for server-controlled agent attribution and chronological history (PR 05)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.call_store import CallStore
from src.api.settings import get_api_settings
from src.caching import AggregateCache
from src.core.call_identity import parse_aware_timestamp_utc
from src.llm.schemas import AgentMetrics, CallAgentPerformance, CustomerMetrics


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    get_api_settings.cache_clear()
    yield
    get_api_settings.cache_clear()


def _make_report(
    empathy: float | None,
    *,
    qa_score: float | None = 80.0,
    qa_status: str = "passed",
    flags: list[str] | None = None,
) -> dict:
    perf = CallAgentPerformance(
        agent=AgentMetrics(
            talk_ratio=0.5,
            talk_listen_ratio=1.0,
            question_density=0.5,
            lexical_formality=0.6,
            sentiment_variance=0.0,
            empathy_score=empathy,
            de_escalation_effectiveness=empathy,
            compliance_flags=list(flags or []),
            num_agent_turns=1,
            num_customer_turns=1,
            total_talk_time_s=4.0,
        ),
        customer=CustomerMetrics(talk_ratio=0.5),
    )
    return {
        "results": {
            "agent_performance": perf.model_dump(),
            "qa": {
                "overall_qa_score": qa_score,
                "status": qa_status,
                "passed": qa_status == "passed",
            },
        }
    }


@pytest.fixture
def isolated_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("API_CACHE_DIR", str(tmp_path / "cache"))
    get_api_settings.cache_clear()
    app = create_app()
    client = TestClient(app, raise_server_exceptions=False)
    return client, app, tmp_path


def _seed_call(
    app,
    call_id: str,
    *,
    agent_id: str | None = None,
    assignment_status: str = "unknown",
    assignment_source: str = "none",
    agent_intervals: list[dict] | None = None,
    occurred_at: str | None = None,
    call_type: str | None = None,
    customer_id: str | None = None,
    empathy: float | None = 0.8,
    qa_score: float | None = 80.0,
    flags: list[str] | None = None,
    transcript: dict | None = None,
    report: dict | None = None,
) -> dict:
    store: CallStore = app.state.call_store
    return store.save(
        call_id,
        {
            "status": "completed",
            "customer_id": customer_id,
            "agent_id": agent_id,
            "assignment_status": assignment_status,
            "assignment_source": assignment_source,
            "agent_intervals": agent_intervals or [],
            "occurred_at": occurred_at,
            "call_type": call_type,
            "transcript": transcript or {"segments": [{"speaker": "agent", "text": "Hej"}]},
            "report": report
            if report is not None
            else _make_report(empathy, qa_score=qa_score, flags=flags),
        },
        allow_verified_create=True,
    )


def test_k10_chronological_trend_invariant_to_order_and_utc_half_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = [
        ("c1", "2026-03-01T10:00:00Z", 0.0),
        ("c2", "2026-03-02T10:00:00Z", 0.0),
        ("c3", "2026-03-03T10:00:00Z", 1.0),
        ("c4", "2026-03-04T10:00:00Z", 1.0),
    ]
    trends: list[str] = []
    for order_idx, order in enumerate([[0, 1, 2, 3], [3, 2, 1, 0]]):
        monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
        monkeypatch.setenv("API_STATE_DIR", str(tmp_path / f"state_{order_idx}"))
        monkeypatch.setenv("API_CACHE_DIR", str(tmp_path / f"cache_{order_idx}"))
        get_api_settings.cache_clear()
        app = create_app()
        client = TestClient(app)
        for idx in order:
            cid, occ, emp = calls[idx]
            _seed_call(
                app,
                cid,
                agent_id="a1",
                assignment_status="verified",
                assignment_source="operator_manual",
                occurred_at=occ,
                empathy=emp,
            )
        full = client.get("/agents/a1/performance")
        assert full.status_code == 200
        body = full.json()
        assert body["verified_history"] is True
        assert body["selection_source"] == "server_history"
        assert body["included_call_ids"] == ["c1", "c2", "c3", "c4"]
        trends.append(body["trend_empathy"])

        half_open = client.get(
            "/agents/a1/performance",
            params={"from": "2026-03-02T10:00:00Z", "to": "2026-03-04T10:00:00Z"},
        )
        assert half_open.status_code == 200
        assert half_open.json()["included_call_ids"] == ["c2", "c3"]

    assert trends == ["improving", "improving"]


def test_k18_assignment_filtering_and_anonymous_review_preserved(isolated_client) -> None:
    client, app, _ = isolated_client
    _seed_call(
        app,
        "c1",
        agent_id="a1",
        assignment_status="verified",
        assignment_source="operator_manual",
        occurred_at="2026-03-01T10:00:00Z",
    )
    _seed_call(
        app,
        "c2",
        agent_id="a2",
        assignment_status="verified",
        assignment_source="operator_manual",
        occurred_at="2026-03-02T10:00:00Z",
    )
    _seed_call(
        app,
        "c3",
        agent_id=None,
        assignment_status="unknown",
        assignment_source="none",
        occurred_at="2026-03-03T10:00:00Z",
    )
    _seed_call(
        app,
        "c4",
        agent_id="a1",
        assignment_status="unverified",
        assignment_source="unverified_hint",
        occurred_at="2026-03-04T10:00:00Z",
    )

    resp = client.get("/agents/a1/performance")
    assert resp.status_code == 200
    data = resp.json()
    assert data["included_call_ids"] == ["c1"]
    assert data["excluded_individual_call_ids"] == ["c3", "c4"]
    assert data["excluded_by_reason"]["other_agent"] == 1
    assert data["excluded_by_reason"]["unknown_agent"] == 1
    assert data["excluded_by_reason"]["unverified_assignment"] == 1

    # Unknown agent call remains accessible for anonymous case review.
    anon_call = client.get("/calls/c3")
    assert anon_call.status_code == 200
    assert anon_call.json()["assignment_status"] == "unknown"


def test_missing_occurred_at_blocks_stable_trend_fallback(isolated_client) -> None:
    client, app, _ = isolated_client
    for cid in ("c1", "c2", "c3", "c4"):
        _seed_call(
            app,
            cid,
            agent_id="a1",
            assignment_status="verified",
            assignment_source="operator_manual",
            occurred_at=None,
            empathy=0.7,
        )
    resp = client.get("/agents/a1/performance")
    assert resp.status_code == 200
    body = resp.json()
    assert body["trend_empathy"] == "not_evaluable"
    assert body["trend_reason"] == "missing_occurred_at"


def test_dst_transitions_and_timezone_validation(isolated_client) -> None:
    client, app, _ = isolated_client
    # Swedish spring-forward (2026-03-29: 01:30+01:00 -> 00:30Z, 03:30+02:00 -> 01:30Z)
    # and fall-back (2026-10-25: 02:30+02:00 -> 00:30Z, 02:30+01:00 -> 01:30Z).
    _seed_call(
        app,
        "fall_b",
        agent_id="a1",
        assignment_status="verified",
        assignment_source="operator_manual",
        occurred_at="2026-10-25T02:30:00+01:00",
        empathy=1.0,
    )
    _seed_call(
        app,
        "fall_a",
        agent_id="a1",
        assignment_status="verified",
        assignment_source="operator_manual",
        occurred_at="2026-10-25T02:30:00+02:00",
        empathy=0.9,
    )
    _seed_call(
        app,
        "spring_b",
        agent_id="a1",
        assignment_status="verified",
        assignment_source="operator_manual",
        occurred_at="2026-03-29T03:30:00+02:00",
        empathy=0.2,
    )
    _seed_call(
        app,
        "spring_a",
        agent_id="a1",
        assignment_status="verified",
        assignment_source="operator_manual",
        occurred_at="2026-03-29T01:30:00+01:00",
        empathy=0.0,
    )

    all_res = client.get("/agents/a1/performance")
    assert all_res.status_code == 200
    assert all_res.json()["included_call_ids"] == ["spring_a", "spring_b", "fall_a", "fall_b"]
    assert all_res.json()["trend_empathy"] == "improving"

    # Naive timestamps and from >= to must fail closed with 422.
    assert (
        client.get("/agents/a1/performance", params={"from": "2026-03-29T01:30:00"}).status_code
        == 422
    )
    assert (
        client.get(
            "/agents/a1/performance",
            params={"from": "2026-03-04T10:00:00Z", "to": "2026-03-04T10:00:00Z"},
        ).status_code
        == 422
    )
    assert parse_aware_timestamp_utc("2026-10-25T02:30:00+02:00") < parse_aware_timestamp_utc(
        "2026-10-25T02:30:00+01:00"
    )


def test_server_assignment_cannot_be_overwritten_by_put_post_or_reanalysis(
    isolated_client,
) -> None:
    client, app, _ = isolated_client
    _seed_call(
        app,
        "call-lock",
        agent_id="a1",
        assignment_status="verified",
        assignment_source="operator_manual",
        occurred_at="2026-03-01T10:00:00Z",
        call_type="billing",
    )

    # Generic PUT/POST with stale browser copy must preserve verified assignment and occurred_at.
    put_resp = client.put(
        "/calls/call-lock",
        json={
            "id": "call-lock",
            "agent_id": "a2",
            "assignment_status": "verified",
            "assignment_source": "operator_manual",
            "occurred_at": "2026-12-01T00:00:00Z",
            "call_type": "sales",
            "transcript": {"segments": [{"speaker": "agent", "text": "Ny"}]},
            "report": _make_report(0.1),
        },
    )
    assert put_resp.status_code == 200
    put_doc = put_resp.json()
    assert put_doc["agent_id"] == "a1"
    assert put_doc["assignment_status"] == "verified"
    assert put_doc["occurred_at"] == "2026-03-01T10:00:00+00:00"
    assert put_doc["call_type"] == "billing"

    # Generic POST cannot self-verify a new call.
    post_new = client.post(
        "/calls",
        json={
            "id": "call-generic-new",
            "agent_id": "a2",
            "assignment_status": "verified",
            "assignment_source": "operator_manual",
            "transcript": {"segments": []},
            "report": _make_report(0.9),
        },
    )
    assert post_new.status_code == 200
    assert post_new.json()["assignment_status"] == "unverified"
    assert post_new.json()["assignment_source"] == "unverified_hint"

    # Reanalysis through POST /analyze_pipeline preserves verified assignment.
    reanalyze_resp = client.post(
        "/analyze_pipeline",
        json={
            "call_id": "call-lock",
            "agent_id": "a2",
            "assignment_status": "verified",
            "assignment_source": "operator_manual",
            "occurred_at": "2026-12-01T00:00:00Z",
            "profile": "default",
            "segments": [{"speaker": "agent", "text": "Hej och välkommen."}],
        },
    )
    assert reanalyze_resp.status_code == 200
    assert reanalyze_resp.json()["agent_id"] == "a1"
    assert reanalyze_resp.json()["assignment_status"] == "verified"
    assert reanalyze_resp.json()["occurred_at"] == "2026-03-01T10:00:00+00:00"


@pytest.mark.parametrize("bad_agent", ["Okänd", "unknown", "SPEAKER_00", "Anna Andersson"])
def test_rejects_placeholder_speaker_and_display_name_ids(isolated_client, bad_agent: str) -> None:
    client, _, _ = isolated_client
    assert client.get(f"/agents/{bad_agent}/performance").status_code == 422
    assert (
        client.post(
            "/analyze_pipeline",
            json={
                "agent_id": bad_agent,
                "segments": [{"speaker": "agent", "text": "Hej"}],
            },
        ).status_code
        == 422
    )
    assert (
        client.patch(
            "/calls/any-id/assignment",
            json={"agent_id": bad_agent, "assignment_status": "verified"},
        ).status_code
        == 422
    )


def test_patch_assignment_conflict_reassignment_and_cache_invalidation(
    isolated_client,
) -> None:
    client, app, _ = isolated_client
    doc = _seed_call(
        app,
        "c-move",
        agent_id="a1",
        assignment_status="verified",
        assignment_source="operator_manual",
        occurred_at="2026-03-01T10:00:00Z",
        call_type="billing",
        empathy=0.9,
    )
    assert doc["revision"] == 1

    # Populate caches for both a1 and a2.
    assert client.get("/agents/a1/performance").json()["cached"] is False
    assert client.get("/agents/a1/performance").json()["cached"] is True
    assert client.get("/agents/a2/performance").json()["cached"] is False
    assert client.get("/agents/a2/performance").json()["cached"] is True

    # Stale expected_revision triggers 409 Conflict.
    conflict = client.patch(
        "/calls/c-move/assignment",
        json={
            "agent_id": "a2",
            "assignment_status": "verified",
            "assignment_source": "operator_manual",
            "expected_revision": 99,
        },
    )
    assert conflict.status_code == 409

    # Valid reassignment updates revision and invalidates BOTH agents' caches.
    moved = client.patch(
        "/calls/c-move/assignment",
        json={
            "agent_id": "a2",
            "assignment_status": "verified",
            "assignment_source": "operator_manual",
            "call_type": "support",
            "assigned_by": "coach-1",
            "expected_revision": 1,
        },
    )
    assert moved.status_code == 200
    assert moved.json()["revision"] == 2
    assert moved.json()["agent_id"] == "a2"

    # Cache keys are purged on mutation; fresh computation reflects new attribution.
    cache: AggregateCache = app.state.cache
    assert len(list(cache.cache_dir.glob("*.json"))) == 0

    a1_after = client.get("/agents/a1/performance").json()
    a2_after = client.get("/agents/a2/performance").json()
    assert a1_after["cached"] is False
    assert a1_after["included_count"] == 0
    assert a2_after["cached"] is False
    assert a2_after["included_call_ids"] == ["c-move"]
    assert list(a2_after["by_call_type"].keys()) == ["support"]


def test_multi_agent_intervals_and_delete_cache_invalidation(isolated_client) -> None:
    client, app, _ = isolated_client
    _seed_call(
        app,
        "c-multi-bad",
        assignment_status="multi_agent_ambiguous",
        assignment_source="operator_manual",
        agent_intervals=[
            {
                "agent_id": "a1",
                "start_s": 0.0,
                "end_s": 10.0,
                "assignment_status": "verified",
                "assignment_source": "operator_manual",
                "boundaries_reliable": True,
            },
            {
                "agent_id": "a2",
                "start_s": 8.0,
                "end_s": 15.0,
                "assignment_status": "verified",
                "assignment_source": "operator_manual",
                "boundaries_reliable": True,
            },
        ],
        occurred_at="2026-03-01T10:00:00Z",
    )
    _seed_call(
        app,
        "c-multi-ok",
        assignment_status="verified",
        assignment_source="operator_manual",
        agent_intervals=[
            {
                "agent_id": "a1",
                "start_s": 0.0,
                "end_s": 5.0,
                "assignment_status": "verified",
                "assignment_source": "operator_manual",
                "boundaries_reliable": True,
            },
            {
                "agent_id": "a2",
                "start_s": 5.0,
                "end_s": 10.0,
                "assignment_status": "verified",
                "assignment_source": "operator_manual",
                "boundaries_reliable": True,
            },
        ],
        occurred_at="2026-03-02T10:00:00Z",
        transcript={
            "segments": [
                {
                    "speaker": "A",
                    "text": "Jag beklagar att fakturan strular.",
                    "start": 0.0,
                    "end": 2.0,
                },
                {"speaker": "C", "text": "Jag är arg och besviken.", "start": 2.0, "end": 4.5},
                {"speaker": "B", "text": "Okej hej.", "start": 5.5, "end": 8.0},
            ]
        },
        report={
            "sentiment_results": [
                {"label": "neutral", "score": 0.9},
                {"label": "negativ", "score": 0.9},
                {"label": "neutral", "score": 0.9},
            ],
            "results": {
                "role": {"roles": {"A": "agent", "B": "agent", "C": "customer"}},
                "qa": {"overall_qa_score": 85.0, "status": "passed", "passed": True},
            },
        },
    )

    resp = client.get("/agents/a1/performance").json()
    assert resp["included_call_ids"] == ["c-multi-ok"]
    assert "c-multi-bad" in resp["excluded_individual_call_ids"]
    assert resp["excluded_by_reason"]["multi_agent_unreliable_boundaries"] == 1

    # Deleting c-multi-ok invalidates a1's aggregate cache immediately.
    assert client.get("/agents/a1/performance").json()["cached"] is True
    assert client.delete("/calls/c-multi-ok").status_code == 200
    after_delete = client.get("/agents/a1/performance").json()
    assert after_delete["cached"] is False
    assert after_delete["included_count"] == 0


def test_history_survives_restart_without_llm_and_exceeds_50_call_ui_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("API_CACHE_DIR", str(tmp_path / "cache"))
    get_api_settings.cache_clear()
    app1 = create_app()
    client1 = TestClient(app1)

    for i in range(55):
        _seed_call(
            app1,
            f"call-{i:03d}",
            agent_id="a1",
            assignment_status="verified",
            assignment_source="operator_manual",
            occurred_at=f"2026-03-{(i % 28) + 1:02d}T10:{i % 60:02d}:00Z",
            call_type="billing" if i % 2 == 0 else "support",
            customer_id="cust-1" if i < 53 else "cust-2",
            empathy=0.5,
        )

    before_restart = client1.get("/agents/a1/performance").json()
    assert before_restart["included_count"] == 55
    assert before_restart["by_call_type"]["billing"]["call_count"] == 28
    assert before_restart["by_call_type"]["support"]["call_count"] == 27

    # Simulate backend restart with empty aggregate cache and block any LLM/pipeline calls.
    cache_dir2 = tmp_path / "cache_restart"
    monkeypatch.setenv("API_CACHE_DIR", str(cache_dir2))
    get_api_settings.cache_clear()
    app2 = create_app()
    client2 = TestClient(app2)

    with patch(
        "src.api.routers.pipeline.create_pipeline",
        side_effect=AssertionError("History endpoint must never invoke pipeline or LLM"),
    ):
        after_restart = client2.get("/agents/a1/performance").json()
        filtered_type = client2.get(
            "/agents/a1/performance",
            params={"call_type": "billing", "customer_id": "cust-1"},
        ).json()

    assert after_restart["included_count"] == 55
    assert after_restart["averages"] == before_restart["averages"]
    assert after_restart["included_call_ids"] == before_restart["included_call_ids"]
    assert filtered_type["included_count"] == 27  # 28 billing total minus 1 in cust-2 (idx 54)
    assert filtered_type["call_type"] == "billing"
    assert filtered_type["customer_id"] == "cust-1"


def test_post_agent_performance_explicitly_marks_unverified_submitted_selection(
    isolated_client,
) -> None:
    client, _, _ = isolated_client
    with patch("src.api.dependencies.CallAnalysisPipeline") as mock_pipe:
        inst = mock_pipe.return_value
        inst.analyze_segments.return_value = _make_report(0.8)
        inst.get_cached_agent_performance.return_value = {"call_count": 1, "cache_hit": False}
        resp = client.post(
            "/agent_performance/Agent-1",
            json={
                "agent_id": "Agent-1",
                "segments_list": [[{"text": "Hej", "start": 0, "end": 1}]],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified_history"] is False
    assert body["selection_source"] == "submitted_selection"
    assert body["selection_warning"] == "submitted_selection_not_verified_history"


def test_transcribe_preserves_verified_agent_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SENTIMENT_API_KEY", raising=False)
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("API_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("API_MEDIA_ROOT", str(tmp_path))
    get_api_settings.cache_clear()
    app = create_app()
    client = TestClient(app)

    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 40)

    with patch(
        "src.api.routers.transcription.transcribe_helper",
        return_value={"segments": [{"text": "Hej", "start": 0.0, "end": 1.0}]},
    ):
        resp = client.post(
            "/transcribe",
            json={
                "audio_path": str(wav),
                "agent_id": "Agent-77",
                "assignment_status": "verified",
                "assignment_source": "operator_manual",
                "occurred_at": "2026-04-01T08:00:00+02:00",
                "call_type": "Support",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["agent_id"] == "Agent-77"
    assert body["assignment_status"] == "verified"
    assert body["occurred_at"] == "2026-04-01T06:00:00+00:00"
    assert body["call_type"] == "support"
    assert body["revision"] == 1
    stored_doc = json.loads((tmp_path / "state" / "calls" / f"{body['call_id']}.json").read_text())
    assert stored_doc["agent_id"] == "Agent-77"


def test_analysis_jobs_preserve_verified_attribution_across_submit_and_commit(
    isolated_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, app, _ = isolated_client
    monkeypatch.setattr("transformers.pipeline", MagicMock(side_effect=OSError("offline test")))

    def _fake_create_pipeline(**_kwargs):
        report = SimpleNamespace(
            sentiment_results=[{"label": "positiv", "score": 0.9}],
            intent_results=[("other", 0.9)],
            summary={},
            topics={},
            insights={},
            risks={},
            processing_time_s=0.01,
            segments=[{"speaker": "agent", "text": "Hej och välkommen."}],
            diarization=None,
            llm={},
            results={"agent_performance": _make_report(0.75)["results"]["agent_performance"]},
        )
        pipe = MagicMock()
        pipe.analyze_segments.return_value = report
        return pipe

    try:
        with patch("src.api.routers.pipeline.create_pipeline", side_effect=_fake_create_pipeline):
            resp = client.post(
                "/analysis/jobs",
                json={
                    "segments": [
                        {"speaker": "agent", "text": "Hej och välkommen.", "start": 0, "end": 1}
                    ],
                    "profile": "callcenter",
                    "agent_id": "Agent-88",
                    "assignment_status": "verified",
                    "assignment_source": "operator_manual",
                    "occurred_at": "2026-04-02T12:00:00+02:00",
                    "call_type": "Billing",
                },
            )
            assert resp.status_code == 202
            job_id = resp.json()["job_id"]
            deadline = time.monotonic() + 5.0
            status = "queued"
            while time.monotonic() < deadline:
                st = client.get(f"/analysis/jobs/{job_id}")
                assert st.status_code == 200
                status = st.json()["status"]
                if status not in {"queued", "running", "cancel_requested"}:
                    break
                time.sleep(0.01)
            assert status == "completed"
    finally:
        app.state.analysis_jobs._executor.shutdown(wait=True, cancel_futures=False)

    res = client.get(f"/analysis/jobs/{job_id}/result")
    assert res.status_code == 200
    body = res.json()
    assert body["agent_id"] == "Agent-88"
    assert body["assignment_status"] == "verified"
    assert body["assignment_source"] == "operator_manual"
    assert body["occurred_at"] == "2026-04-02T10:00:00+00:00"
    assert body["call_type"] == "billing"
    assert body["persisted"] is True

    hist = client.get("/agents/Agent-88/performance")
    assert hist.status_code == 200
    assert hist.json()["included_call_ids"] == [body["call_id"]]


def test_agent_history_and_assignment_require_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SENTIMENT_API_KEY", "top-secret")
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("API_CACHE_DIR", str(tmp_path / "cache"))
    get_api_settings.cache_clear()
    client = TestClient(create_app(), raise_server_exceptions=False)

    assert client.get("/agents/Agent-1/performance").status_code == 401
    assert (
        client.patch(
            "/calls/c1/assignment",
            json={"agent_id": "Agent-1", "assignment_status": "verified"},
        ).status_code
        == 401
    )

    headers = {"X-API-Key": "top-secret"}
    assert client.get("/agents/Agent-1/performance", headers=headers).status_code == 200
    assert (
        client.patch(
            "/calls/missing-call/assignment",
            headers=headers,
            json={"agent_id": "Agent-1", "assignment_status": "verified"},
        ).status_code
        == 404
    )
